// SPDX-License-Identifier: FSL-1.1-ALv2
#pragma once
#include "hip_common.cuh"
#include <cstdlib>

namespace sglang_trellis::hip::b5c {

// Each lane gets two independent 80-bit streams. Cross-word pairs wrap
// at the 16-bit boundary, not at bit 32. I is a compile-time index.
struct Packet {
  uint4 v;
  uint32_t last;
  __device__ __forceinline__ uint32_t pair(int i) const {
    const uint32_t w[] = {v.x, v.y, v.z, v.w, last};
    const int word = 5 * i / 16, shift = 5 * i % 16;
    uint32_t p = w[word] >> shift;
    if (shift > 11) {
      const uint32_t low = 0x00010001u * ((1u << (16 - shift)) - 1);
      p = (p & low) | ((w[word+1] & 0x000f000fu) << (16 - shift));
    }
    return p & 0x001f001fu;
  }
};

// The integers -16..15 are exact BF16. Build them in FP32, and collect
// the top half of each result without another rounding step.
__device__ __forceinline__ float2 signed_pair(uint32_t p) {
  return make_float2(__uint_as_float(0x4b000000u | (p & 31)) - 8388624.f,
                     __uint_as_float(0x4b000000u | (p >> 16)) - 8388624.f);
}
__device__ __forceinline__ uint32_t weight_pair(uint32_t p) {
  const float2 v = signed_pair(p);
  return (__float_as_uint(v.x) >> 16) | (__float_as_uint(v.y) & 0xffff0000u);
}

struct Projection {
  const uint32_t *words, *scales;
  const uint16_t *x;
  uint16_t *out;
  float *out_fp;
  int B, rows, cols;
  float cap;
  int mask_from;
  const uint16_t *x_k = nullptr, *x_v = nullptr, *sink = nullptr;
  int k_groups = 0, v_groups = 0, sink_rows = 0;

  __device__ __forceinline__ const uint16_t *source(int group) const {
    return group < k_groups ? x_k : group < k_groups + v_groups ? x_v : x;
  }
  __device__ __forceinline__ void store(int tok, int ch, float val) const {
    size_t idx = size_t(tok) * (rows + sink_rows) + ch;
    if (cap > 0.f) val = tanhf(val / cap) * cap;
    if (mask_from > 0 && ch >= mask_from) val = -INFINITY;
    if (out_fp) out_fp[idx] = val;
    else out[idx] = f32_to_bf16(val);
  }
};

template<int R>
__device__ __forceinline__ Packet load_packet(const uint32_t *p, int lane, int half) {
  const uint4 v = *reinterpret_cast<const uint4 *>(p + half*128 + lane*4);
  return {v, p[16*R + lane*(R/8) + half]};
}

// One wave covers four K stripes per row, with two rows per stripe in
// rg16. Only one token is active. No unpacked matrix or split-K workspace.
template<int R, int Waves, bool Conv, bool KV, int Splits=6>
__global__ __launch_bounds__(Waves*32) void gemv(Projection a, Sconv4DecodeArgs sc) {
  const int g = blockIdx.x, t = threadIdx.x, lane = t & 31, wave = t / 32;
  const int tg = lane & 3, r = lane / 4;
  if constexpr (KV) {
    if (g >= a.rows / 16) {
      const int s = (g - a.rows/16)*Waves + wave;
      if (s >= a.sink_rows) return;
      float dot = 0;
      for (int k = lane; k < a.cols; k += 32)
        dot = fmaf(bf16_to_f32(a.x[k]), bf16_to_f32(a.sink[size_t(s)*a.cols+k]), dot);
      dot = wave_sum(dot);
      if (!lane) a.store(0, a.rows+s, dot);
      return;
    }
  }
  const auto *x = KV ? a.source(g) : a.x;
  const int blocks = (a.cols+127)/128;
  // Keep the six original FP32 sums and their order, even on a single
  // physical wave. The vocabulary head only ever had one sum.
  float total[R/8] = {};
  __shared__ float partial[Splits][R];
  #pragma unroll 1
  for (int split=wave; split<Splits; split+=Waves) {
    float sum[R/8] = {};
    #pragma unroll 1
    for (int block = split; block < blocks; block += Splits) {
      const size_t idx = size_t(g)*blocks + block;
      const uint32_t *w = a.words + idx*R*20;
      const uint32_t *s = a.scales + idx*R*2;
      #pragma unroll
      for (int h = 0; h < R/8; ++h) {
        const Packet pkt = load_packet<R>(w, lane, h);
        constexpr int C = 32/R;
        #pragma unroll
        for (int sub = 0; sub < C; ++sub) {
          const int c = h*C+sub, k = block*128 + c*32;
          if (k < a.cols) {
            const float2 scale = f16x2_to_f32x2(s[(R==16 ? r : r/2)*4+c]);
            float dot[R/8] = {};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 u = bf16x2_to_f32x2(*reinterpret_cast<const uint32_t *>(x + k + i*8 + tg*2));
              #pragma unroll
              for (int j = 0; j < R/8; ++j) {
                const float2 v = signed_pair(pkt.pair((sub*4+i)*(R/8)+j));
                dot[j] = fmaf(u.y, v.y, fmaf(u.x, v.x, dot[j]));
              }
            }
            sum[0] = fmaf(dot[0], (R==8 && (r&1)) ? scale.y : scale.x, sum[0]);
            if constexpr (R==16) sum[1] = fmaf(dot[1], scale.y, sum[1]);
          }
        }
      }
    }
    #pragma unroll
    for (int j=0; j<R/8; ++j) {
      const float v = wave_sum<4>(sum[j]);
      if constexpr (Waves==1) total[j] += v;
      else if (!tg) partial[split][r+8*j] = v;
    }
  }
  if constexpr (Waves>1) {
    __syncthreads();
    if (wave) return;
    #pragma unroll
    for (int i=0; i<Splits; ++i) {
      #pragma unroll
      for (int j=0; j<R/8; ++j) total[j] += partial[i][r+8*j];
    }
  }
  if (tg) return;
  #pragma unroll
  for (int j=0; j<R/8; ++j) {
    const int ch = g*R+r+8*j;
    if (ch<a.rows) {
      float v = total[j];
      if constexpr (Conv) v = apply_static_sconv4_decode(sc, 0, ch, f32_to_bf16(v));
      a.store(0, ch, v);
    }
  }
}

// A cc4 tile in the same order as the WMMA B operand. Every wave has
// private LDS, so only that wave has to finish reading before reuse.
union alignas(16) WaveTile {
  float partial[4][8][32]; // dead transpose space, reused at the final reduction
  uint32_t pair[8][32][4];
  __device__ __forceinline__ bf16x8 read(int kh, int lane) const {
    return *reinterpret_cast<const bf16x8 *>(pair[kh][lane]);
  }
};
__device__ __forceinline__ void tile_fence() {
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
  __builtin_amdgcn_wave_barrier();
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
}

// Columns 0..7 and 8..15 go to the two half waves. In rg8 the second
// group lives a whole cc4 row away. Only real output channels get stored.
template<int R>
__device__ __forceinline__ void transpose(WaveTile &tile, const uint32_t *w,
    int blocks, int lane, bool second) {
  #pragma unroll
  for (int h=0; h<2; ++h) {
    const Packet p = R==16 ? load_packet<16>(w, lane, h)
        : load_packet<8>(w + (h && second ? blocks*160 : 0), lane, 0);
    #pragma unroll
    for (int i=0; i<16; ++i) {
      const int kh = R==16 ? h*4+i/4 : i/2;
      const int k8 = R==16 ? (i/2)&1 : i&1;
      const int row = lane/4 + 8*(R==16 ? i&1 : h);
      tile.pair[kh][k8*16+row][lane&3] = weight_pair(p.pair(i));
    }
  }
}

__device__ __forceinline__ bf16x8 load8(const uint16_t *p) {
  return *reinterpret_cast<const bf16x8 *>(p);
}

enum class Kind { Linear, KV, Decode, Verify };

// One logical K split. The order within the split matters: changing it
// can move a BF16 result across the rounding boundary before convolution.
template<int R, int M, int N, int Splits, bool KV>
__device__ __forceinline__ void matmul_split(const Projection &a, WaveTile &tile,
    int split, int row, int first, int lane, f32x8 (&acc)[N][M]) {
  const int r = lane%16, hi = lane/16;
  const int blocks = (a.cols+127)/128;
  const uint16_t *x = KV ? a.source(row/16) : a.x;
  const bool sink = KV && row >= a.rows;
  #pragma unroll 1
  for (int block=split; block<blocks; block+=Splits) {
    // The compiler cannot hoist across the LDS barriers. Keep X in
    // registers explicitly when two output groups share this wave.
    bf16x8 xfrag[M][8];
    if constexpr (N>1) {
      #pragma unroll
      for (int m=0; m<M; ++m) {
        const int tok = first+m*16+r;
        const auto *p = x + size_t(tok<a.B ? tok : 0)*a.cols;
        #pragma unroll
        for (int i=0; i<8; ++i) {
          const int col = block*128+i*16+hi*8;
          xfrag[m][i] = load8(p + (col<a.cols ? col : 0));
        }
      }
    }
    #pragma unroll
    for (int n=0; n<N; ++n) {
      int base = row+n*16;
      if (base>=a.rows && !sink) continue;
      const bool second = base+8<a.rows;
      const size_t idx = size_t(base/R)*blocks + block;
      if (!sink) {
        tile_fence();
        transpose<R>(tile, a.words + idx*R*20, blocks, lane, second);
        tile_fence();
      }
      #pragma unroll
      for (int c=0; c<4; ++c) {
        int col = block*128+c*32;
        if (col>=a.cols) continue;
        float scale = 1.f;
        bf16x8 b0{}, b1{};
        if (sink) {
          int s = base+r-a.rows;
          if (s<a.sink_rows) {
            const auto *p = a.sink + size_t(s)*a.cols + col + hi*8;
            b0 = load8(p); b1 = load8(p+16);
          }
        } else {
          size_t si = idx + (R==8 && r>=8 && second ? blocks : 0);
          int pair = R==16 ? r%8 : (r%8)/2;
          auto bits = a.scales[si*R*2 + pair*4+c];
          scale = f16_to_f32(bits >> (16*(R==16 ? r/8 : r%2)));
          b0 = tile.read(2*c, lane); b1 = tile.read(2*c+1, lane);
        }
        #pragma unroll
        for (int m=0; m<M; ++m) {
          const int tok = first+m*16+r;
          const auto *p = x + size_t(tok<a.B ? tok : 0)*a.cols + col + hi*8;
          const bf16x8 x0 = N>1 ? xfrag[m][2*c] : load8(p);
          const bf16x8 x1 = N>1 ? xfrag[m][2*c+1] : load8(p+16);
          f32x8 y = wmma_bf16_16x16x16(x0, b0, sink ? acc[n][m] : f32x8{});
          y = wmma_bf16_16x16x16(x1, b1, y);
          #pragma unroll
          for (int i=0; i<8; ++i)
            acc[n][m][i] = sink ? y[i] : fmaf(y[i], scale, acc[n][m][i]);
        }
      }
    }
  }
}

// Two consecutive output groups can share the X fragments only if the
// pair doesn't straddle a K/V/Q/sink boundary. project checks this.
template<int R, int M, int N, int Waves, Kind Op>
__global__ __launch_bounds__(Waves*32) void matmul(Projection a, Sconv4DecodeArgs sc,
                                                   Sconv4VerifyArgs verify) {
  constexpr bool KV = Op==Kind::KV;
  static_assert(N==1 || ((Op==Kind::Linear || KV) && R==16));
  static_assert(Waves==1 || (M==1 && N==1));
  // Vocabulary and prefill used one K sum; verify had eight, all
  // other low-M projections six. Keep those orders independent of Waves.
  constexpr bool single = M==2 || (N==2 && !KV);
  constexpr int Splits = single ? 1 : (Op==Kind::Verify ? 8 : 6);
  const int wave = threadIdx.x/32, lane = threadIdx.x%32;
  const int r = lane%16, hi = lane/16, row = blockIdx.x*N*16;
  const int first = blockIdx.y*M*16;
  __shared__ WaveTile tiles[Waves];
  auto &tile = tiles[wave];
  f32x8 acc[N][M] = {};
  if constexpr (Splits==1) {
    matmul_split<R,M,N,1,KV>(a,tile,0,row,first,lane,acc);
  } else if constexpr (Waves==1) {
    #pragma unroll 1
    for (int split=0; split<Splits; ++split) {
      f32x8 part[N][M] = {};
      matmul_split<R,M,N,Splits,KV>(a,tile,split,row,first,lane,part);
      #pragma unroll
      for (int n=0; n<N; ++n) acc[n][0] += part[n][0];
    }
  } else {
    // A wave owns at most four partials. Finish reading this wave's
    // transpose tile before reusing it to pass those sums to wave 0.
    constexpr int Parts = (Splits+Waves-1)/Waves;
    static_assert(Parts<=4);
    f32x8 part[Parts] = {};
    #pragma unroll 1
    for (int p=0; p<Parts; ++p) {
      const int split = wave+p*Waves;
      f32x8 sum[1][1] = {};
      if (split<Splits) matmul_split<R,1,1,Splits,KV>(a,tile,split,row,first,lane,sum);
      // A fixed shift keeps the running partials in registers without
      // making a separate copy of the transpose loop for each split.
      #pragma unroll
      for (int j=1; j<Parts; ++j) part[j-1] = part[j];
      part[Parts-1] = sum[0][0];
    }
    tile_fence();
    #pragma unroll
    for (int p=0; p<Parts; ++p) {
      #pragma unroll
      for (int i=0; i<8; ++i) tile.partial[p][i][lane] = part[p][i];
    }
    __syncthreads();
    if (wave) return;
    #pragma unroll
    for (int split=0; split<Splits; ++split) {
      #pragma unroll
      for (int i=0; i<8; ++i)
        acc[0][0][i] += tiles[split%Waves].partial[split/Waves][i][lane];
    }
  }
  #pragma unroll
  for (int n=0; n<N; ++n) {
    const int ch = row+n*16+r;
    if (ch >= a.rows+a.sink_rows) continue;
    if constexpr (Op==Kind::Verify) {
      if (hi) return;
      Sconv4VerifyChannelState state;
      state.init(verify, ch);
      #pragma unroll
      for (int t=0; t<8; ++t) if (t<a.B)
        a.store(t, ch, state.step(t, f32_to_bf16(acc[0][0][t])));
    } else {
      #pragma unroll
      for (int m=0; m<M; ++m) {
        #pragma unroll
        for (int i=0; i<8; ++i) {
          int t = first + m*16 + hi*8 + i;
          if (t<a.B) {
            float val = acc[n][m][i];
            if constexpr (Op==Kind::Decode)
              val = apply_static_sconv4_decode(sc, t, ch, f32_to_bf16(val));
            a.store(t, ch, val);
          }
        }
      }
    }
  }
}

// Read once on the host, before the graph is recorded. Zero is automatic.
inline int wave_setting(const char *name) {
  const char *s = std::getenv(name);
  if (!s || !*s || s[1]) return 0;
  return *s=='1' || *s=='2' || *s=='4' ? *s-'0' : 0;
}

template<int R, Kind Op, int Waves>
inline void launch_gemv(const Projection &a, Sconv4DecodeArgs sc, hipStream_t stream) {
  constexpr bool KV = Op==Kind::KV;
  const int sink = KV && a.sink ? a.sink_rows : 0;
  const int count = (a.rows+R-1)/R + (sink+Waves-1)/Waves;
  gemv<R,Waves,Op==Kind::Decode,KV><<<count,Waves*32,0,stream>>>(a,sc);
}

template<int R, Kind Op>
inline hipError_t project(const Projection &a, void *stream_ptr,
                          Sconv4DecodeArgs sc={}, Sconv4VerifyArgs verify={}) {
  auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
  constexpr bool KV = Op==Kind::KV;
  constexpr bool Head = Op==Kind::Linear && R==16;
  constexpr int wide_groups = 1024; // Existing vocabulary dispatch cutoff.
  const int sink = KV && a.sink ? a.sink_rows : 0;
  const int groups = (a.rows+sink+15)/16;
  const bool paired = KV && ((a.k_groups | a.v_groups | (a.rows/16)) & 1)==0;
  if constexpr (Op!=Kind::Verify) {
    if (a.B==1) {
      if constexpr (Head) {
        if (groups>=wide_groups) {
          gemv<R,1,false,false,1><<<groups,32,0,stream>>>(a,sc);
          return hipGetLastError();
        }
      }
      static const int b1 = wave_setting("SGLANG_TRELLIS_HIP_B5C_B1_WAVES");
      const int waves = b1 ? b1 : (KV ? 1 : 2);
      if (waves==1) launch_gemv<R,Op,1>(a,sc,stream);
      else if (waves==4) launch_gemv<R,Op,4>(a,sc,stream);
      else launch_gemv<R,Op,2>(a,sc,stream);
      return hipGetLastError();
    }
    if constexpr (Op!=Kind::Decode) {
      if (a.B>16 || groups>=wide_groups) {
        const int tiles = (a.B+31)/32;
        if constexpr (Head) {
          if (a.B<=16)
            matmul<R,1,2,1,Op><<<(groups+1)/2,32,0,stream>>>(a,sc,verify);
          else
            matmul<R,2,2,1,Op><<<dim3((groups+1)/2,tiles),32,0,stream>>>(a,sc,verify);
        } else if constexpr (KV) {
          if (paired)
            matmul<R,2,2,1,Op><<<dim3((groups+1)/2,tiles),32,0,stream>>>(a,sc,verify);
          else
            matmul<R,2,1,1,Op><<<dim3(groups,tiles),32,0,stream>>>(a,sc,verify);
        } else {
          matmul<R,2,1,1,Op><<<dim3(groups,tiles),32,0,stream>>>(a,sc,verify);
        }
        return hipGetLastError();
      }
    }
  }
  static const int setting = wave_setting(KV ? "SGLANG_TRELLIS_HIP_B5C_KVQR_WAVES" :
      Op==Kind::Verify ? "SGLANG_TRELLIS_HIP_B5C_VERIFY_WAVES" : "SGLANG_TRELLIS_HIP_B5C_LOWM_WAVES");
  if constexpr (KV) {
    if (paired && !setting) {
      matmul<16,1,2,1,Op><<<(groups+1)/2,32,0,stream>>>(a,sc,verify);
      return hipGetLastError();
    }
  }
  const int waves = setting ? setting : (KV ? 1 : 2);
  if (waves==1) matmul<R,1,1,1,Op><<<groups,32,0,stream>>>(a,sc,verify);
  else if (waves==4) matmul<R,1,1,4,Op><<<groups,128,0,stream>>>(a,sc,verify);
  else matmul<R,1,1,2,Op><<<groups,64,0,stream>>>(a,sc,verify);
  return hipGetLastError();
}

__device__ __forceinline__ void gate_select8(
    const float *gate_logits, const float *bias_f32, int32_t *out_ids,
    float *out_weights, float route_scale, int b, int lane, int32_t *shared_ids = nullptr) {
  const float *row_logits = gate_logits + size_t(b) * 128;
  float raw0 = __ldg(row_logits + lane + 0);
  float raw1 = __ldg(row_logits + lane + 32);
  float raw2 = __ldg(row_logits + lane + 64);
  float raw3 = __ldg(row_logits + lane + 96);

  auto sel_score = [&](float lg, int eid) -> float {
    float s = 1.0f / (1.0f + expf(-lg));
    if (bias_f32 != nullptr) s += __ldg(bias_f32 + eid);
    return s;
  };
  float s0 = sel_score(raw0, lane + 0);
  float s1 = sel_score(raw1, lane + 32);
  float s2 = sel_score(raw2, lane + 64);
  float s3 = sel_score(raw3, lane + 96);

  int32_t my_top_id = 0;
  float my_top_logit = 0.0f;

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = s0;
    int32_t be = lane + 0;
    if (s1 > bv || (s1 == bv && (lane + 32) < be)) { bv = s1; be = lane + 32; }
    if (s2 > bv || (s2 == bv && (lane + 64) < be)) { bv = s2; be = lane + 64; }
    if (s3 > bv || (s3 == bv && (lane + 96) < be)) { bv = s3; be = lane + 96; }

    {
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const float pv = __shfl_xor(bv, mask);
        const int32_t pe = __shfl_xor(be, mask);
        if (pv > bv || (pv == bv && pe < be)) { bv = pv; be = pe; }
      }
    }

    if (be == lane + 0)       s0 = -INFINITY;
    else if (be == lane + 32) s1 = -INFINITY;
    else if (be == lane + 64) s2 = -INFINITY;
    else if (be == lane + 96) s3 = -INFINITY;

    if (lane == k) {
      my_top_id = be;
    }
  }

  if (lane < 8) {
    my_top_logit = __ldg(row_logits + my_top_id);
    const float lp = fminf(my_top_logit, 0.0f) - log1pf(expf(-fabsf(my_top_logit)));
    float max_lp = lp;
    max_lp = fmaxf(max_lp, __shfl_xor(max_lp, 4));
    max_lp = fmaxf(max_lp, __shfl_xor(max_lp, 2));
    max_lp = fmaxf(max_lp, __shfl_xor(max_lp, 1));
    const float sh = expf(lp - max_lp);
    float tot = sh + __shfl_xor(sh, 2);
    tot = tot + __shfl_xor(tot, 1);
    tot = tot + __shfl_xor(tot, 4);
    const float w = expf(lp - (max_lp + logf(tot))) * route_scale;
    if (shared_ids) shared_ids[b * 8 + lane] = my_top_id;
    out_ids[size_t(b) * 8 + lane] = my_top_id;
    out_weights[size_t(b) * 8 + lane] = w;
  }
}

// One CTA. Count with two 32-slot masks, then compact heavy experts first
// so the final wave isn't full of long-running tiles. No host count read.
__device__ __forceinline__ void build_sp72_oct_cta(
    const int32_t *ids, TrellisDedupPlan *plan, int B) {
  __shared__ unsigned masks[2][kExperts];
  __shared__ int counts[4];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  masks[tid >> 7][tid & 127] = 0;
  __syncthreads();
  if (tid < B * kTopK && unsigned(ids[tid]) < kExperts)
    atomicOr(&masks[warp][ids[tid]], 1u << lane);
  __syncthreads();
  unsigned lo = masks[0][tid & 127], hi = masks[1][tid & 127];
  const int n = __popc(lo) + __popc(hi);
  // Pack hot count in the low half and the rest in the high half.
  const unsigned hot = __ballot(n > 4);
  const unsigned cold = __ballot(n && n <= 4);
  if (tid < kExperts && lane == 0) counts[warp] = __popc(hot) + (__popc(cold) << 16);
  __syncthreads();
  if (tid >= kExperts) return;
  int total = 0, before = 0;
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    total += counts[w];
    if (w < warp) before += counts[w];
  }
  if (!tid) {
    plan->quad_cnt = (total & 0xffff) + (total >> 16);
    plan->pair_cnt = 0;
    plan->_qpad[0] = 0;
  }
  if (!n) return;
  const int base = n > 4 ? (before & 0xffff) : (total & 0xffff) + (before >> 16);
  const int q = base + __popc((n > 4 ? hot : cold) & ((1u << lane) - 1));
  plan->quad_exp[q] = tid;
  plan->quad_n[q] = n;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < n) {
      const int slot = lo ? (__ffs(lo) - 1) : (31 + __ffs(hi));
      plan->quad_s[q + (j >> 2) * kOctSlots][j & 3] = slot;
      if (lo) lo &= lo - 1; else hi &= hi - 1;
    }
  }
}

// A warp owns one token. Keep the per-lane fma order and XOR tree of
// the scalar router: even a one-ulp difference can break a routing tie.
__device__ __forceinline__ float gate_dot8(float s, uint4 x, uint4 w) {
  auto pair = [](float a, uint32_t p, uint32_t q) {
    const float2 u = bf16x2_to_f32x2(p), v = bf16x2_to_f32x2(q);
    return fmaf(u.x, v.x, fmaf(u.y, v.y, a));
  };
  s = pair(s, x.x, w.x);
  s = pair(s, x.y, w.y);
  s = pair(s, x.z, w.z);
  return pair(s, x.w, w.w);
}

// Every expert CTA sees the same input vectors. Give each a disjoint
// aligned run of them; convert directly from the register used by the dot.
__device__ __forceinline__ void gate_store_half(TrellisDedupPlan *plan, int idx, uint4 u) {
  reinterpret_cast<uint4 *>(plan->x_f16)[idx] = make_uint4(
      bf16x2_to_f16x2_clamped(u.x), bf16x2_to_f16x2_clamped(u.y),
      bf16x2_to_f16x2_clamped(u.z), bf16x2_to_f16x2_clamped(u.w));
}

// For large B each token gets its own counter. For 2..8 tokens the last
// expert block finishes every token and builds the optional oct plan.
template<bool Batch, bool Oct, bool Matrix>
__global__ __launch_bounds__(256) void router(
    const uint16_t *x, const uint16_t *w, const float *bias,
    float *logits, uint32_t *cnt, int32_t *ids, float *weights,
    float scale, int B, TrellisDedupPlan *plan) {
  constexpr int vectors = kH/8;
  const int tid = threadIdx.x, warp = tid/32, lane = tid%32;
  const auto *xv = reinterpret_cast<const uint4 *>(x);
  const auto *wv = reinterpret_cast<const uint4 *>(w);
  const int b = Batch ? warp : blockIdx.y;
  if constexpr (!Batch) {
    const int e = blockIdx.x*(blockDim.x/32) + warp;
    float dot = 0;
    #pragma unroll 3
    for (int j=lane; j<vectors; j+=32)
      dot = gate_dot8(dot, xv[b*vectors+j], wv[e*vectors+j]);
    dot = wave_sum(dot);
    if (!lane) logits[b*128+e] = dot;
  } else if constexpr (!Matrix) {
    // Scalar mode: a pair of waves owns one expert. Each reuses W for
    // up to four tokens without changing the per-lane FMA or XOR order.
    const int expert = blockIdx.x*4 + warp/2;
    const int token = (warp&1)*4;
    if (token<B) {
      float dot[4] = {};
      #pragma unroll 3
      for (int i=0; i<vectors/32; ++i) {
        const int col = i*32+lane;
        const uint4 weight = wv[expert*vectors+col];
        #pragma unroll
        for (int t=0; t<4; ++t) if (token+t<B) {
          const int idx = (token+t)*vectors+col;
          const uint4 u = xv[idx];
          if constexpr (Oct) {
            if (warp<2 && ((col/8)&31)==blockIdx.x) gate_store_half(plan,idx,u);
          }
          dot[t] = gate_dot8(dot[t],u,weight);
        }
      }
      #pragma unroll
      for (int t=0; t<4; ++t) if (token+t<B) {
        const float s = wave_sum(dot[t]);
        if (!lane) logits[(token+t)*128+expert] = s;
      }
    }
  } else {
    // Only four columns of the WMMA output are needed. Repeat the W
    // addresses within each half wave so a CTA fetches four experts, not
    // sixteen. The eight K stripes and their FP32 reduction stay in order.
    const int first = blockIdx.x*4, row = lane%16;
    f32x8 dot{};
    #pragma unroll 3
    for (int i=0; i<vectors/16; ++i) {
      const int j = i*16+warp*2+lane/16;
      const int idx = (row<B ? row : 0)*vectors+j;
      const uint4 u = xv[idx];
      if constexpr (Oct) {
        if (row<B && ((j/8)&31)==blockIdx.x) gate_store_half(plan,idx,u);
      }
      dot = wmma_bf16_16x16x16(__builtin_bit_cast(bf16x8,u),
          __builtin_bit_cast(bf16x8,wv[(first+row%4)*vectors+j]), dot);
    }
    __shared__ float partial[8][32];
    #pragma unroll
    for (int t=0; t<8; ++t) if (lane<4) partial[warp][t*4+lane] = dot[t];
    __syncthreads();
    if (tid<B*4) {
      float s = 0;
      #pragma unroll
      for (int w=0; w<8; ++w) s += partial[w][tid];
      logits[(tid/4)*128+first+tid%4] = s;
    }
  }
  // Single agent-scope release/acquire chain, no spin barrier or assumption
  // about how many blocks can be resident. Reset for graph replay.
  __shared__ int last;
  __syncthreads();
  if (!tid) {
    auto *counter = cnt + blockIdx.y;
    last = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x-1;
    if (last) __hip_atomic_store(counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (!last) return;
  __shared__ int32_t selected[kOctSlots];
  if (Batch ? warp<B : !warp)
    gate_select8(logits, bias, ids, weights, scale, b, lane, Oct ? selected : nullptr);
  if constexpr (Oct) {
    __syncthreads();
    build_sp72_oct_cta(selected, plan, B);
  }
}

// FlashInfer CuTe (H=2304) gives one warp a row. Spread the three streams
// over 8 warps but keep the 72 FMA chain per logical lane, then XOR 1..16.
// Reducing 8 partial sums instead can change the rounded BF16 output.
__global__ __launch_bounds__(256) void fused_add_rmsnorm_bf16_kernel(
    uint4 *__restrict__ x, uint4 *__restrict__ residual,
    const uint4 *__restrict__ weight, float eps) {
  constexpr int H = 2304, vectors = H / 8;
  __shared__ float sums[H / 32][32];
  __shared__ float inv;
  const int tid = threadIdx.x, lane = tid % 32;
  const int row = blockIdx.x * vectors;
  uint4 w[2];
  float h[2][8];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = tid + i * 256;
    if (col < vectors) {
      w[i] = weight[col];
      const uint4 a = x[row + col], b = residual[row + col];
      const unsigned u[] = {a.x, a.y, a.z, a.w}, v[] = {b.x, b.y, b.z, b.w};
      unsigned r[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 p = bf16x2_to_f32x2(u[j]), q = bf16x2_to_f32x2(v[j]);
        const float lo = p.x + q.x, hi = p.y + q.y;
        h[i][2*j] = sums[(col / 32) * 8 + 2*j][lane] = lo;
        h[i][2*j+1] = sums[(col / 32) * 8 + 2*j+1][lane] = hi;
        r[j] = pack_bf16x2_f32(lo, hi);
      }
      residual[row + col] = make_uint4(r[0], r[1], r[2], r[3]);
    }
  }
  __syncthreads();
  if (tid < 32) {
    float ss = 0.f;
    #pragma unroll
    for (int j = 0; j < H / 32; ++j) {
      const float v = sums[j][lane];
      ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int mask = 1; mask < 32; mask *= 2) ss += __shfl_xor(ss, mask);
    if (!lane) inv = rsqrtf(ss / float(H) + eps);
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = tid + i * 256;
    if (col < vectors) {
      const unsigned u[] = {w[i].x, w[i].y, w[i].z, w[i].w};
      unsigned out[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 p = bf16x2_to_f32x2(u[j]);
        out[j] = pack_bf16x2_f32(h[i][2*j] * inv * p.x, h[i][2*j+1] * inv * p.y);
      }
      x[row + col] = make_uint4(out[0], out[1], out[2], out[3]);
    }
  }
}

} // namespace sglang_trellis::hip::b5c

namespace sglang_trellis::hip {
extern "C" {
int st_b5c_linear(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    float *part_y,
    uint32_t *sk_cnt,
    uint16_t *out_bf16,
    float *out_f32,
    int B,
    int rows,
    int cols,
    float softcap_val,
    int vocab_mask_from,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  (void)part_y; (void)sk_cnt;
  if (!words || !scales || !x_bf16 || (!out_bf16 && !out_f32)) return -1;
  if (B <= 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -2;

  (void)l2_pin; (void)use_pdl;
  auto err = b5c::project<16, b5c::Kind::Linear>(
      {words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from}, stream_ptr);
  return err == hipSuccess ? 0 : (B <= 16 ? -10 : -20);
}

int st_b5c_linear_rg16_sconv4_decode(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    const uint16_t *sconv_w_bf16,
    const float *sconv_w_f32,
    int64_t sw0,
    int64_t sw1,
    uint16_t *cache_bf16,
    int64_t sc0,
    int64_t sc1,
    const int64_t *indices,
    const uint8_t *mask,
    const uint8_t *track_mask,
    const int64_t *track_indices,
    float sconv_scale,
    uint16_t *out_bf16,
    int B,
    int rows,
    int cols,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  if (!words || !scales || !x_bf16 || (!sconv_w_bf16 && !sconv_w_f32) ||
      !cache_bf16 || !indices || !mask || !out_bf16) return -1;
  if (B <= 0 || B > 16 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -2;

  const Sconv4DecodeArgs sc{
      sconv_w_bf16, sconv_w_f32, sw0, sw1, cache_bf16, sc0, sc1,
      indices, mask, track_mask, track_indices, sconv_scale};
  (void)l2_pin; (void)use_pdl;
  auto err = b5c::project<16, b5c::Kind::Decode>(
      {words, scales, x_bf16, out_bf16, nullptr, B, rows, cols, 0, 0}, stream_ptr, sc);
  return err == hipSuccess ? 0 : (B <= 16 ? -10 : -20);
}

int st_b5c_linear_rg8(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    uint16_t *out_bf16,
    float *out_f32,
    int B,
    int rows,
    int cols,
    float softcap_val,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  if (!words || !scales || !x_bf16 || (!out_bf16 && !out_f32)) return -1;
  if (B <= 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -2;

  (void)l2_pin; (void)use_pdl;
  auto err = b5c::project<8, b5c::Kind::Linear>(
      {words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, 0}, stream_ptr);
  return err == hipSuccess ? 0 : (B <= 16 ? -10 : -20);
}

int st_b5c_linear_rg8_sconv4_decode(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    const uint16_t *sconv_w_bf16,
    const float *sconv_w_f32,
    int64_t sw0,
    int64_t sw1,
    uint16_t *cache_bf16,
    int64_t sc0,
    int64_t sc1,
    const int64_t *indices,
    const uint8_t *mask,
    const uint8_t *track_mask,
    const int64_t *track_indices,
    float sconv_scale,
    uint16_t *out_bf16,
    int B,
    int rows,
    int cols,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  if (!words || !scales || !x_bf16 || (!sconv_w_bf16 && !sconv_w_f32) ||
      !cache_bf16 || !indices || !mask || !out_bf16) return -1;
  if (B <= 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -2;

  const Sconv4DecodeArgs sc{
      sconv_w_bf16, sconv_w_f32, sw0, sw1, cache_bf16, sc0, sc1,
      indices, mask, track_mask, track_indices, sconv_scale};
  (void)l2_pin; (void)use_pdl;
  auto err = b5c::project<8, b5c::Kind::Decode>(
      {words, scales, x_bf16, out_bf16, nullptr, B, rows, cols, 0, 0}, stream_ptr, sc);
  return err == hipSuccess ? 0 : (B <= 16 ? -10 : -20);
}

int st_b5c_kvqr_3src(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *sink_w,
    const uint16_t *x_k,
    const uint16_t *x_v,
    const uint16_t *x_q,
    float *part_y,
    uint32_t *sk_cnt,
    uint16_t *out_bf16,
    int B,
    int cols,
    int k_rg16,
    int v_rg16,
    int b5c_rg16,
    int sink_rows,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  (void)part_y; (void)sk_cnt;
  if (!words || !scales || !x_k || !x_v || !x_q || !out_bf16) return -1;
  if (B <= 0 || cols <= 0 || (cols % 32) != 0 || b5c_rg16 <= 0 || sink_rows < 0) return -2;

  (void)l2_pin; (void)use_pdl;
  auto err = b5c::project<16, b5c::Kind::KV>(
      {words, scales, x_q, out_bf16, nullptr, B, b5c_rg16*16, cols, 0, 0,
       x_k, x_v, sink_w, k_rg16, v_rg16, sink_rows}, stream_ptr);
  return err == hipSuccess ? 0 : (B <= 8 ? -10 : -22);
}

int st_b5c_wo_verify_sconv4(
    const uint32_t *words, const uint32_t *scales, const uint16_t *x,
    const Sconv4VerifyArgs *sc, uint16_t *out,
    int V, int rg8, int pin, int use_pdl, void *stream_ptr)
{
  if (!words || !scales || !x || !sc || !out || V < 1 || V > 8) return -1;
  (void)pin; (void)use_pdl;
  constexpr int kAttentionWidth = 3072; // fixed Inkling2 wo_ud ABI
  b5c::Projection a{words, scales, x, out, nullptr, V, kH, kAttentionWidth, 0, 0};
  return int(rg8 ? b5c::project<8, b5c::Kind::Verify>(a, stream_ptr, {}, *sc)
                 : b5c::project<16, b5c::Kind::Verify>(a, stream_ptr, {}, *sc));
}

int st_inkling2_fused_gate_topk(
    const uint16_t *x_bf16,
    const uint16_t *w_bf16,
    const float *bias_f32,
    float *gate_logits,
    uint32_t *gate_cnt,
    int32_t *out_ids,
    float *out_weights,
    float route_scale,
    int B,
    int use_pdl,
    void *stream_ptr)
{
  if (!x_bf16 || !w_bf16 || !gate_logits || !gate_cnt || !out_ids || !out_weights) return -1;
  if (B <= 0) return 0;
  (void)use_pdl;
  auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
  if (B>=2 && B<=8)
    b5c::router<true,false,true><<<32,256,0,stream>>>(x_bf16, w_bf16, bias_f32,
        gate_logits, gate_cnt, out_ids, out_weights, route_scale, B, nullptr);
  else
    b5c::router<false,false,false><<<dim3(B==1 ? 32 : 16,B),B==1 ? 128 : 256,0,stream>>>(
        x_bf16, w_bf16, bias_f32, gate_logits, gate_cnt, out_ids, out_weights, route_scale, B, nullptr);
  return hipGetLastError() == hipSuccess ? 0 : -10;
}

int st_gate_topk_and_build_oct_plan(
    const uint16_t *x, const uint16_t *w, const float *bias, float *logits, uint32_t *cnt,
    int32_t *ids, float *weights, float scale, int B, TrellisDedupPlan *plan,
    int mode, int use_pdl, void *stream_ptr)
{
  if (!x || !w || !logits || !cnt || !ids || !weights || !plan || B < 2 || B > 8 ||
      (mode != 1 && mode != 2)) return -1;
  (void)use_pdl;
  auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
  if (mode==2)
    b5c::router<true,true,true><<<32,256,0,stream>>>(x,w,bias,logits,cnt,ids,weights,scale,B,plan);
  else
    b5c::router<true,true,false><<<32,256,0,stream>>>(x,w,bias,logits,cnt,ids,weights,scale,B,plan);
  return int(hipGetLastError());
}

int st_fused_add_rmsnorm_bf16(uint16_t *x, uint16_t *residual, const uint16_t *weight,
    float eps, int B, int use_pdl, void *stream_ptr)
{
  if (!x || !residual || !weight || B < 1 || B > 16 ||
      ((uintptr_t(x) | uintptr_t(residual) | uintptr_t(weight)) & 15)) return -1;
  (void)use_pdl;
  b5c::fused_add_rmsnorm_bf16_kernel<<<B,256,0,reinterpret_cast<hipStream_t>(stream_ptr)>>>(
      reinterpret_cast<uint4 *>(x), reinterpret_cast<uint4 *>(residual),
      reinterpret_cast<const uint4 *>(weight), eps);
  return int(hipGetLastError());
}
} // extern C
} // namespace sglang_trellis::hip
