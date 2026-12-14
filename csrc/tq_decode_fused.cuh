// SPDX-License-Identifier: FSL-1.1-ALv2
#pragma once

#include "trellis_common.cuh"
#include "tq_global_kv.cuh"

namespace sglang_trellis {
namespace tq_fused {

constexpr int kTqHq = 24;
constexpr int kTqHkv = 8;
constexpr int kTqGroup = 3;
constexpr int kTqD = 128;
constexpr int kTqDRel = 16;
constexpr int kTqRelExtent = 1024;
constexpr int kTqW = 4;
constexpr int kTqHidden = 2304;
constexpr int kTqStandaloneThreads = 128; // 4 warps

struct TqDecodeFusedArgs {
  const uint16_t *projected;      // [B, proj_stride] BF16 ([K:1024, V:1024, Q:3072, R:384, Gate:3072, Sinks:24])
  int proj_stride;
  const uint16_t *src_k;          // [B, 2304] BF16 (sources.k for dynamic k_sconv weight_proj)
  const uint16_t *src_v;          // [B, 2304] BF16 (sources.v for dynamic v_sconv weight_proj)
  const uint16_t *k_wproj;        // [32, 2304] BF16 (8 kv_heads * 4 taps)
  const uint16_t *v_wproj;        // [32, 2304] BF16
  const void *k_static_w;         // [4, 1024] BF16 or FP32 (lag * sw0 + ch * sw1)
  const void *v_static_w;         // [4, 1024] BF16 or FP32
  int64_t sw0, sw1;
  int w_is_f32;
  uint16_t *k_sconv_cache;        // [num_slots, 3, 1024] BF16
  uint16_t *v_sconv_cache;        // [num_slots, 3, 1024] BF16
  int64_t sc0, sc1;
  const int64_t *sconv_indices;   // [B]
  const uint8_t *sconv_mask;      // [B]
  const uint8_t *track_mask;      // [B] or nullptr
  const int64_t *track_indices;   // [B] or nullptr
  const void *q_scale;            // [24, 128] BF16 or FP32
  const void *r_scale;            // [24, 16] BF16 or FP32
  int scale_is_f32;
  const uint16_t *rel_proj_T;     // [1024, 16] BF16
  const float *signs;             // [128] FP32 RHT signs (+1/-1)
  uint32_t *tq_words;             // [pool_size, 8, 32]
  uint32_t *tq_scales;            // [pool_size, 8]
  int32_t *loc_to_pk;             // [pool_size] (optional, nullptr disables pk)
  uint32_t *pk_bitmap;            // [pk_cap / 32]
  uint32_t *pk_hint;              // [1]
  uint16_t *pk_k_rot;             // [pk_cap, 8, 128]
  uint16_t *pk_v_rot;             // [pk_cap, 8, 128]
  int pk_cap;
  int manage_pk;                  // 1 on global visit 0, else 0
  const int32_t *req_to_token;    // [max_reqs, req_stride]
  int req_stride;
  const int32_t *req_idx;         // [B]
  const int64_t *positions;       // [B]
  const int32_t *seq_lens;        // [B]
  const int64_t *out_cache_loc;   // [B]
  float softmax_scale;
  float qk_threshold;
  float rel_threshold;
  float clip_eps;
  float norm_eps;
  float tau_floor_rcp;            // 1.0f / 8192.0f (<=0 disables log scaling)
  float tau_alpha;                // 0.1f
  float *part_o;                  // [num_splits, B, 24, 128] FP32 (rotated space!)
  float *part_m;                  // [num_splits, B, 24] FP32 (log2-space or natural-log matching tq_global_kv.cuh)
  float *part_l;                  // [num_splits, B, 24] FP32
  uint32_t *split_cnt;            // [B * 8] uint32 (zeroed, self-resetting)
  uint16_t *out_bf16;             // [B, 3072] BF16
  int B;
  int num_splits;
};

// Preserve the four-way token order of tq_attn_split_gqa3_kernel even in a
// six-warp CTA. The extra warps can prepare Q/R alongside the dynamic dots.
constexpr int kStreams = 4;
constexpr int kOffV = kTqHkv * kTqD;
constexpr int kOffQ = 2 * kOffV;
constexpr int kOffR = kOffQ + kTqHq * kTqD;
constexpr int kOffGate = kOffR + kTqHq * kTqDRel;
constexpr int kOffSinks = kOffGate + kTqHq * kTqD;

struct alignas(16) TqSmem {
  union {
    // One source and four weights per warp. Pad rows by eight words so
    // the four simultaneous MMA columns don't all hit the same banks.
    uint32_t tile[4][5][128 + 8];
    struct {
      float2 k[256], v[64];
      float bias[3][32];
      int32_t loc[32];
      float m[3][4], l[3][4];
      float4 o[3][4][32];
    } attn;
  };
  float q[3][128];
  uint16_t r[3][16];
  float kv[2][128]; // convolution result, then the rounded prefix rotations
  float dyn[2][3][4];
  float coeff[2];
  int pk;
  uint32_t word[32], scales;
  int last;
};
constexpr size_t kTqFusedSmemBytes = sizeof(TqSmem);
static_assert(kTqFusedSmemBytes <= 16 * 1024);

__device__ __forceinline__ float bf(float x) { return bf16_to_f32(f32_to_bf16(x)); }

__device__ __forceinline__ float weight(const void *p, int64_t i, int fp32) {
  return fp32 ? __ldg(static_cast<const float *>(p) + i)
              : bf16_to_f32(__ldg(static_cast<const uint16_t *>(p) + i));
}

__device__ __forceinline__ float rsqrt_approx(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float clip(float sum, float threshold, float eps) {
  const float norm = sum > 0.f ? __fmul_rn(sum, rsqrt_approx(sum)) : 0.f;
  const float c = __fdiv_rn(threshold, __fadd_rn(eps, norm));
  return c >= 1.f ? 1.f : c;
}

template <int N>
__device__ __forceinline__ float lane_sum(float x) {
  #pragma unroll
  for (int i = N / 2; i; i >>= 1)
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, i));
  return x;
}

// Only the first eight rows of the m16n8k16 result are needed. Repeat A
// in the bottom half; both the dynamic taps and rel use BF16 tensor dots.
__device__ __forceinline__ void mma(float &x, float &y, uint32_t a0, uint32_t a1,
                                    uint32_t b0, uint32_t b1) {
  float z = 0.f, w = 0.f;
  mma_m16n8k16_bf16_portable(x, y, z, w, a0, a0, a1, a1, b0, b1);
}

template <bool CG>
__device__ __forceinline__ uint16_t tq_ld_u16(const uint16_t *p) {
  if constexpr (CG) return ld_global_cg_u16(p);
  return *p;
}

template <bool CG>
__device__ __forceinline__ uint4 tq_ld_v4(const uint4 *p) {
  if constexpr (CG) return ld_global_cg_v4(p);
  return *p;
}

template <bool CG>
__device__ __forceinline__ void tq_st_u16(uint16_t *p, uint16_t v) {
  if constexpr (CG) st_global_cg_u16(p, v);
  else *p = v;
}

// linear_k_group_partials_pair: reset the MMA accumulator at 1024 and
// 2048, then add the three FP32 partials in group order before rounding.
template <bool CG = false>
__device__ __forceinline__ void dynamic_dots(const TqDecodeFusedArgs &a, TqSmem &s,
                                             int b, int h, int warp, int lane) {
  const int v = warp >> 1;
  const uint16_t *src = (v ? a.src_v : a.src_k) + size_t(b) * kTqHidden;
  const uint16_t *weights = (v ? a.v_wproj : a.k_wproj) + h * 4 * kTqHidden;
  auto &tile = s.tile[warp];
  #pragma unroll 1
  for (int group = warp & 1; group < 3; group += 2) {
    float x = 0.f, y = 0.f;
    #pragma unroll 1
    for (int base = group * 1024; base < min(kTqHidden, (group + 1) * 1024); base += 256) {
      const int i = base + lane * 8;
      reinterpret_cast<uint4 *>(tile[0])[lane] = tq_ld_v4<CG>(reinterpret_cast<const uint4 *>(src + i));
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        reinterpret_cast<uint4 *>(tile[1 + j])[lane] = ld_w_v4(weights + j * kTqHidden + i);
      __syncwarp();
      #pragma unroll 4
      for (int step = 0; step < 16; ++step) {
        const int k = step * 8 + (lane & 3);
        const uint32_t *wt = tile[1 + ((lane >> 2) & 3)];
        mma(x, y, tile[0][k], tile[0][k + 4], wt[k], wt[k + 4]);
      }
      __syncwarp();
    }
    if (lane < 2) {
      s.dyn[v][group][lane * 2] = x;
      s.dyn[v][group][lane * 2 + 1] = y;
    }
  }
}

// As in the decode prologue, eight lanes own a head; for R only the
// first two lanes have data. Round before *and* after the tau scaling.
template <bool REL, bool CG = false>
__device__ __forceinline__ void prepare_qr(const TqDecodeFusedArgs &a, TqSmem &s,
                                           const uint16_t *row, int h, int pos, int lane) {
  constexpr int dim = REL ? kTqDRel : kTqD;
  constexpr int halves = REL ? 1 : 2;
  const int g = lane >> 3, l = lane & 7;
  const bool valid = g < 3 && (!REL || l < 2);
  float tau = 1.f;
  if (a.tau_floor_rcp > 0.f) {
    const float ratio = fmaxf(__fmul_rn(float(pos + 1), a.tau_floor_rcp), 1.f);
    tau = __fadd_rn(1.f, __fmul_rn(a.tau_alpha, logf(ratio)));
  }
  float v[halves][8];
  float sum = 0.f;
  if (valid) {
    #pragma unroll
    for (int i = 0; i < halves; ++i) {
      const int off = (h * 3 + g) * dim + i * 64 + l * 8;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float scale = weight(REL ? a.r_scale : a.q_scale, off + j, a.scale_is_f32);
        const float x = __fmul_rn(bf16_to_f32(tq_ld_u16<CG>(row + (REL ? kOffR : kOffQ) + off + j)), scale);
        v[i][j] = x;
        sum = __fmaf_rn(x, x, sum);
      }
    }
  }
  const float c = clip(lane_sum<8>(sum), REL ? a.rel_threshold : a.qk_threshold, a.clip_eps);
  if (valid) {
    #pragma unroll
    for (int i = 0; i < halves; ++i) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        float x = __fmul_rn(v[i][j], c);
        if (a.tau_floor_rcp > 0.f) x = __fmul_rn(bf(x), tau);
        if constexpr (REL) s.r[g][l * 8 + j] = f32_to_bf16(x);
        else s.q[g][i * 64 + l * 8 + j] = bf(x);
      }
    }
  }
}

template <bool CG = false>
__device__ __forceinline__ void convolve(const TqDecodeFusedArgs &a, TqSmem &s,
                                         const uint16_t *row, int b, int h, int tid) {
  const int ch = h * kTqD + tid;
  const int64_t slot = a.sconv_indices[b];
  const bool cached = a.sconv_mask[b] && slot > 0;
  const bool track = cached && a.track_mask && a.track_mask[b];
  #pragma unroll 1
  for (int v = 0; v < 2; ++v) {
    uint16_t *cache = v ? a.v_sconv_cache : a.k_sconv_cache;
    const void *w = v ? a.v_static_w : a.k_static_w;
    uint16_t raw[4];
    raw[0] = tq_ld_u16<CG>(row + v * kOffV + ch);
    float acc = 0.f;
    #pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
      if (lag) raw[lag] = cached ? cache[slot * a.sc0 + (3 - lag) * a.sc1 + ch] : 0;
      const float wt = __fadd_rn(weight(w, lag * a.sw0 + ch * a.sw1, a.w_is_f32), s.dyn[v][0][lag]);
      const float val = bf16_to_f32(raw[lag]);
      acc = lag ? __fmaf_rn(val, wt, acc) : __fmul_rn(val, wt);
    }
    if (cached) {
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
        cache[slot * a.sc0 + j * a.sc1 + ch] = raw[2 - j];
        if (track) cache[a.track_indices[b] * a.sc0 + j * a.sc1 + ch] = raw[2 - j];
      }
    }
    s.kv[v][tid] = bf(__fmul_rn(__fadd_rn(acc, bf16_to_f32(raw[0])), 0.3333333432674408f));
  }
}

template <bool V>
__device__ __forceinline__ float kv_coeff(const TqDecodeFusedArgs &a, TqSmem &s, int lane) {
  constexpr int width = V ? 4 : 8;
  constexpr int lanes = 64 / width;
  float sum = 0.f;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    #pragma unroll
    for (int j = 0; j < width; ++j) {
      const float val = s.kv[V][64 * half + width * (lane % lanes) + j];
      sum = __fmaf_rn(val, val, sum);
    }
  }
  const float total = lane_sum<lanes>(sum);
  if constexpr (V) return rsqrt_approx(__fmaf_rn(total, 1.f / 128.f, a.norm_eps));
  return clip(total, a.qk_threshold, a.clip_eps);
}

__device__ __forceinline__ int claim_bit(const TqDecodeFusedArgs &a) {
  const int count = a.pk_cap / 32; // bitmap capacity is rounded to whole words
  if (!count) return -1;
  int wi = int(atomicAdd(a.pk_hint, 1u) % unsigned(count));
  for (int n = 0; n < count; ++n) {
    uint32_t word = ld_global_acq_u32(a.pk_bitmap + wi);
    while (~word != 0u) {
      const int bit = __ffs(~word) - 1;
      const uint32_t mask = 1u << bit;
      word = atomicOr(a.pk_bitmap + wi, mask);
      if (!(word & mask)) return wi * 32 + bit;
    }
    if (++wi == count) wi = 0;
  }
  return -1;
}

// A winning CTA never waits for another head to be scheduled. Only its
// thread zero publishes the mapping; the other seven heads acquire it.
__device__ __forceinline__ int prefix_id(const TqDecodeFusedArgs &a, int64_t loc, int pos, int h) {
  if (!a.loc_to_pk || loc <= 0) return -1;
  int32_t *slot = a.loc_to_pk + loc;
  if (pos >= tq::kPrefixKeep) {
    if (a.manage_pk && h == 0 && a.pk_bitmap) {
      const int old = atomicExch(slot, -1);
      if (old >= 0 && old < a.pk_cap) atomicAnd(a.pk_bitmap + (old >> 5), ~(1u << (old & 31)));
    }
    return -1;
  }
  if (!a.pk_k_rot || !a.pk_v_rot) return -1;
  auto *p = reinterpret_cast<uint32_t *>(slot);
  if (a.manage_pk && a.pk_bitmap && a.pk_hint && a.pk_cap > 0 && atomicCAS(slot, -1, -2) == -1) {
    const int id = claim_bit(a);
    st_global_rel_u32(p, uint32_t(id));
    return id;
  }
  int id;
  do { id = int(ld_global_acq_u32(p)); } while (id == -2);
  return id;
}

// Same per-lane transpose as tq_store_slots. Keep the packed word and
// rounded scales locally: the current token must not use an incoherent
// read-only load of the slot this CTA just wrote.
__device__ __forceinline__ void store_current(const TqDecodeFusedArgs &a, TqSmem &s,
                                              int64_t loc, int h, int lane) {
  uint32_t codes = 0, scales = 0;
  #pragma unroll
  for (int v = 0; v < 2; ++v) {
    float x[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      x[i] = bf(__fmul_rn(s.kv[v][lane + i * 32], s.coeff[v]));
    const float sq = warp_sum32(fmaf(x[0], x[0], fmaf(x[1], x[1], fmaf(x[2], x[2], x[3] * x[3]))));
    const __half rh = __float2half(sqrtf(sq * (1.f / 128.f)));
    const float rms = __half2float(rh);
    const float inv = rms > 0.f ? 1.f / rms : 0.f;
    scales |= uint32_t(__half_as_ushort(rh)) << (v * 16);
    #pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= a.signs[lane + i * 32];
    tq::fwht128_warp(x[0], x[1], x[2], x[3], lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = lane + 32 * i;
      if (s.pk >= 0) {
        const uint16_t val = f32_to_bf16(x[i]);
        (v ? a.pk_v_rot : a.pk_k_rot)[(size_t(s.pk) * kTqHkv + h) * kTqD + d] = val;
        s.kv[v][d] = bf16_to_f32(val);
      }
      const float u = x[i] * inv;
      const uint32_t code = v ? tq::quantize_lloyd_max<3>(u) : tq::quantize_lloyd_max<4>(u);
      codes |= code << (8 * i + 4 * v);
    }
  }
  uint32_t word = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t pair = __shfl_sync(0xffffffffu, codes, (lane & 7) * 4 + i) >> (8 * (lane >> 3));
    word |= ((pair & 15u) << (4 * i)) | (((pair >> 4) & 7u) << (16 + 3 * i));
  }
  s.word[lane] = word;
  if (!lane) s.scales = scales;
  if (loc > 0) {
    const size_t tok_h = size_t(loc) * kTqHkv + h;
    a.tq_words[tok_h * 32 + lane] = word;
    if (!lane) a.tq_scales[tok_h] = scales;
  }
}

// Compute just this tile of R @ rel_proj. A warp handles eight distances
// at once, in reverse distance order. No intermediate global bias tensor.
__device__ __forceinline__ void relative(const TqDecodeFusedArgs &a, TqSmem &s,
                                         int base_dist, int lane, int warp) {
  const int g = lane >> 2, t = lane & 3;
  const int dist = base_dist - 8 * warp - g;
  const auto *r = reinterpret_cast<const uint32_t *>(s.r[g % 3]);
  uint32_t b0 = 0, b1 = 0;
  if (unsigned(dist) < kTqRelExtent) {
    const auto *col = reinterpret_cast<const uint32_t *>(a.rel_proj_T + dist * kTqDRel);
    b0 = col[t]; b1 = col[t + 4];
  }
  float x = 0.f, y = 0.f;
  mma(x, y, r[t], r[t + 4], b0, b1);
  if (g < 3) {
    s.attn.bias[g][warp * 8 + t * 2] = bf(x) * tq::kLog2e;
    s.attn.bias[g][warp * 8 + t * 2 + 1] = bf(y) * tq::kLog2e;
  }
}

struct Token {
  uint32_t word, scales;
  int pk;
  bool current;
};

__device__ __forceinline__ Token fetch(const TqDecodeFusedArgs &a, const TqSmem &s,
                                        int h, int pos, int t, int lane, bool prefix) {
  if (t == pos) return {s.word[lane], s.scales, s.pk, true};
  const int loc = s.attn.loc[t & 31];
  if (prefix && t < tq::kPrefixKeep) {
    const int id = a.loc_to_pk[loc];
    if (id >= 0) return {0, 0, id, false};
  }
  const size_t i = size_t(loc) * kTqHkv + h;
  return {ld_w_u32(a.tq_words + i * 32 + lane), ld_w_u32_noprefetch(a.tq_scales + i), -1, false};
}

__device__ __forceinline__ float4 prefix_vec(const uint16_t *p, int lane) {
  const uint2 u = reinterpret_cast<const uint2 *>(p)[lane];
  return make_float4(bf16_to_f32(uint16_t(u.x)), bf16_to_f32(uint16_t(u.x >> 16)),
                     bf16_to_f32(uint16_t(u.y)), bf16_to_f32(uint16_t(u.y >> 16)));
}

// Keep the scale outside the dot (and fold V's into p), just as in the
// unfused GQA3 path. Scaling the four components first changes rounding.
__device__ __forceinline__ void score(const TqSmem &s, const float4 (&q)[3], int j, bool bias,
                                      float4 k, float kr, float (&sc)[3]) {
  #pragma unroll
  for (int g = 0; g < 3; ++g) {
    const float dot = fmaf(q[g].x, k.x, fmaf(q[g].y, k.y, fmaf(q[g].z, k.z, q[g].w * k.w)));
    sc[g] = fmaf(warp_sum32(dot), kr, bias ? s.attn.bias[g][j] : 0.f);
  }
}

__device__ __forceinline__ float4 key(const TqSmem &s, uint32_t w) {
  const float2 x = s.attn.k[w & 255u], y = s.attn.k[(w >> 8) & 255u];
  return make_float4(x.x, x.y, y.x, y.y);
}
__device__ __forceinline__ float4 value(const TqSmem &s, uint32_t w) {
  const float2 x = s.attn.v[(w >> 16) & 63u], y = s.attn.v[(w >> 22) & 63u];
  return make_float4(x.x, x.y, y.x, y.y);
}

struct Online {
  float m, l;
  float4 o;
};

__device__ __forceinline__ void attend(const TqDecodeFusedArgs &a, TqSmem &s, int h, int b,
                                        int pos, int start, int end, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  const int32_t *req = a.req_to_token + size_t(a.req_idx[b]) * a.req_stride;
  float4 q[3];
  Online state[3] = {};
  #pragma unroll
  for (int g = 0; g < 3; ++g) {
    q[g] = reinterpret_cast<const float4 *>(s.q[g])[lane];
    state[g].m = -1e38f;
  }
  const bool pk_enabled = a.loc_to_pk && a.pk_k_rot && a.pk_v_rot;
  #pragma unroll 1
  for (int base = start; base < end; base += 32) {
    const int stop = min(end - base, 32);
    const bool bias = pos - (base + stop - 1) < kTqRelExtent;
    const bool prefix = pk_enabled && base < tq::kPrefixKeep;
    if (tid < stop && base + tid < pos) s.attn.loc[tid] = req[base + tid];
    if (bias && warp < kStreams) relative(a, s, pos - base, lane, warp);
    __syncthreads();
    // The mixed prefix tile uses single-token online updates. Every
    // subsequent tile takes two strided positions per softmax update.
    if (warp < kStreams) {
      #pragma unroll 1
      for (int j = warp; j < stop; j += prefix ? 4 : 8) {
        const bool pair = !prefix && j + 4 < stop;
        const Token x = fetch(a, s, h, pos, base + j, lane, prefix);
        Token y{};
        if (pair) y = fetch(a, s, h, pos, base + j + 4, lane, false);
        float4 k0;
        float kr = 1.f, vr = 1.f;
        if (x.pk < 0) {
          kr = __half2float(__ushort_as_half(uint16_t(x.scales)));
          vr = __half2float(__ushort_as_half(uint16_t(x.scales >> 16)));
          k0 = key(s, x.word);
        } else if (x.current) {
          k0 = reinterpret_cast<const float4 *>(s.kv[0])[lane];
        } else {
          const size_t off = (size_t(x.pk) * kTqHkv + h) * kTqD;
          k0 = prefix_vec(a.pk_k_rot + off, lane);
        }
        float sx[3], sy[3];
        score(s, q, j, bias, k0, kr, sx);
        if (pair) score(s, q, j + 4, bias, key(s, y.word),
                        __half2float(__ushort_as_half(uint16_t(y.scales))), sy);
        // Decode v0/v1 AFTER both scores so k0 and v0 live ranges do not overlap (-4 GPRs!).
        float4 v0;
        if (x.pk < 0) {
          v0 = value(s, x.word);
        } else if (x.current) {
          v0 = reinterpret_cast<const float4 *>(s.kv[1])[lane];
        } else {
          const size_t off = (size_t(x.pk) * kTqHkv + h) * kTqD;
          v0 = prefix_vec(a.pk_v_rot + off, lane);
        }
        const float vr1 = __half2float(__ushort_as_half(uint16_t(y.scales >> 16)));
        float4 v1;
        if (pair) v1 = value(s, y.word);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
          Online &st = state[g];
          const float mx = pair && sy[g] > sx[g] ? sy[g] : sx[g];
          const float m = mx > st.m ? mx : st.m;
          const float alpha = tq::fast_exp2f(st.m - m);
          const float p0 = tq::fast_exp2f(sx[g] - m);
          const float p1 = pair ? tq::fast_exp2f(sy[g] - m) : 0.f;
          st.m = m;
          st.l = fmaf(st.l, alpha, p0 + p1);
          const float pv = p0 * vr;
          st.o.x = fmaf(st.o.x, alpha, pv * v0.x);
          st.o.y = fmaf(st.o.y, alpha, pv * v0.y);
          st.o.z = fmaf(st.o.z, alpha, pv * v0.z);
          st.o.w = fmaf(st.o.w, alpha, pv * v0.w);
          if (pair) {
            const float pv1 = p1 * vr1;
            st.o.x = fmaf(pv1, v1.x, st.o.x);
            st.o.y = fmaf(pv1, v1.y, st.o.y);
            st.o.z = fmaf(pv1, v1.z, st.o.z);
            st.o.w = fmaf(pv1, v1.w, st.o.w);
          }
        }
      }
    }
    __syncthreads();
  }
  if (warp < kStreams) {
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
      if (!lane) {
        s.attn.m[g][warp] = state[g].l > 0.f ? state[g].m * tq::kLn2 : -1e38f;
        s.attn.l[g][warp] = state[g].l;
      }
      s.attn.o[g][warp][lane] = state[g].o;
    }
  }
}

template <bool CG = false>
__device__ __forceinline__ void finish(const TqDecodeFusedArgs &a, const uint16_t *row,
                                       size_t head, int qh, int lane, Online st) {
  const float sink = bf16_to_f32(tq_ld_u16<CG>(row + kOffSinks + qh));
  const float m = sink > st.m ? sink : st.m;
  const float scale = expf(st.m - m);
  const float den = st.l * scale + expf(sink - m);
  float x[4] = {st.o.x, st.o.y, st.o.z, st.o.w};
  // The one-split kernel multiplies before division; the last-CTA path
  // hoists the common normalization. Keep both rounding orders intact.
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    x[i] = a.num_splits == 1 ? (x[i] * scale) / den : x[i] * (scale / den);
  tq::fwht128_warp(x[0], x[1], x[2], x[3], lane);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    const float val = x[i] * a.signs[d];
    const float gate = 1.f + expf(-bf16_to_f32(tq_ld_u16<CG>(row + kOffGate + qh * kTqD + d)));
    tq_st_u16<CG>(a.out_bf16 + head * kTqD + d, f32_to_bf16(a.num_splits == 1 ? val * (1.f / gate) : val / gate));
  }
}

template <bool CG = false>
__device__ __forceinline__ void combine(const TqDecodeFusedArgs &a, TqSmem &s, int bh, int sp,
                                        int tid, const uint16_t *row, bool empty_split = false) {
  const int g = tid >> 5, lane = tid & 31;
  const size_t head = size_t(bh) * kTqGroup + g;
  const int qh = (bh % kTqHkv) * kTqGroup + g;
  const size_t stride = size_t(a.B) * kTqHq;
  if (empty_split) {
    if (tid < 3) {
      const size_t idx = sp * stride + size_t(bh) * kTqGroup + tid;
      st_global_cg_f32(a.part_m + idx, -1e38f);
      st_global_cg_f32(a.part_l + idx, 0.f);
    }
  } else if (g < 3) {
    Online st = {-1e38f, 0.f, {}};
    #pragma unroll
    for (int w = 0; w < kStreams; ++w)
      if (s.attn.l[g][w] > 0.f && s.attn.m[g][w] > st.m) st.m = s.attn.m[g][w];
    #pragma unroll
    for (int w = 0; w < kStreams; ++w) {
      if (s.attn.l[g][w] > 0.f) {
        const float sc = expf(s.attn.m[g][w] - st.m);
        st.l += s.attn.l[g][w] * sc;
        const float4 o = s.attn.o[g][w][lane];
        st.o.x = fmaf(o.x, sc, st.o.x);
        st.o.y = fmaf(o.y, sc, st.o.y);
        st.o.z = fmaf(o.z, sc, st.o.z);
        st.o.w = fmaf(o.w, sc, st.o.w);
      }
    }
    if (a.num_splits == 1) {
      s.attn.o[g][0][lane] = st.o;
      __syncwarp();
      const float *p = reinterpret_cast<const float *>(s.attn.o[g][0]) + lane;
      st.o = make_float4(p[0], p[32], p[64], p[96]);
      finish<CG>(a, row, head, qh, lane, st);
    } else {
      const size_t idx = sp * stride + head;
      if (!lane) {
        st_global_cg_f32(a.part_m + idx, st.m);
        st_global_cg_f32(a.part_l + idx, st.l);
      }
      st_global_cg_f32x4(a.part_o + idx * kTqD + lane * 4, st.o);
    }
  }
  if (a.num_splits == 1) return;

  // Publish all three heads together. Every CTA participates, even if
  // proportional tiling gave it no tokens. No spinning on split order.
  fence_acq_rel_gpu();
  __syncthreads();
  if (!tid) {
    uint32_t *cnt = a.split_cnt + bh;
    s.last = atom_acq_rel_add_u32(cnt, 1u) == unsigned(a.num_splits - 1);
    if (s.last) st_global_rel_u32(cnt, 0);
  }
  __syncthreads();
  if (!s.last || g >= 3) return;
  fence_acq_rel_gpu();

  // Warp-parallel split-stats load + vectorized float4 partial reduction (up to 64 splits!).
  const int ns = a.num_splits;
  float m_lo = -1e38f, m_hi = -1e38f;
  float l_lo = 0.f, l_hi = 0.f;
  if (lane < ns) {
    const size_t idx0 = size_t(lane) * stride + head;
    l_lo = ld_global_cg_f32(a.part_l + idx0);
    m_lo = (l_lo > 0.f) ? ld_global_cg_f32(a.part_m + idx0) : -1e38f;
  }
  if (lane + 32 < ns) {
    const size_t idx1 = size_t(lane + 32) * stride + head;
    l_hi = ld_global_cg_f32(a.part_l + idx1);
    m_hi = (l_hi > 0.f) ? ld_global_cg_f32(a.part_m + idx1) : -1e38f;
  }
  float m_max = fmaxf(m_lo, m_hi);
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1)
    m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));

  const float c_lo = (l_lo > 0.f && m_max > -1e37f) ? tq::fast_exp2f((m_lo - m_max) * tq::kLog2e) : 0.f;
  const float c_hi = (l_hi > 0.f && m_max > -1e37f) ? tq::fast_exp2f((m_hi - m_max) * tq::kLog2e) : 0.f;
  float *s_corr = reinterpret_cast<float *>(s.attn.k) + g * 64;
  if (lane < ns) s_corr[lane] = c_lo;
  if (lane + 32 < ns) s_corr[lane + 32] = c_hi;
  const float l_tot = lane_sum<32>(fmaf(l_lo, c_lo, l_hi * c_hi));
  __syncwarp();

  float4 o_tot = make_float4(0.f, 0.f, 0.f, 0.f);
  if (l_tot > 0.f) {
    #pragma unroll 1
    for (int i = 0; i < ns; ++i) {
      const float sc = s_corr[i];
      if (sc > 0.f) {
        const size_t idx = size_t(i) * stride + head;
        const float4 ov = ld_global_cg_f32x4(a.part_o + idx * kTqD + lane * 4);
        o_tot.x = fmaf(ov.x, sc, o_tot.x);
        o_tot.y = fmaf(ov.y, sc, o_tot.y);
        o_tot.z = fmaf(ov.z, sc, o_tot.z);
        o_tot.w = fmaf(ov.w, sc, o_tot.w);
      }
    }
  }
  // Transpose lane*4 -> lane + 32*i for warp FWHT128 inside finish().
  s.attn.o[g][0][lane] = o_tot;
  __syncwarp();
  const float *p = reinterpret_cast<const float *>(s.attn.o[g][0]) + lane;
  Online st = {m_max, l_tot, make_float4(p[0], p[32], p[64], p[96])};
  finish<CG>(a, row, head, qh, lane, st);
}

template <int WARPS, bool USE_PDL>
__device__ __forceinline__ void tq_decode_fused_gqa3_phase(
    const TqDecodeFusedArgs &a, int bh, int sp, int tid, void *smem_raw) {
  static_assert(WARPS == 4 || WARPS == 6);
  constexpr bool kCoherentIO = !USE_PDL;
  auto &s = *static_cast<TqSmem *>(smem_raw);
  const int b = bh / kTqHkv, h = bh % kTqHkv;
  const int warp = tid >> 5, lane = tid & 31;
  const bool store = sp == a.num_splits - 1;
  if constexpr (USE_PDL) {
    pdl_wait();
    pdl_launch_dependents();
  }
  const int pos = int(a.positions[b]);
  const int visible = min(pos + 1, a.seq_lens[b]);
  if (visible <= 0) {
    if (store && tid < kTqD) {
      #pragma unroll
      for (int g = 0; g < 3; ++g) tq_st_u16<kCoherentIO>(a.out_bf16 + (size_t(bh) * 3 + g) * kTqD + tid, 0);
    }
    return;
  }
  const uint16_t *row = a.projected + size_t(b) * a.proj_stride;
  const int tiles = (visible + 31) >> 5;
  const int start = (tiles * sp / a.num_splits) << 5;
  const int end = min(visible, (tiles * (sp + 1) / a.num_splits) << 5);
  const bool empty_split = (start >= end) && !store;
  if (!empty_split) {
    if (store && warp < 4) dynamic_dots<kCoherentIO>(a, s, b, h, warp, lane);
    if (warp == WARPS - 2) prepare_qr<false, kCoherentIO>(a, s, row, h, pos, lane);
    if (warp == WARPS - 1) prepare_qr<true, kCoherentIO>(a, s, row, h, pos, lane);
    __syncthreads();
    if (store) {
      if (tid < 8) {
        auto &d = s.dyn[tid >> 2];
        const int j = tid & 3;
        d[0][j] = bf(__fadd_rn(__fadd_rn(d[0][j], d[1][j]), d[2][j]));
      }
      if (tid == 32) s.pk = prefix_id(a, a.out_cache_loc[b], pos, h);
      __syncthreads();
      if (tid < kTqD) convolve<kCoherentIO>(a, s, row, b, h, tid);
      __syncthreads();
      if (warp < 2) {
        const float c = warp ? kv_coeff<true>(a, s, lane) : kv_coeff<false>(a, s, lane);
        if (!lane) s.coeff[warp] = c;
      }
      __syncthreads();
      if (warp == 3) store_current(a, s, a.out_cache_loc[b], h, lane);
    }
    if (warp < 3) {
      float x[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) x[i] = s.q[warp][lane + 32 * i] * a.signs[lane + 32 * i];
      tq::fwht128_warp(x[0], x[1], x[2], x[3], lane);
      #pragma unroll
      for (int i = 0; i < 4; ++i) s.q[warp][lane + 32 * i] = x[i] * (a.softmax_scale * tq::kLog2e);
    }
    for (int i = tid; i < 256; i += WARPS * 32)
      s.attn.k[i] = make_float2(tq::kK4Centers[i & 15], tq::kK4Centers[i >> 4]);
    if (tid < 64) s.attn.v[tid] = make_float2(tq::kV3Centers[tid & 7], tq::kV3Centers[tid >> 3]);
    __syncthreads();
    attend(a, s, h, b, pos, start, end, tid);
    __syncthreads();
  }
  combine<kCoherentIO>(a, s, bh, sp, tid, row, empty_split);
  // Persistent callers can immediately reuse smem_raw after this phase.
  if constexpr (!USE_PDL) __syncthreads();
}

__global__ __launch_bounds__(kTqStandaloneThreads, 5) void tq_decode_fused_gqa3_kernel(TqDecodeFusedArgs a) {
  __shared__ __align__(16) unsigned char s_buf[kTqFusedSmemBytes];
  tq_decode_fused_gqa3_phase<4, true>(a, int(blockIdx.x), int(blockIdx.y), threadIdx.x, s_buf);
}

} // namespace tq_fused
} // namespace sglang_trellis
