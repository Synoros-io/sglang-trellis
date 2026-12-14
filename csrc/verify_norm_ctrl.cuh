// SPDX-License-Identifier: FSL-1.1-ALv2
// Copyright 2026 Synoros
//
// High-occupancy, zero-dyn-SMEM, L2-cached Inkling-2 TARGET_VERIFY (`bs=1, B in 1..8`)
// Pre-Attn / Pre-MLP AttnRes + Loop Message Controller + RMSNorm + Router + BGQ2 Plan.
//
// Eliminates the three bottlenecks measured on RTX PRO 6000 (`pre_attn 3.09ms + pre_mlp 3.15ms`):
//   1. Zero redundant norm recomputation (each token/stream normalized ONCE, not 16-48x).
//   2. Zero 72 KiB SMEM 1-CTA/SM throttling (0 B dynamic SMEM across every kernel -> 4-6 CTAs/SM).
//   3. Full GPU saturation: 192 CTAs for loop `ctrl_down` (64 rank x 3 streams), 216 CTAs for
//      `ctrl_up_merge` (72 col-tiles x 3 streams), 128 CTAs for exact FP32 router (1 CTA/expert),
//      all using normal L2-cached loads/stores instead of uncached `.cg` DRAM bypasses.

#pragma once

#include <cooperative_groups.h>
#include "trellis_common.cuh"
#include "trellis_moe_kernels.cuh"

namespace sglang_trellis {
namespace verify_nc {

constexpr int kD = 2304;
constexpr int kRank = 64;
constexpr int kBlock = 256;
constexpr int kWarps = 8;
constexpr int kElems = kD / kBlock; // 9 exact
constexpr float kInvD = 1.0f / float(kD);
constexpr int kExperts = 128;
constexpr int kTopK = 8;
constexpr int kMaxB = 8;
constexpr int kUpColsPerCta = 32;
constexpr int kUpTiles = kD / kUpColsPerCta; // 72 exact (72*3 = 216 CTAs!)
constexpr int32_t kQuadBitGroupedMagic = 0x42475132; // BGQ2

// SM12x SGLang bottleneck, after pre_attn_mix_cross_s1 or pre_mlp_mix_s1.
// These are the caller's contiguous buffers, not the engine's CtrlScratch.
struct Bottleneck {
  const uint16_t *cat, *down, *gain, *forget;
  const float *mix, *msg;
  const uint16_t *norm;
  uint16_t *h;
  float *fg;
  uint16_t *out;
  int tokens, mix_streams, norm_streams;
  float eps;
};

// As in SGLang's M<=8 path, g is the token on A and the output column
// on B. The two halves of the accumulator are independent; we need only
// the first eight rows. Preserve the four interleaved k16 steps per k64.
__device__ __forceinline__ void bottleneck_k64(
    float2 &acc, const u32x8 &x, const u32x8 &w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  float z = 0.f, t = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; i += 2) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%5}, {%7,%8}, {%0,%1,%2,%3};"
        : "+f"(acc.x), "+f"(acc.y), "+f"(z), "+f"(t)
        : "r"(x.v[i]), "r"(0u), "r"(x.v[i + 1]), "r"(w.v[i]), "r"(w.v[i + 1]));
  }
#endif
}

// One CTA per 64 output columns. All CTAs participate in both grid
// barriers, including the ones with no down projection or no RMS row.
constexpr int kBottleneckTiles = kD / 64;
__global__ __launch_bounds__(kBlock, 3) void verify_ctrl_bottleneck_kernel(Bottleneck a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  auto grid = cooperative_groups::this_grid();
  const int tile = blockIdx.x, s = blockIdx.y, B = a.tokens;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const int row = s * B + g;
  constexpr int K = 2 * kD;
  constexpr int ranks = 4;
  __shared__ float2 partial[kWarps - 1][32];
  if (tile < kRank / ranks) {
    const int col = tile * ranks;
    float2 dot{};
    #pragma unroll 3
    for (int k = warp * 64 + q * 16; k < K; k += kWarps * 64) {
      const auto w = g < ranks ? ld_w_v8(a.down + ((s * kRank + col + g) * K + k)) : u32x8{};
      const auto x = g < B ? ld_w_v8(a.cat + row * K + k) : u32x8{};
      bottleneck_k64(dot, x, w);
    }
    if (warp) partial[warp - 1][lane] = dot;
    __syncthreads();
    if (!warp && g < B && q < ranks / 2) {
      #pragma unroll
      for (int i = 0; i < kWarps - 1; ++i) {
        dot.x = __fadd_rn(dot.x, partial[i][lane].x);
        dot.y = __fadd_rn(dot.y, partial[i][lane].y);
      }
      *reinterpret_cast<uint32_t *>(a.h + row * kRank + col + 2 * q) = pack_bf16x2_f32(dot.x, dot.y);
    }
  }

  // Start the two weight reads while the other CTAs finish down. h,
  // unlike those weights, is produced in this grid: never read it via LDG.nc.
  const int base = tile * 64 + warp * 8;
  const int wo = (s * kD + base + g) * kRank + q * 16;
  const auto wf = ld_w_v8(a.forget + wo);
  const auto wg = ld_w_v8(a.gain + wo);
  grid.sync();
  const auto h = g < B ? *reinterpret_cast<const u32x8 *>(a.h + row * kRank + q * 16) : u32x8{};
  float2 f{}, gain{};
  bottleneck_k64(f, h, wf);
  bottleneck_k64(gain, h, wg);
  if (g < B) {
    float *dst = a.fg + row * K + base + q * 2;
    *reinterpret_cast<float2 *>(dst) = f;
    *reinterpret_cast<float2 *>(dst + kD) = gain;
  }
  grid.sync();
  if (tile >= B) return;

  // Recover the original 256-thread RMS reduction tree. Materializing
  // fg keeps its input layout and the caller-visible scratch identical.
  const int r = s * B + tile;
  const int mix = a.mix_streams == 1 ? tile : r;
  const int norm = a.norm_streams == 1 ? 0 : s * kD;
  float v[kElems], sq = 0.f;
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    const float f0 = tanhf(a.fg[r * K + d]);
    const float g0 = tanhf(a.fg[r * K + kD + d]);
    v[i] = __fadd_rn(__fmul_rn(__fsub_rn(1.f, f0), a.mix[mix * kD + d]),
                     __fmul_rn(g0, a.msg[r * kD + d]));
    sq = __fadd_rn(sq, __fmul_rn(v[i], v[i]));
  }
  __shared__ float sums[kWarps];
  sq = warp_sum32(sq);
  if (!lane) sums[warp] = sq;
  __syncthreads();
  if (!warp) {
    const float sum = warp_sum32(lane < kWarps ? sums[lane] : 0.f);
    if (!lane) {
      float inv;
      asm("rsqrt.approx.f32 %0, %1;" : "=f"(inv) : "f"(__fadd_rn(__fdiv_rn(sum, float(kD)), a.eps)));
      sums[0] = inv;
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    const float y = __fmul_rn(__fmul_rn(v[i], sums[0]), bf16_to_f32(a.norm[norm + d]));
    a.out[r * kD + d] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
  }
#endif
}

// The JIT owns fg as temporary [S,B,2D] FP32 storage. In the PDL path
// the first B*D floats per stream hold merged rows, never raw forget/gain.
// Initialize the counter in the other half on every replay, even the first.
__device__ __forceinline__ uint32_t *ctrl_arrivals(Bottleneck a, int s) {
  return reinterpret_cast<uint32_t *>(a.fg + (2 * s + 1) * a.tokens * kD);
}

template <int RANKS>
__global__ __launch_bounds__(kBlock, 3) void verify_ctrl_down_pdl_kernel(Bottleneck a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(RANKS == 4 || RANKS == 2);
  constexpr int K = 2 * kD, step = kWarps * 64;
  const int s = blockIdx.y, col = blockIdx.x * RANKS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, q = lane & 3, row = s * a.tokens + g;
  const int k0 = warp * 64 + q * 16;
  const int w0 = (s * kRank + col + g) * K + k0;
  // No cat or scratch access until the prep kernel finishes. Unroll the
  // fixed nine k-slices so ptxas can overlap independent vector loads.
  const auto first = g < RANKS ? ld_w_v8(a.down + w0) : u32x8{};
  pdl_wait();
  pdl_launch_dependents();
  if (!col && !threadIdx.x) st_global_cg_u32(ctrl_arrivals(a, s), 0);
  float2 dot{};
  #pragma unroll
  for (int k = 0; k < K; k += step) {
    const auto w = k == 0 ? first : (g < RANKS ? ld_w_v8(a.down + w0 + k) : u32x8{});
    const auto x = g < a.tokens ? *reinterpret_cast<const u32x8 *>(a.cat + row * K + k0 + k) : u32x8{};
    bottleneck_k64(dot, x, w);
  }
  __shared__ float2 partial[kWarps - 1][32];
  if (warp) partial[warp - 1][lane] = dot;
  __syncthreads();
  if (!warp && g < a.tokens && q < RANKS / 2) {
    #pragma unroll
    for (int i = 0; i < kWarps - 1; ++i) {
      dot.x = __fadd_rn(dot.x, partial[i][lane].x);
      dot.y = __fadd_rn(dot.y, partial[i][lane].y);
    }
    *reinterpret_cast<uint32_t *>(a.h + row * kRank + col + 2 * q) = pack_bf16x2_f32(dot.x, dot.y);
  }
#endif
}

// One warp replays the JIT's 256-thread RMS tree. Lane l owns old tids
// 8*l..8*l+7. Keep the nine terms in order, then do XOR 16,8 across
// lanes, 4,2,1 in registers, and finally XOR 4,2,1 across the eight sums.
__device__ __forceinline__ void ctrl_finish_row(
    const float *merged, const uint16_t *norm, uint16_t *out, float eps, int lane) {
  float4 v[kElems][2];
  float sq[8]{};
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      float4 x = ld_global_cg_f32x4(merged + i * kBlock + lane * 8 + j * 4);
      v[i][j] = x;
      const float z[] = {x.x, x.y, x.z, x.w};
      #pragma unroll
      for (int k = 0; k < 4; ++k)
        sq[4*j+k] = __fadd_rn(sq[4*j+k], __fmul_rn(z[k], z[k]));
    }
  }
  #pragma unroll
  for (int mask = 2; mask; mask >>= 1) {
    #pragma unroll
    for (int k = 0; k < 8; ++k)
      sq[k] = __fadd_rn(sq[k], __shfl_xor_sync(0xffffffffu, sq[k], mask));
  }
  #pragma unroll
  for (int mask = 4; mask; mask >>= 1) {
    #pragma unroll
    for (int k = 0; k < mask; ++k) sq[k] = __fadd_rn(sq[k], sq[k + mask]);
  }
  float sum = sq[0];
  #pragma unroll
  for (int mask = 16; mask >= 4; mask >>= 1)
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, mask));
  float inv;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(inv) : "f"(__fadd_rn(__fdiv_rn(sum, float(kD)), eps)));
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = i * kBlock + lane * 8;
    const uint4 n = *reinterpret_cast<const uint4 *>(norm + d);
    const uint32_t w[] = {n.x, n.y, n.z, n.w};
    const float4 u = v[i][0], t = v[i][1];
    const float x[] = {u.x, u.y, u.z, u.w, t.x, t.y, t.z, t.w};
    uint32_t y[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[j] = pack_bf16x2_f32(
          __fmul_rn(__fmul_rn(x[2*j], inv), bf16_to_f32(uint16_t(w[j]))),
          __fmul_rn(__fmul_rn(x[2*j+1], inv), bf16_to_f32(uint16_t(w[j] >> 16))));
    }
    *reinterpret_cast<uint4 *>(out + d) = make_uint4(y[0], y[1], y[2], y[3]);
  }
}

__global__ __launch_bounds__(kBlock, 2) void verify_ctrl_up_merge_rmsnorm_pdl_kernel(Bottleneck a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int s = blockIdx.y, B = a.tokens;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, q = lane & 3, row = s * B + g;
  const int base = blockIdx.x * 64 + warp * 8;
  const int wo = (s * kD + base + g) * kRank + q * 16;
  // With ld.global.nc, ptxas 13.2 moved ACQBULK ahead of both loads.
  // Coherent vectors keep both weight requests ahead of the PDL wait.
  const auto wf = *reinterpret_cast<const u32x8 *>(a.forget + wo);
  const auto wg = *reinterpret_cast<const u32x8 *>(a.gain + wo);
  pdl_wait();
  pdl_launch_dependents();
  const auto h = g < B ? *reinterpret_cast<const u32x8 *>(a.h + row * kRank + q * 16) : u32x8{};
  float2 f{}, gain{};
  bottleneck_k64(f, h, wf);
  bottleneck_k64(gain, h, wg);
  float *merged = a.fg + s * B * 2 * kD;
  if (g < B) {
    const int d = base + q * 2;
    const int mix = a.mix_streams == 1 ? g : row;
    const auto x = *reinterpret_cast<const float2 *>(a.mix + mix * kD + d);
    const auto m = *reinterpret_cast<const float2 *>(a.msg + row * kD + d);
    float2 v;
    v.x = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(f.x)), x.x), __fmul_rn(tanhf(gain.x), m.x));
    v.y = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(f.y)), x.y), __fmul_rn(tanhf(gain.y), m.y));
    asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};"
                 :: "l"(merged + g * kD + d), "f"(v.x), "f"(v.y) : "memory");
  }
  // Publish every warp's stores before lane zero joins the device-scope
  // release sequence. The vote broadcasts its acquire to the winning CTA.
  // No polling, no floating point atomics, no dependency on CTA order.
  __syncthreads();
  bool last = !threadIdx.x && atom_acq_rel_add_u32(ctrl_arrivals(a, s), 1) == kBottleneckTiles - 1;
  if (!__syncthreads_or(last) || warp >= B) return;
  const auto *norm = a.norm + (a.norm_streams == 1 ? 0 : s * kD);
  ctrl_finish_row(merged + warp * kD, norm, a.out + (s * B + warp) * kD, a.eps, lane);
#endif
}

using trellis::TrellisDedupPlan;
using trellis::TrellisExpertMeta;

struct StackPtr4 {
  const uint16_t *p0, *p1, *p2, *p3;
  __device__ __forceinline__ const uint16_t *get(int n) const {
    return (n == 0) ? p0 : ((n == 1) ? p1 : ((n == 2) ? p2 : p3));
  }
};

struct Mix {
  StackPtr4 stack;
  const uint16_t *partial, *addend; // [B,D]; boundary: partial=attention, addend=null
  const float *query;               // [1 or 3,D], null at depth zero
  float eps;
};

struct Norm {
  const uint16_t *w; // [1 or 3,D]
  uint16_t *out;     // [S,B,D]
  float eps;
};

struct Capture {
  uint16_t *dst;
  size_t row_stride;
};

struct Cross {
  const uint16_t *prev0, *prev1;
  const float *query; // [4,D]
  float *mlp_msg;     // [B,D]
  Capture aux;
};

struct Controller {
  const uint16_t *down, *forget, *gain; // [S,64,4608], [S,D,64], [S,D,64]
};

// Fits comfortably inside the 1 MiB preallocated `ctrl_workspace` (~895 KiB total).
struct alignas(32) CtrlScratch {
  float mix[3 * kMaxB * kD];             // 221,184 B
  float msg[3 * kMaxB * kD];             // 221,184 B
  uint16_t cat[3 * kMaxB * 2 * kD];      // 221,184 B
  float merged[3 * kMaxB * kD];          // 221,184 B
  uint16_t h[3 * kMaxB * kRank];         //   3,072 B
  float sq_part[3 * kUpTiles * kMaxB];   //   6,912 B
};
static_assert(sizeof(CtrlScratch) <= 1024 * 1024, "CtrlScratch must fit inside 1 MiB");

struct Gate {
  const uint16_t *w; // [128,D]
  const float *bias; // nullable [128]
  float scale;
  float *logits;     // [B,128]
  int32_t *ids;      // [B,8]
  float *weights;    // [B,8]
  const TrellisExpertMeta *gu, *dn;
  TrellisDedupPlan *plan;
};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

__device__ __forceinline__ float rsqrt_approx(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float inv_rms(float sq, float eps) {
  return rsqrt_approx(__fadd_rn(__fmul_rn(sq, kInvD), eps));
}

struct Reduction {
  float sq[5][8], dp[5][8], weight[6], rstd;
};

template <int S>
__device__ __forceinline__ void mix_weights(Reduction &r, float eps) {
  const int tid = threadIdx.x, src = tid >> 3, lane = tid & 7;
  __syncthreads();
  // Keep full warps convergent across __shfl_xor_sync(0xFFFFFFFFu) (S <= 5 -> at most 2 warps).
  constexpr int kActiveThreads = ((S + 3) >> 2) * 32;
  if (tid < kActiveThreads) {
    const bool ok = (src < S);
    float x = ok ? r.sq[src][lane] : 0.f;
    float y = ok ? r.dp[src][lane] : 0.f;
    #pragma unroll
    for (int i = 4; i; i >>= 1) {
      x = __fadd_rn(x, __shfl_xor_sync(0xFFFFFFFFu, x, i));
      y = __fadd_rn(y, __shfl_xor_sync(0xFFFFFFFFu, y, i));
    }
    if (ok && !lane) {
      float inv = rsqrt_approx(__fadd_rn(__fmul_rn(x, kInvD), eps));
      r.sq[src][0] = inv;
      r.dp[src][0] = y * inv;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float mx = r.dp[0][0], sum = 0.f;
    #pragma unroll
    for (int n = 1; n < S; ++n) mx = fmaxf(mx, r.dp[n][0]);
    #pragma unroll
    for (int n = 0; n < S; ++n) {
      float ex = expf(r.dp[n][0] - mx);
      sum += ex;
      r.weight[n] = ex * r.sq[n][0];
    }
    r.weight[S] = 1.f / sum;
  }
  __syncthreads();
}

template <bool ADD>
__device__ __forceinline__ float partial_at(const Mix &in, int off) {
  float x = bf16_to_f32(__ldg(in.partial + off));
  if constexpr (ADD) x = __fadd_rn(x, bf16_to_f32(__ldg(in.addend + off)));
  return x;
}

template <int N, bool ADD>
__device__ __forceinline__ float source_at(Mix in, int n, int off) {
  if constexpr (N > 0) if (n == 0) return bf16_to_f32(__ldg(in.stack.p0 + off));
  if constexpr (N > 1) if (n == 1) return bf16_to_f32(__ldg(in.stack.p1 + off));
  if constexpr (N > 2) if (n == 2) return bf16_to_f32(__ldg(in.stack.p2 + off));
  if constexpr (N > 3) if (n == 3) return bf16_to_f32(__ldg(in.stack.p3 + off));
  return partial_at<ADD>(in, off);
}

template <bool ADD, int N>
__device__ __forceinline__ void mix_row(Mix in, int b, Reduction &r, float (&out)[kElems]) {
  static_assert(0 <= N && N <= 4);
  const int tid = threadIdx.x, warp = tid >> 5;
  const int base = b * kD + tid;
  if constexpr (N > 0) {
    float sq[N + 1] = {}, dot[N + 1] = {};
    #pragma unroll 1
    for (int i = 0; i < kElems; ++i) {
      const int off = base + i * kBlock;
      const float q = __ldg(in.query + tid + i * kBlock);
      #pragma unroll
      for (int n = 0; n <= N; ++n) {
        const float v = source_at<N, ADD>(in, n, off);
        sq[n] = __fmaf_rn(v, v, sq[n]);
        dot[n] = __fmaf_rn(q, v, dot[n]);
      }
    }
    #pragma unroll
    for (int n = 0; n <= N; ++n) {
      const float x = warp_sum32(sq[n]), y = warp_sum32(dot[n]);
      if (!(tid & 31)) { r.sq[n][warp] = x; r.dp[n][warp] = y; }
    }
    mix_weights<N + 1>(r, in.eps);
  }
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int off = base + i * kBlock;
    float x = partial_at<ADD>(in, off);
    if constexpr (N > 0) {
      float sum = 0.f;
      #pragma unroll
      for (int n = 0; n < N; ++n)
        sum = __fmaf_rn(r.weight[n], source_at<N, ADD>(in, n, off), sum);
      x = __fmaf_rn(r.weight[N], x, sum) * r.weight[N + 1];
    }
    out[i] = x;
  }
}

template <bool NO_FMA>
__device__ __forceinline__ float row_rstd(const float (&x)[kElems], float eps, Reduction &r) {
  const int tid = threadIdx.x;
  float sq = 0.f;
  #pragma unroll
  for (int i = 0; i < kElems; ++i)
    sq = NO_FMA ? __fadd_rn(sq, __fmul_rn(x[i], x[i])) : __fmaf_rn(x[i], x[i], sq);
  sq = warp_sum32(sq);
  if (!(tid & 31)) r.sq[0][tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    const float sum = warp_sum32(tid < kWarps ? r.sq[0][tid] : 0.f);
    if (!tid) r.rstd = inv_rms(sum, eps);
  }
  __syncthreads();
  return r.rstd;
}

__device__ __forceinline__ void capture_aux(Capture aux, const uint16_t *partial, int b) {
  if (aux.dst && blockIdx.y == 0) {
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const int d = threadIdx.x + i * kBlock;
      aux.dst[size_t(b) * aux.row_stride + d] = __ldg(partial + size_t(b) * kD + d);
    }
  }
}

__device__ __forceinline__ int bucket_start(unsigned counts, int bucket) {
  const unsigned low = (bucket == 4) ? counts : (counts & ((1u << (8 * bucket)) - 1u));
  return int((low * 0x01010101u) >> 24);
}

__device__ __forceinline__ void build_bitgrouped_quad_plan_cta(
    const int32_t *s_ids, const TrellisExpertMeta *gu_metas,
    const TrellisExpertMeta *dn_metas, TrellisDedupPlan *plan, int B) {
  __shared__ unsigned slots[2][kExperts], totals[2][4];
  __shared__ int gu_base[kExperts];
  const int tid = threadIdx.x, side = tid >> 7, e = tid & 127;
  const int warp = e >> 5, lane = tid & 31;
  const bool dn = (gu_metas != nullptr) && (dn_metas != nullptr);
  slots[side][e] = 0;
  __syncthreads();
  if (tid < B * kTopK) atomicOr(&slots[tid >> 5][s_ids[tid]], 1u << lane);
  __syncthreads();
  unsigned lo = slots[0][e], hi = slots[1][e];
  int n = __popc(lo) + __popc(hi);
  const int nq = (n + 3) >> 2;
  const auto *meta = side ? (dn ? dn_metas : nullptr) : gu_metas;
  const int raw_bi = (nq && meta) ? (meta[e].bits - 2) : 0;
  const int bi = raw_bi < 0 ? 0 : (raw_bi > 3 ? 3 : raw_bi);
  unsigned v = unsigned(nq) << (bi * 8);
  #pragma unroll
  for (int i = 1; i < 32; i <<= 1) {
    const unsigned u = __shfl_up_sync(0xFFFFFFFFu, v, i);
    if (lane >= i) v += u;
  }
  if (lane == 31) totals[side][warp] = v;
  __syncthreads();
  unsigned all = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned t = totals[side][i];
    if (i < warp) v += t;
    all += t;
  }
  const int cnt = int((all * 0x01010101u) >> 24);
  const int base = bucket_start(all, bi) + int((v >> (8 * bi)) & 255u) - nq;
  if (!side) gu_base[e] = base;
  if (e <= 4 && (!side || dn)) {
    (side ? plan->count : plan->offset)[e] = bucket_start(all, e);
  }
  if (!tid) {
    plan->quad_cnt = cnt;
    plan->pair_cnt = dn ? cnt : 0;
    plan->_qpad[0] = gu_metas ? kQuadBitGroupedMagic : 0;
    plan->_qpad[1] = B;
  }
  __syncthreads();
  for (int i = 0; i < nq; ++i) {
    const int q = base + i;
    if (side) {
      if (dn) plan->pair_s0[q] = gu_base[e] + i;
    } else {
      plan->quad_exp[q] = e;
      plan->quad_n[q] = min(n, 4);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int slot = lo ? (__ffs(lo) - 1) : (31 + __ffs(hi));
        plan->quad_s[q][j] = (j < n) ? slot : -1;
        if (lo) lo &= lo - 1; else hi &= hi - 1;
      }
      n -= 4;
    }
  }
}

#endif // __CUDA_ARCH__ >= 750

// ---------------------------------------------------------------------------
// 1. Non-loop Pre-Attn & Pre-MLP AttnRes + RMSNorm (grid = (B, S), 0 dyn SMEM)
// ---------------------------------------------------------------------------
template <int N_STACK>
__global__ __launch_bounds__(kBlock, 4) void verify_pre_attn_norm_b8_kernel(
    Mix in, Norm norm, Capture aux, int B) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ Reduction r;
  const int b = int(blockIdx.x);
  const int s = int(blockIdx.y);
  const int tid = threadIdx.x;
  if constexpr (N_STACK > 0) in.query += size_t(s) * kD;
  const uint16_t *nw = norm.w + size_t(s) * kD;
  uint16_t *dst = norm.out + size_t(s * B + b) * kD;

  pdl_wait();
  pdl_launch_dependents();
  capture_aux(aux, in.partial, b);

  float x[kElems];
  mix_row<false, N_STACK>(in, b, r, x);
  const float rs = row_rstd<false>(x, norm.eps, r);
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    dst[d] = f32_to_bf16(__fmul_rn(__fmul_rn(x[i], rs), bf16_to_f32(__ldg(nw + d))));
  }
#endif
}

template <bool ADD, int N_STACK>
__global__ __launch_bounds__(kBlock, 4) void verify_pre_mlp_norm_b8_kernel(
    Mix in, Norm norm, uint16_t *x_f16_dst, int B) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ Reduction r;
  const int b = int(blockIdx.x);
  const int tid = threadIdx.x;
  uint16_t *dst = norm.out + size_t(b) * kD;
  uint16_t *f16 = x_f16_dst + size_t(b) * kD;

  pdl_wait();
  pdl_launch_dependents();

  float x[kElems];
  mix_row<ADD, N_STACK>(in, b, r, x);
  const float rs = row_rstd<false>(x, norm.eps, r);
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    const float v = __fmul_rn(__fmul_rn(x[i], rs), bf16_to_f32(__ldg(norm.w + d)));
    dst[d] = f32_to_bf16(v);
    f16[d] = __half_as_ushort(__float2half_rn(fmaxf(-65504.f, fminf(65504.f, v))));
  }
#endif
}

// ---------------------------------------------------------------------------
// 2. Loop Pre-Attn & Pre-MLP Prep Cat (grid = (B, 4) or (B, 1), 0 dyn SMEM)
// ---------------------------------------------------------------------------
template <int N_STACK>
__global__ __launch_bounds__(kBlock, 4) void verify_loop_prep_attn_cat_b8_kernel(
    Mix in, Cross cross, CtrlScratch *sc, int is_local, int B) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ Reduction r;
  const int b = int(blockIdx.x);
  const int s = int(blockIdx.y); // 0=Q, 1=K, 2=V, 3=mlp_msg
  const int tid = threadIdx.x;

  pdl_wait();
  pdl_launch_dependents();

  if (s == 0) capture_aux(cross.aux, in.partial, b);

  if (s == 3) {
    const float *q_ptr = cross.query + 3 * kD;
    float sq0 = 0.f, sq1 = 0.f, dp0 = 0.f, dp1 = 0.f;
    const int base = b * kD + tid;
    #pragma unroll 1
    for (int i = 0; i < kElems; ++i) {
      const int off = base + i * kBlock;
      const float q = __ldg(q_ptr + tid + i * kBlock);
      const float v0 = bf16_to_f32(__ldg(cross.prev0 + off));
      const float v1 = bf16_to_f32(__ldg(cross.prev1 + off));
      sq0 = __fmaf_rn(v0, v0, sq0); dp0 = __fmaf_rn(q, v0, dp0);
      sq1 = __fmaf_rn(v1, v1, sq1); dp1 = __fmaf_rn(q, v1, dp1);
    }
    const int warp = tid >> 5;
    const float x0 = warp_sum32(sq0), y0 = warp_sum32(dp0);
    const float x1 = warp_sum32(sq1), y1 = warp_sum32(dp1);
    if (!(tid & 31)) { r.sq[0][warp] = x0; r.dp[0][warp] = y0; r.sq[1][warp] = x1; r.dp[1][warp] = y1; }
    mix_weights<2>(r, in.eps);
    float *dst = cross.mlp_msg + size_t(b) * kD;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const int off = base + i * kBlock;
      const float v0 = bf16_to_f32(__ldg(cross.prev0 + off));
      const float v1 = bf16_to_f32(__ldg(cross.prev1 + off));
      dst[tid + i * kBlock] = __fmaf_rn(r.weight[1], v1, __fmul_rn(r.weight[0], v0)) * r.weight[2];
    }
    return;
  }

  if constexpr (N_STACK > 0) in.query += size_t(is_local ? 0 : s) * kD;
  float x[kElems];
  mix_row<false, N_STACK>(in, b, r, x);
  float *mix_dst = sc->mix + size_t(s * B + b) * kD;
  uint16_t *cat_lo = sc->cat + size_t(s * B + b) * (2 * kD);
  const float rs_m = row_rstd<true>(x, in.eps, r);
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    mix_dst[d] = x[i];
    cat_lo[d] = f32_to_bf16(__fmul_rn(x[i], rs_m));
  }
  __syncthreads();

  {
    const float *q_ptr = cross.query + size_t(s) * kD;
    float sq0 = 0.f, sq1 = 0.f, dp0 = 0.f, dp1 = 0.f;
    const int base = b * kD + tid;
    #pragma unroll 1
    for (int i = 0; i < kElems; ++i) {
      const int off = base + i * kBlock;
      const float q = __ldg(q_ptr + tid + i * kBlock);
      const float v0 = bf16_to_f32(__ldg(cross.prev0 + off));
      const float v1 = bf16_to_f32(__ldg(cross.prev1 + off));
      sq0 = __fmaf_rn(v0, v0, sq0); dp0 = __fmaf_rn(q, v0, dp0);
      sq1 = __fmaf_rn(v1, v1, sq1); dp1 = __fmaf_rn(q, v1, dp1);
    }
    const int warp = tid >> 5;
    const float x0 = warp_sum32(sq0), y0 = warp_sum32(dp0);
    const float x1 = warp_sum32(sq1), y1 = warp_sum32(dp1);
    if (!(tid & 31)) { r.sq[0][warp] = x0; r.dp[0][warp] = y0; r.sq[1][warp] = x1; r.dp[1][warp] = y1; }
    mix_weights<2>(r, in.eps);
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const int off = base + i * kBlock;
      const float v0 = bf16_to_f32(__ldg(cross.prev0 + off));
      const float v1 = bf16_to_f32(__ldg(cross.prev1 + off));
      x[i] = __fmaf_rn(r.weight[1], v1, __fmul_rn(r.weight[0], v0)) * r.weight[2];
    }
  }
  float *msg_dst = sc->msg + size_t(s * B + b) * kD;
  uint16_t *cat_hi = cat_lo + kD;
  const float rs_g = row_rstd<true>(x, in.eps, r);
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    msg_dst[d] = x[i];
    cat_hi[d] = f32_to_bf16(__fmul_rn(x[i], rs_g));
  }
#endif
}

template <bool ADD, int N_STACK>
__global__ __launch_bounds__(kBlock, 4) void verify_loop_prep_mlp_cat_b8_kernel(
    Mix in, const float *__restrict__ mlp_msg, CtrlScratch *sc, int B) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ Reduction r;
  const int b = int(blockIdx.x);
  const int tid = threadIdx.x;

  pdl_wait();
  pdl_launch_dependents();

  float mix_v[kElems];
  mix_row<ADD, N_STACK>(in, b, r, mix_v);
  float *mix_dst = sc->mix + size_t(b) * kD;
  uint16_t *cat_lo = sc->cat + size_t(b) * (2 * kD);
  const float rs_m = row_rstd<true>(mix_v, in.eps, r);
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    mix_dst[d] = mix_v[i];
    cat_lo[d] = f32_to_bf16(__fmul_rn(mix_v[i], rs_m));
  }
  __syncthreads();

  const float *msg_src = mlp_msg + size_t(b) * kD;
  float msg_v[kElems];
  #pragma unroll
  for (int i = 0; i < kElems; ++i) msg_v[i] = __ldg(msg_src + tid + i * kBlock);
  uint16_t *cat_hi = cat_lo + kD;
  const float rs_g = row_rstd<true>(msg_v, in.eps, r);
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    cat_hi[d] = f32_to_bf16(__fmul_rn(msg_v[i], rs_g));
  }
#endif
}

// ---------------------------------------------------------------------------
// 3. Full-GPU 192-CTA Ctrl Down (`grid = (64, S)`, `block = 256`, 0 dyn SMEM)
//    Reads `w_down[s, r, :]` ONCE across all B <= 8 L2-hot tokens!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kBlock, 4) void verify_ctrl_down_b8_kernel(
    const uint16_t *__restrict__ w_down, // [S, 64, 4608] BF16
    CtrlScratch *sc,
    int B) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ float s_w[kMaxB][kWarps];
  const int r_idx = int(blockIdx.x);
  const int s = int(blockIdx.y);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr int kVec8 = (2 * kD) / 8; // 576 uint4s
  const uint4 *w4 = reinterpret_cast<const uint4 *>(w_down + size_t(s * kRank + r_idx) * (2 * kD));
  const uint4 *cat_base = reinterpret_cast<const uint4 *>(sc->cat + size_t(s * B) * (2 * kD));

  // Preload first weight vector before pdl_wait().
  uint4 w0 = (tid < kVec8) ? __ldg(w4 + tid) : make_uint4(0u, 0u, 0u, 0u);
  pdl_wait();
  pdl_launch_dependents();

  float acc[kMaxB] = {};
  #pragma unroll 1
  for (int vi = tid; vi < kVec8; vi += kBlock) {
    const uint4 wv = (vi == tid) ? w0 : __ldg(w4 + vi);
    const float2 wt0 = bf16x2_to_f32x2(wv.x);
    const float2 wt1 = bf16x2_to_f32x2(wv.y);
    const float2 wt2 = bf16x2_to_f32x2(wv.z);
    const float2 wt3 = bf16x2_to_f32x2(wv.w);
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
      if (b < B) {
        const uint4 xv = __ldg(cat_base + size_t(b) * kVec8 + vi);
        const float2 x0 = bf16x2_to_f32x2(xv.x);
        const float2 x1 = bf16x2_to_f32x2(xv.y);
        const float2 x2 = bf16x2_to_f32x2(xv.z);
        const float2 x3 = bf16x2_to_f32x2(xv.w);
        acc[b] = fmaf(x0.x, wt0.x, fmaf(x0.y, wt0.y, acc[b]));
        acc[b] = fmaf(x1.x, wt1.x, fmaf(x1.y, wt1.y, acc[b]));
        acc[b] = fmaf(x2.x, wt2.x, fmaf(x2.y, wt2.y, acc[b]));
        acc[b] = fmaf(x3.x, wt3.x, fmaf(x3.y, wt3.y, acc[b]));
      }
    }
  }
  #pragma unroll
  for (int b = 0; b < kMaxB; ++b) {
    if (b < B) {
      const float ws = warp_sum32(acc[b]);
      if (!lane) s_w[b][warp] = ws;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < kMaxB && lane < B) {
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) tot = __fadd_rn(tot, s_w[lane][w]);
    sc->h[size_t(s * B + lane) * kRank + r_idx] = f32_to_bf16(tot);
  }
#endif
}

// ---------------------------------------------------------------------------
// 4. Full-GPU 216-CTA Ctrl Up + Merge (`grid = (72, S)`, `block = 256`, 0 dyn SMEM)
//    32 output dims/CTA (8 warps x 4 dims/warp); reads w_forget/w_gain ONCE across all B tokens!
// ---------------------------------------------------------------------------
template <bool MLP>
__global__ __launch_bounds__(kBlock, 6) void verify_ctrl_up_merge_b8_kernel(
    const uint16_t *__restrict__ w_forget, // [S, 2304, 64] BF16
    const uint16_t *__restrict__ w_gain,   // [S, 2304, 64] BF16
    const float *__restrict__ mlp_msg,     // [B, 2304] FP32 (when MLP=true)
    CtrlScratch *sc,
    int B) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ uint32_t s_h[kMaxB][32]; // 1,024 B (64 BF16 = 32 uint32 per token)
  __shared__ float s_sq[kMaxB][kWarps]; // 256 B
  const int tile = int(blockIdx.x); // 0..71
  const int s = int(blockIdx.y);    // 0..2 (attn) or 0 (mlp)
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int col0 = tile * kUpColsPerCta + warp * 4;
  const uint32_t *wf32 = reinterpret_cast<const uint32_t *>(w_forget + size_t(s * kD + col0) * kRank);
  const uint32_t *wg32 = reinterpret_cast<const uint32_t *>(w_gain + size_t(s * kD + col0) * kRank);

  // Preload col 0 weights before pdl_wait().
  const uint32_t wf0 = __ldg(wf32 + lane);
  const uint32_t wg0 = __ldg(wg32 + lane);
  pdl_wait();
  pdl_launch_dependents();

  if (warp < B) {
    const uint32_t *h_src = reinterpret_cast<const uint32_t *>(sc->h + size_t(s * B + warp) * kRank);
    s_h[warp][lane] = __ldg(h_src + lane);
  }
  __syncthreads();

  const float *mix_base = sc->mix + size_t(s * B) * kD;
  const float *msg_base = MLP ? mlp_msg : (sc->msg + size_t(s * B) * kD);
  float *merged_base = sc->merged + size_t(s * B) * kD;

  float sq_w[kMaxB] = {};
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int col = col0 + c;
    const float2 wf = bf16x2_to_f32x2((c == 0) ? wf0 : __ldg(wf32 + size_t(c) * 32 + lane));
    const float2 wg = bf16x2_to_f32x2((c == 0) ? wg0 : __ldg(wg32 + size_t(c) * 32 + lane));
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
      if (b < B) {
        const float2 hv = bf16x2_to_f32x2(s_h[b][lane]);
        const float fv = warp_sum32(fmaf(wf.x, hv.x, wf.y * hv.y));
        const float gv = warp_sum32(fmaf(wg.x, hv.x, wg.y * hv.y));
        if (!lane) {
          const float u = mix_base[size_t(b) * kD + col];
          const float v = msg_base[size_t(b) * kD + col];
          const float y = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(fv)), u), __fmul_rn(tanhf(gv), v));
          merged_base[size_t(b) * kD + col] = y;
          sq_w[b] = __fmaf_rn(y, y, sq_w[b]);
        }
      }
    }
  }
  if (!lane) {
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) s_sq[b][warp] = sq_w[b];
  }
  __syncthreads();
  if (warp == 0 && lane < kMaxB && lane < B) {
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) tot = __fadd_rn(tot, s_sq[lane][w]);
    sc->sq_part[(size_t(s) * kUpTiles + tile) * B + lane] = tot;
  }
#endif
}

// ---------------------------------------------------------------------------
// 5. Fast L2-Cached Merged RMSNorm (`grid = (B, S)`, `block = 256`, 0 dyn SMEM)
// ---------------------------------------------------------------------------
template <bool WRITE_F16>
__global__ __launch_bounds__(kBlock, 4) void verify_rmsnorm_merged_b8_kernel(
    const CtrlScratch *__restrict__ sc,
    Norm norm,
    uint16_t *__restrict__ x_f16_dst, // non-null when WRITE_F16=true
    int is_local,
    int B) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ float s_rs;
  const int b = int(blockIdx.x);
  const int s = int(blockIdx.y);
  const int tid = threadIdx.x;
  const int lane = tid & 31;

  pdl_wait();
  pdl_launch_dependents();

  if (tid < 32) {
    const float *sp = sc->sq_part + size_t(s) * kUpTiles * B + b;
    float acc = 0.f;
    for (int t = lane; t < kUpTiles; t += 32) acc = __fadd_rn(acc, sp[t * B]);
    acc = warp_sum32(acc);
    if (!lane) s_rs = inv_rms(acc, norm.eps);
  }
  __syncthreads();

  const float rs = s_rs;
  const float *src = sc->merged + size_t(s * B + b) * kD;
  const uint16_t *nw = norm.w + size_t(is_local ? 0 : s) * kD;
  uint16_t *dst = norm.out + size_t(s * B + b) * kD;
  uint16_t *f16 = WRITE_F16 ? (x_f16_dst + size_t(b) * kD) : nullptr;
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    const float y = __fmul_rn(__fmul_rn(src[d], rs), bf16_to_f32(__ldg(nw + d)));
    dst[d] = f32_to_bf16(y);
    if constexpr (WRITE_F16) {
      f16[d] = __half_as_ushort(__float2half_rn(fmaxf(-65504.f, fminf(65504.f, y))));
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 6. Full-GPU 128-CTA Exact FP32 Router (`grid = 128`, `block = 256`, 0 dyn SMEM)
//    + 1-CTA Top-8 Selection & BGQ2 Plan Builder (`grid = 1`, `block = 256`)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kBlock, 4) void verify_gate_128cta_b8_kernel(
    const uint16_t *__restrict__ x_bf16, // [B, 2304] BF16
    const uint16_t *__restrict__ gate_w, // [128, 2304] BF16
    float *__restrict__ gate_logits,     // [B, 128] FP32
    int B) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ float s_w[kMaxB][kWarps];
  const int e = int(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr int kVec8 = kD / 8; // 288 uint4s
  const uint4 *w4 = reinterpret_cast<const uint4 *>(gate_w + size_t(e) * kD);
  const uint4 *x4 = reinterpret_cast<const uint4 *>(x_bf16);

  // Preload weights BEFORE pdl_wait().
  const uint4 w0 = __ldg(w4 + tid);
  const uint4 w1 = (tid + kBlock < kVec8) ? __ldg(w4 + tid + kBlock) : make_uint4(0u, 0u, 0u, 0u);
  pdl_wait();
  pdl_launch_dependents();

  float acc[kMaxB] = {};
  auto accum_vec = [&](int vi, const uint4 &wv) {
    const float2 wt0 = bf16x2_to_f32x2(wv.x);
    const float2 wt1 = bf16x2_to_f32x2(wv.y);
    const float2 wt2 = bf16x2_to_f32x2(wv.z);
    const float2 wt3 = bf16x2_to_f32x2(wv.w);
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
      if (b < B) {
        const uint4 xv = __ldg(x4 + size_t(b) * kVec8 + vi);
        const float2 x0 = bf16x2_to_f32x2(xv.x);
        const float2 x1 = bf16x2_to_f32x2(xv.y);
        const float2 x2 = bf16x2_to_f32x2(xv.z);
        const float2 x3 = bf16x2_to_f32x2(xv.w);
        acc[b] = fmaf(x0.x, wt0.x, fmaf(x0.y, wt0.y, acc[b]));
        acc[b] = fmaf(x1.x, wt1.x, fmaf(x1.y, wt1.y, acc[b]));
        acc[b] = fmaf(x2.x, wt2.x, fmaf(x2.y, wt2.y, acc[b]));
        acc[b] = fmaf(x3.x, wt3.x, fmaf(x3.y, wt3.y, acc[b]));
      }
    }
  };
  accum_vec(tid, w0);
  if (tid + kBlock < kVec8) accum_vec(tid + kBlock, w1);

  #pragma unroll
  for (int b = 0; b < kMaxB; ++b) {
    if (b < B) {
      const float ws = warp_sum32(acc[b]);
      if (!lane) s_w[b][warp] = ws;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < kMaxB && lane < B) {
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) tot = __fadd_rn(tot, s_w[lane][w]);
    gate_logits[lane * kExperts + e] = tot;
  }
#endif
}

__global__ __launch_bounds__(kBlock, 4) void verify_topk_plan_1cta_b8_kernel(
    Gate gate, int B, bool oct) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ int32_t ids[kMaxB * kTopK];
  const int b = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  pdl_wait();
  pdl_launch_dependents();

  if (b < B) {
    const float *row = gate.logits + b * kExperts;
    float scores[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = lane + 32 * j;
      float s = 1.0f / (1.0f + expf(-row[e]));
      if (gate.bias) s += __ldg(gate.bias + e);
      scores[j] = s;
    }
    int id = 0;
    #pragma unroll 1
    for (int k = 0; k < kTopK; ++k) {
      float v = scores[0];
      int e = lane;
      #pragma unroll
      for (int j = 1; j < 4; ++j) {
        if (scores[j] > v) { v = scores[j]; e = lane + 32 * j; }
      }
      #pragma unroll
      for (int m = 16; m; m >>= 1) {
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, v, m);
        const int pe = __shfl_xor_sync(0xFFFFFFFFu, e, m);
        if (pv > v || (pv == v && pe < e)) { v = pv; e = pe; }
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) if (e == lane + 32 * j) scores[j] = -INFINITY;
      if (lane == k) id = e;
    }
    if (lane < kTopK) {
      const float l = row[id];
      const float lp = fminf(l, 0.f) - log1pf(expf(-fabsf(l)));
      float mx = lp;
      #pragma unroll
      for (int m = 4; m; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFu, mx, m));
      float tot = expf(lp - mx);
      tot += __shfl_xor_sync(0xFFu, tot, 2);
      tot += __shfl_xor_sync(0xFFu, tot, 1);
      tot += __shfl_xor_sync(0xFFu, tot, 4);
      const int slot = b * kTopK + lane;
      ids[slot] = id;
      gate.ids[slot] = id;
      gate.weights[slot] = expf(lp - (mx + logf(tot))) * gate.scale;
    }
  }
#if __CUDA_ARCH__ >= 800
  if (oct) return trellis::build_sp72_oct_cta(ids, gate.plan, B);
#endif
  build_bitgrouped_quad_plan_cta(ids, gate.gu, gate.dn, gate.plan, B);
#endif
}

// ---------------------------------------------------------------------------
// 7. Host Dispatchers & VerifyB8PluginOps Adapters (0 B dyn SMEM!)
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)

inline cudaError_t configure_verify_nc_b8() {
  return cudaSuccess; // All kernels use 0 B dynamic SMEM!
}

inline StackPtr4 make_stack_ptr4(const uint16_t *h_slots, const uint8_t idx[4], int n, size_t slot_stride) {
  StackPtr4 sp{nullptr, nullptr, nullptr, nullptr};
  if (n > 0) sp.p0 = h_slots + size_t(idx[0]) * slot_stride;
  if (n > 1) sp.p1 = h_slots + size_t(idx[1]) * slot_stride;
  if (n > 2) sp.p2 = h_slots + size_t(idx[2]) * slot_stride;
  if (n > 3) sp.p3 = h_slots + size_t(idx[3]) * slot_stride;
  return sp;
}

template <bool /*TILED_RMS*/ = true, typename Model, typename Visit, typename Args>
inline cudaError_t pre_attn_norm_ctrl_b8(
    const Model &model, const Visit &v, const Args &a,
    uint16_t *aux, size_t stride, bool pdl, cudaStream_t stream) {
  const int B = a.V;
  const int n = v.attn_n_stack;
  if (n < 0 || n > 4 || B < 1 || B > kMaxB) return cudaErrorInvalidValue;
  const size_t slot_stride = size_t(B) * kD;
  Mix in{
      make_stack_ptr4(a.h_slots, v.attn_blk_idx, n, slot_stride),
      a.h_slots + size_t(v.attn_partial_idx) * slot_stride,
      nullptr, v.attn_q, model.attn_res_eps};
  Norm norm{v.attn_norm_w, a.x_qkv, v.attn_norm_eps};
  Capture cap{aux, stride};

  if (!v.has_msg) {
    const dim3 grid(B, v.is_local ? 1 : 3);
    switch (n) {
      case 0: return launch_kernel_pdl(verify_pre_attn_norm_b8_kernel<0>, grid, dim3(kBlock), 0, stream, pdl, in, norm, cap, B);
      case 1: return launch_kernel_pdl(verify_pre_attn_norm_b8_kernel<1>, grid, dim3(kBlock), 0, stream, pdl, in, norm, cap, B);
      case 2: return launch_kernel_pdl(verify_pre_attn_norm_b8_kernel<2>, grid, dim3(kBlock), 0, stream, pdl, in, norm, cap, B);
      case 3: return launch_kernel_pdl(verify_pre_attn_norm_b8_kernel<3>, grid, dim3(kBlock), 0, stream, pdl, in, norm, cap, B);
      default: return launch_kernel_pdl(verify_pre_attn_norm_b8_kernel<4>, grid, dim3(kBlock), 0, stream, pdl, in, norm, cap, B);
    }
  }

  auto *sc = static_cast<CtrlScratch *>(a.ctrl_workspace);
  if (!sc || !v.ctrl_down || !v.ctrl_gain || !v.ctrl_forget || !a.mlp_msg_f32)
    return cudaErrorInvalidValue;
  Cross cross{
      a.h_slots + size_t(v.msg_prev_idx[0]) * slot_stride,
      a.h_slots + size_t(v.msg_prev_idx[1]) * slot_stride,
      v.cross_q, a.mlp_msg_f32, cap};

  cudaError_t err;
  const dim3 prep_grid(B, 4);
  switch (n) {
    case 0: err = launch_kernel_pdl(verify_loop_prep_attn_cat_b8_kernel<0>, prep_grid, dim3(kBlock), 0, stream, pdl, in, cross, sc, int(v.is_local), B); break;
    case 1: err = launch_kernel_pdl(verify_loop_prep_attn_cat_b8_kernel<1>, prep_grid, dim3(kBlock), 0, stream, pdl, in, cross, sc, int(v.is_local), B); break;
    case 2: err = launch_kernel_pdl(verify_loop_prep_attn_cat_b8_kernel<2>, prep_grid, dim3(kBlock), 0, stream, pdl, in, cross, sc, int(v.is_local), B); break;
    case 3: err = launch_kernel_pdl(verify_loop_prep_attn_cat_b8_kernel<3>, prep_grid, dim3(kBlock), 0, stream, pdl, in, cross, sc, int(v.is_local), B); break;
    default: err = launch_kernel_pdl(verify_loop_prep_attn_cat_b8_kernel<4>, prep_grid, dim3(kBlock), 0, stream, pdl, in, cross, sc, int(v.is_local), B); break;
  }
  if (err != cudaSuccess) return err;
  err = launch_kernel_pdl(verify_ctrl_down_b8_kernel, dim3(kRank, 3), dim3(kBlock), 0, stream, pdl, v.ctrl_down, sc, B);
  if (err != cudaSuccess) return err;
  err = launch_kernel_pdl(verify_ctrl_up_merge_b8_kernel<false>, dim3(kUpTiles, 3), dim3(kBlock), 0, stream, pdl, v.ctrl_forget, v.ctrl_gain, static_cast<const float *>(nullptr), sc, B);
  if (err != cudaSuccess) return err;
  return launch_kernel_pdl(verify_rmsnorm_merged_b8_kernel<false>, dim3(B, 3), dim3(kBlock), 0, stream, pdl, sc, norm, static_cast<uint16_t *>(nullptr), int(v.is_local), B);
}

template <bool /*REFERENCE_DOT*/ = true, bool /*TILED_RMS*/ = true, typename Model, typename Visit, typename Args>
inline cudaError_t pre_mlp_gate_plan_b8(
    const Model &model, const Visit &v, const Args &a,
    bool pdl, cudaStream_t stream, bool oct = false) {
  const int B = a.V;
  const int n = v.mlp_n_stack;
  if (n < 0 || n > 4 || B < 1 || B > kMaxB || !a.gate_logits || !a.dedup_plan)
    return cudaErrorInvalidValue;
  const size_t slot_stride = size_t(B) * kD;
  Mix in{
      make_stack_ptr4(a.h_slots, v.mlp_blk_idx, n, slot_stride),
      v.mlp_is_boundary ? a.attention : (a.h_slots + size_t(v.attn_partial_idx) * slot_stride),
      v.mlp_is_boundary ? nullptr : a.attention,
      v.mlp_q, model.attn_res_eps};
  Norm norm{v.mlp_norm_w, a.mlp_in, v.mlp_norm_eps};
  Gate gate{v.gate_w, v.gate_bias, v.route_scale, a.gate_logits, a.topk_ids, a.topk_weights,
            v.gu_metas, v.dn_metas, a.dedup_plan};

  cudaError_t err;
  if (!v.has_msg) {
    auto run_norm = [&](auto add_c) -> cudaError_t {
      constexpr bool ADD = decltype(add_c)::value;
      switch (n) {
        case 0: return launch_kernel_pdl(verify_pre_mlp_norm_b8_kernel<ADD, 0>, dim3(B), dim3(kBlock), 0, stream, pdl, in, norm, a.dedup_plan->x_f16, B);
        case 1: return launch_kernel_pdl(verify_pre_mlp_norm_b8_kernel<ADD, 1>, dim3(B), dim3(kBlock), 0, stream, pdl, in, norm, a.dedup_plan->x_f16, B);
        case 2: return launch_kernel_pdl(verify_pre_mlp_norm_b8_kernel<ADD, 2>, dim3(B), dim3(kBlock), 0, stream, pdl, in, norm, a.dedup_plan->x_f16, B);
        case 3: return launch_kernel_pdl(verify_pre_mlp_norm_b8_kernel<ADD, 3>, dim3(B), dim3(kBlock), 0, stream, pdl, in, norm, a.dedup_plan->x_f16, B);
        default: return launch_kernel_pdl(verify_pre_mlp_norm_b8_kernel<ADD, 4>, dim3(B), dim3(kBlock), 0, stream, pdl, in, norm, a.dedup_plan->x_f16, B);
      }
    };
    err = v.mlp_is_boundary ? run_norm(std::false_type{}) : run_norm(std::true_type{});
    if (err != cudaSuccess) return err;
  } else {
    auto *sc = static_cast<CtrlScratch *>(a.ctrl_workspace);
    if (!sc || !v.ctrl_down || !v.ctrl_gain || !v.ctrl_forget || !a.mlp_msg_f32)
      return cudaErrorInvalidValue;
    auto run_prep = [&](auto add_c) -> cudaError_t {
      constexpr bool ADD = decltype(add_c)::value;
      switch (n) {
        case 0: return launch_kernel_pdl(verify_loop_prep_mlp_cat_b8_kernel<ADD, 0>, dim3(B), dim3(kBlock), 0, stream, pdl, in, a.mlp_msg_f32, sc, B);
        case 1: return launch_kernel_pdl(verify_loop_prep_mlp_cat_b8_kernel<ADD, 1>, dim3(B), dim3(kBlock), 0, stream, pdl, in, a.mlp_msg_f32, sc, B);
        case 2: return launch_kernel_pdl(verify_loop_prep_mlp_cat_b8_kernel<ADD, 2>, dim3(B), dim3(kBlock), 0, stream, pdl, in, a.mlp_msg_f32, sc, B);
        case 3: return launch_kernel_pdl(verify_loop_prep_mlp_cat_b8_kernel<ADD, 3>, dim3(B), dim3(kBlock), 0, stream, pdl, in, a.mlp_msg_f32, sc, B);
        default: return launch_kernel_pdl(verify_loop_prep_mlp_cat_b8_kernel<ADD, 4>, dim3(B), dim3(kBlock), 0, stream, pdl, in, a.mlp_msg_f32, sc, B);
      }
    };
    err = v.mlp_is_boundary ? run_prep(std::false_type{}) : run_prep(std::true_type{});
    if (err != cudaSuccess) return err;
    const uint16_t *mlp_down = v.ctrl_down + size_t(3) * kRank * (2 * kD);
    const uint16_t *mlp_forget = v.ctrl_forget + size_t(3) * kD * kRank;
    const uint16_t *mlp_gain = v.ctrl_gain + size_t(3) * kD * kRank;
    err = launch_kernel_pdl(verify_ctrl_down_b8_kernel, dim3(kRank, 1), dim3(kBlock), 0, stream, pdl, mlp_down, sc, B);
    if (err != cudaSuccess) return err;
    err = launch_kernel_pdl(verify_ctrl_up_merge_b8_kernel<true>, dim3(kUpTiles, 1), dim3(kBlock), 0, stream, pdl, mlp_forget, mlp_gain, a.mlp_msg_f32, sc, B);
    if (err != cudaSuccess) return err;
    err = launch_kernel_pdl(verify_rmsnorm_merged_b8_kernel<true>, dim3(B, 1), dim3(kBlock), 0, stream, pdl, sc, norm, a.dedup_plan->x_f16, 0, B);
    if (err != cudaSuccess) return err;
  }

  err = launch_kernel_pdl(verify_gate_128cta_b8_kernel, dim3(kExperts), dim3(kBlock), 0, stream, pdl, a.mlp_in, v.gate_w, a.gate_logits, B);
  if (err != cudaSuccess) return err;
  return launch_kernel_pdl(verify_topk_plan_1cta_b8_kernel, dim3(1), dim3(kBlock), 0, stream, pdl, gate, B, oct);
}

#endif // __CUDACC__

} // namespace verify_nc
} // namespace sglang_trellis
