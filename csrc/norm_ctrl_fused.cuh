// SPDX-License-Identifier: FSL-1.1-ALv2
// Copyright 2026 Synoros
//
// 1-Launch Fused SM120 Norm/Controller + Router/Top-8 Kernels for Inkling-2 (B=1 decode).
// Replaces SGLang's 4-launch `norm_ctrl_sm120` (240 launches/tok with underfilled 5-48 CTA grids)
// and separate 48-launch `gate_topk` (288 launches total) with 96 full-GPU launches (-192 launches!):
//   1. `attn_res_norm_gate_topk_b1_kernel`: 128 CTAs, 0 grid sync -> fuses `attn_res_norm_bf16` +
//      `inkling2_fused_gate_topk` for the 24 non-loop Pre-MLP visits (2 -> 1 launch).
//   2. `loop_pre_attn_fused_b1_kernel`: 192 co-resident CTAs (3 streams x 64 rank) -> fuses
//      `pre_attn_mix_cross_s1 + ctrl_down + ctrl_up + ctrl_merge_rmsnorm` for the 24 loop-core
//      Pre-Attn visits (4 -> 1 launch, 192 CTAs instead of 5/48/216/3).
//   3. `loop_pre_mlp_gate_topk_fused_b1_kernel`: 128 co-resident CTAs -> fuses
//      `pre_mlp_mix_s1 + ctrl_down + ctrl_up + ctrl_merge_rmsnorm + router + top-8` for the 24
//      loop-core Pre-MLP visits (5 -> 1 launch, 128 CTAs instead of 2/16/72/1/128).
//
// All math matches SGLang `norm_ctrl_sm120.cuh` and `_logsigmoid_renorm8` bit-for-bit, uses
// L1-bypassing `.cg` + acquire/release two-phase self-resetting barriers (100% CUDA-Graph safe,
// zero per-visit `torch.empty` allocations).

#pragma once

#include "trellis_common.cuh"

namespace sglang_trellis {
namespace norm_ctrl {

constexpr int kD = 2304;
constexpr float kInvD = 1.0f / float(kD);
constexpr int kRank = 64;
constexpr int kBlock = 256;
constexpr int kWarps = 8;
constexpr int kElems = 9; // 256 * 9 = 2304 exact
constexpr int kExperts = 128;
constexpr int kTopK = 8;

struct StackPtr4 {
  const uint16_t *p[4];
};

__device__ __forceinline__ float nc_rsqrt_approx(float x) {
#if defined(__CUDA_ARCH__)
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return 1.0f / sqrtf(x);
#endif
}

__device__ __forceinline__ float nc_warp_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  return __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
}

__device__ __forceinline__ float nc_block_sum(float v, float s_w[kWarps], int warp, int lane) {
  v = nc_warp_sum(v);
  if (lane == 0) s_w[warp] = v;
  __syncthreads();
  if (warp == 0) {
    const float tot = nc_warp_sum((lane < kWarps) ? s_w[lane] : 0.0f);
    if (lane == 0) s_w[0] = tot;
  }
  __syncthreads();
  const float res = s_w[0];
  __syncthreads();
  return res;
}

// Compute `attn_res` weighted mix across N_STACK blocks + (partial + optional addend) -> mix[9] (FP32).
// Matches `norm_ctrl_sm120.cuh:129-278` exact!
template <bool HAS_ADDEND, int N_STACK>
__device__ __forceinline__ void nc_compute_attn_res_mix(
    StackPtr4 stack_ptrs,
    const uint16_t *__restrict__ partial,
    const uint16_t *__restrict__ addend,
    const float *__restrict__ query,
    float eps,
    float (&mix)[kElems],
    float s_red[kWarps][10],
    float s_weights[6],
    int tid, int warp, int lane)
{
  constexpr int N_SRC = N_STACK + 1;

  float qv[kElems];
  #pragma unroll
  for (int i = 0; i < kElems; ++i) qv[i] = __ldg(query + tid + i * kBlock);

  if constexpr (N_STACK > 0) {
    #pragma unroll
    for (int n = 0; n < N_STACK; ++n) {
      const uint16_t *src = stack_ptrs.p[n];
      float sq = 0.0f, dp = 0.0f;
      #pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const float x = bf16_to_f32(__ldg(src + tid + i * kBlock));
        sq += x * x;
        dp += qv[i] * x;
      }
      const float vs = nc_warp_sum(sq);
      const float vd = nc_warp_sum(dp);
      if (lane == 0) {
        s_red[warp][n] = vs;
        s_red[warp][N_SRC + n] = vd;
      }
    }
  }
  {
    float sq = 0.0f, dp = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const int d = tid + i * kBlock;
      float x = bf16_to_f32(__ldg(partial + d));
      if constexpr (HAS_ADDEND) x = __fadd_rn(x, bf16_to_f32(__ldg(addend + d)));
      sq += x * x;
      dp += qv[i] * x;
    }
    const float vs = nc_warp_sum(sq);
    const float vd = nc_warp_sum(dp);
    if (lane == 0) {
      s_red[warp][N_STACK] = vs;
      s_red[warp][N_SRC + N_STACK] = vd;
    }
  }
  __syncthreads();

  if (warp == 0) {
    float max_l = -INFINITY;
    #pragma unroll 1
    for (int n = 0; n < N_SRC; ++n) {
      const float vs = nc_warp_sum((lane < kWarps) ? s_red[lane][n] : 0.0f);
      const float ir = nc_rsqrt_approx(__fadd_rn(__fmul_rn(vs, kInvD), eps));
      const float vd = nc_warp_sum((lane < kWarps) ? s_red[lane][N_SRC + n] : 0.0f);
      const float lg = vd * ir;
      if (lane == 0) {
        s_weights[n] = ir;
        s_red[0][n] = lg;
        max_l = fmaxf(max_l, lg);
      }
    }
    if (lane == 0) {
      float sum_e = 0.0f;
      #pragma unroll 1
      for (int n = 0; n < N_SRC; ++n) {
        const float ex = expf(s_red[0][n] - max_l);
        s_weights[n] = ex * s_weights[n];
        sum_e += ex;
      }
      s_weights[N_SRC] = 1.0f / sum_e;
    }
  }
  __syncthreads();

  const float wl = s_weights[N_STACK];
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    float x = bf16_to_f32(__ldg(partial + d));
    if constexpr (HAS_ADDEND) x = __fadd_rn(x, bf16_to_f32(__ldg(addend + d)));
    mix[i] = wl * x;
  }
  if constexpr (N_STACK > 0) {
    #pragma unroll
    for (int n = 0; n < N_STACK; ++n) {
      const uint16_t *src = stack_ptrs.p[n];
      const float wn = s_weights[n];
      #pragma unroll
      for (int i = 0; i < kElems; ++i) mix[i] += wn * bf16_to_f32(__ldg(src + tid + i * kBlock));
    }
  }
  const float inv_sum = s_weights[N_SRC];
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    mix[i] = mix[i] * inv_sum;
  }
}

// Compute 2-block cross-pass message mix (`prev0`, `prev1`, `cross_q`) -> msg[9] (FP32).
// Matches `norm_ctrl_sm120.cuh:563-623` exact!
__device__ __forceinline__ void nc_compute_cross_msg(
    const uint16_t *__restrict__ prev0,
    const uint16_t *__restrict__ prev1,
    const float *__restrict__ cross_q,
    float eps,
    float (&msg)[kElems],
    float s_red[kWarps][10],
    float s_w[6],
    int tid, int warp, int lane)
{
  float s0[kElems], s1[kElems];
  float sq0 = 0.0f, sq1 = 0.0f, a = 0.0f, b = 0.0f;
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    const float qv = __ldg(cross_q + d);
    s0[i] = bf16_to_f32(__ldg(prev0 + d));
    s1[i] = bf16_to_f32(__ldg(prev1 + d));
    sq0 += s0[i] * s0[i];
    sq1 += s1[i] * s1[i];
    a += qv * s0[i];
    b += qv * s1[i];
  }
  sq0 = nc_warp_sum(sq0);
  sq1 = nc_warp_sum(sq1);
  a = nc_warp_sum(a);
  b = nc_warp_sum(b);
  if (lane == 0) {
    s_red[warp][0] = sq0; s_red[warp][1] = sq1;
    s_red[warp][2] = a;   s_red[warp][3] = b;
  }
  __syncthreads();
  if (warp == 0) {
    const float v0 = nc_warp_sum((lane < kWarps) ? s_red[lane][0] : 0.0f);
    const float v1 = nc_warp_sum((lane < kWarps) ? s_red[lane][1] : 0.0f);
    const float inv0 = nc_rsqrt_approx(__fadd_rn(__fmul_rn(v0, kInvD), eps));
    const float inv1 = nc_rsqrt_approx(__fadd_rn(__fmul_rn(v1, kInvD), eps));
    const float l0 = nc_warp_sum((lane < kWarps) ? s_red[lane][2] : 0.0f) * inv0;
    const float l1 = nc_warp_sum((lane < kWarps) ? s_red[lane][3] : 0.0f) * inv1;
    if (lane == 0) {
      const float ml = fmaxf(l0, l1);
      const float e0 = expf(l0 - ml);
      const float e1 = expf(l1 - ml);
      s_w[0] = e0 * inv0;
      s_w[1] = e1 * inv1;
      s_w[2] = 1.0f / (e0 + e1);
    }
  }
  __syncthreads();
  const float w0 = s_w[0], w1 = s_w[1], inv_s = s_w[2];
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    msg[i] = (w0 * s0[i] + w1 * s1[i]) * inv_s;
  }
}

// Dot 2,304 BF16 in SMEM `s_x[2304]` with 1 row of global BF16 `w_row[2304]` via coalesced LDG.128.
__device__ __forceinline__ float nc_dot_2304_smem_gmem(
    const uint16_t *__restrict__ s_x,
    const uint16_t *__restrict__ w_row,
    float s_w[kWarps],
    int tid, int warp, int lane)
{
  // 2304 BF16 = 288 uint4 (16B) vectors across 256 threads.
  const uint4 *x4 = reinterpret_cast<const uint4 *>(s_x);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(w_row);
  float acc = 0.0f;
  auto acc_v4 = [&](uint4 xv, uint4 wv) {
    const float2 x0 = bf16x2_to_f32x2(xv.x), wt0 = bf16x2_to_f32x2(wv.x);
    const float2 x1 = bf16x2_to_f32x2(xv.y), wt1 = bf16x2_to_f32x2(wv.y);
    const float2 x2 = bf16x2_to_f32x2(xv.z), wt2 = bf16x2_to_f32x2(wv.z);
    const float2 x3 = bf16x2_to_f32x2(xv.w), wt3 = bf16x2_to_f32x2(wv.w);
    acc = fmaf(x0.x, wt0.x, fmaf(x0.y, wt0.y, acc));
    acc = fmaf(x1.x, wt1.x, fmaf(x1.y, wt1.y, acc));
    acc = fmaf(x2.x, wt2.x, fmaf(x2.y, wt2.y, acc));
    acc = fmaf(x3.x, wt3.x, fmaf(x3.y, wt3.y, acc));
  };
  acc_v4(x4[tid], ld_w_v4<false>(reinterpret_cast<const uint32_t *>(w4 + tid)));
  if (tid < 32) {
    const int idx = 256 + tid;
    acc_v4(x4[idx], ld_w_v4<false>(reinterpret_cast<const uint32_t *>(w4 + idx)));
  }
  return nc_block_sum(acc, s_w, warp, lane);
}

// Dot 4,608 BF16 in SMEM `s_cat[4608]` with 1 row of global BF16 `w_row[4608]` via coalesced LDG.128.
__device__ __forceinline__ float nc_dot_4608_smem_gmem(
    const uint16_t *__restrict__ s_cat,
    const uint16_t *__restrict__ w_row,
    float s_w[kWarps],
    int tid, int warp, int lane)
{
  // 4608 BF16 = 576 uint4 (16B) vectors across 256 threads (2 full passes + 64 tail).
  const uint4 *x4 = reinterpret_cast<const uint4 *>(s_cat);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(w_row);
  float acc = 0.0f;
  auto acc_v4 = [&](uint4 xv, uint4 wv) {
    const float2 x0 = bf16x2_to_f32x2(xv.x), wt0 = bf16x2_to_f32x2(wv.x);
    const float2 x1 = bf16x2_to_f32x2(xv.y), wt1 = bf16x2_to_f32x2(wv.y);
    const float2 x2 = bf16x2_to_f32x2(xv.z), wt2 = bf16x2_to_f32x2(wv.z);
    const float2 x3 = bf16x2_to_f32x2(xv.w), wt3 = bf16x2_to_f32x2(wv.w);
    acc = fmaf(x0.x, wt0.x, fmaf(x0.y, wt0.y, acc));
    acc = fmaf(x1.x, wt1.x, fmaf(x1.y, wt1.y, acc));
    acc = fmaf(x2.x, wt2.x, fmaf(x2.y, wt2.y, acc));
    acc = fmaf(x3.x, wt3.x, fmaf(x3.y, wt3.y, acc));
  };
  acc_v4(x4[tid], ld_w_v4<false>(reinterpret_cast<const uint32_t *>(w4 + tid)));
  acc_v4(x4[tid + 256], ld_w_v4<false>(reinterpret_cast<const uint32_t *>(w4 + tid + 256)));
  if (tid < 64) {
    const int idx = 512 + tid;
    acc_v4(x4[idx], ld_w_v4<false>(reinterpret_cast<const uint32_t *>(w4 + idx)));
  }
  return nc_block_sum(acc, s_w, warp, lane);
}

// Exact Inkling-2 `_logsigmoid_renorm8` top-8 selection on 128 coherent logits (runs in warp 0).
__device__ __forceinline__ void nc_finish_topk8_warp0(
    const float *__restrict__ gate_logits,
    const float *__restrict__ gate_bias,
    float route_scale,
    float *__restrict__ out_weights,
    int32_t *__restrict__ out_ids,
    int lane)
{
  // Each of 32 lanes owns 4 experts: lane, lane+32, lane+64, lane+96.
  float raw[4], scr[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = lane + j * 32;
    const float l = ld_global_cg_f32(gate_logits + e);
    const float sig = 1.0f / (1.0f + expf(-l));
    raw[j] = sig;
    scr[j] = (gate_bias != nullptr) ? (sig + __ldg(gate_bias + e)) : sig;
  }

  float sel_w[kTopK];
  int32_t sel_e[kTopK];
  float w_sum = 0.0f;

  #pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float my_s = -INFINITY;
    float my_r = 0.0f;
    int my_e = 128;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = lane + j * 32;
      if (scr[j] > my_s || (scr[j] == my_s && e < my_e)) {
        my_s = scr[j]; my_r = raw[j]; my_e = e;
      }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      const float os = __shfl_xor_sync(0xFFFFFFFFu, my_s, off);
      const float oraw = __shfl_xor_sync(0xFFFFFFFFu, my_r, off);
      const int oe = __shfl_xor_sync(0xFFFFFFFFu, my_e, off);
      if (os > my_s || (os == my_s && oe < my_e)) {
        my_s = os; my_r = oraw; my_e = oe;
      }
    }
    sel_w[k] = my_r;
    sel_e[k] = my_e;
    w_sum += my_r;
    // Mask out winning expert so it is not picked again.
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lane + j * 32 == my_e) scr[j] = -INFINITY;
    }
  }

  if (lane == 0) {
    const float inv_s = (w_sum > 0.0f) ? (route_scale / w_sum) : 0.0f;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      out_weights[k] = sel_w[k] * inv_s;
      out_ids[k] = sel_e[k];
    }
  }
}

// ---------------------------------------------------------------------------
// 1. Non-Loop Pre-MLP AttnRes+RMSNorm + Router + Top-8 (128 CTAs, 0 grid sync, 2 -> 1 launch!)
// ---------------------------------------------------------------------------
template <bool HAS_ADDEND, int N_STACK>
__global__ __launch_bounds__(kBlock, 4) void attn_res_norm_gate_topk_b1_kernel(
    StackPtr4 stack_ptrs,
    const uint16_t *__restrict__ partial,
    const uint16_t *__restrict__ addend,
    const float *__restrict__ mlp_q,
    const uint16_t *__restrict__ norm_w,
    const uint16_t *__restrict__ gate_w,      // [128, 2304] BF16
    const float *__restrict__ gate_bias,      // [128] FP32 or nullptr
    float eps,
    float norm_eps,
    float route_scale,
    uint16_t *__restrict__ out_mlp_input,     // [1, 2304] BF16
    float *__restrict__ gate_logits_scratch,  // [128] FP32
    uint32_t *__restrict__ gate_cnt,          // [1] uint32 (zeroed, self-resetting)
    float *__restrict__ out_topk_weights,     // [8] FP32
    int32_t *__restrict__ out_topk_ids)       // [8] int32
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(16) uint16_t s_x[kD];    // 4,608 B
  __shared__ float s_red[kWarps][10];         //   320 B
  __shared__ float s_weights[6];              //    24 B
  __shared__ float s_w8[kWarps];              //    32 B
  __shared__ uint32_t s_is_last;

  const int e = int(blockIdx.x); // 0..127
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();

  float mix[kElems];
  nc_compute_attn_res_mix<HAS_ADDEND, N_STACK>(
      stack_ptrs, partial, addend, mlp_q, eps, mix, s_red, s_weights, tid, warp, lane);

  float sq = 0.0f;
  #pragma unroll
  for (int i = 0; i < kElems; ++i) sq += mix[i] * mix[i];
  const float sum_sq = nc_block_sum(sq, s_w8, warp, lane);
  const float rstd = nc_rsqrt_approx(__fadd_rn(__fmul_rn(sum_sq, kInvD), norm_eps));

  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    const uint16_t y = f32_to_bf16(mix[i] * rstd * bf16_to_f32(__ldg(norm_w + d)));
    s_x[d] = y;
    if (e == 0) out_mlp_input[d] = y;
  }
  __syncthreads();
  pdl_launch_dependents();

  const float logit = nc_dot_2304_smem_gmem(s_x, gate_w + size_t(e) * kD, s_w8, tid, warp, lane);
  if (tid == 0) {
    st_global_cg_f32(gate_logits_scratch + e, logit);
    fence_acq_rel_gpu();
    const uint32_t prev = atom_acq_rel_add_u32(gate_cnt, 1u);
    if (prev == uint32_t(kExperts - 1)) {
      st_global_rel_u32(gate_cnt, 0u);
      s_is_last = 1u;
    } else {
      s_is_last = 0u;
    }
  }
  __syncthreads();
  if (!s_is_last) return;
  fence_acq_rel_gpu();
  if (warp == 0) {
    nc_finish_topk8_warp0(gate_logits_scratch, gate_bias, route_scale, out_topk_weights, out_topk_ids, lane);
  }
#endif
}

// ---------------------------------------------------------------------------
// 2. Loop-Core Pre-Attn 1-Launch Fused Controller (192 co-resident CTAs = 3 x 64, 4 -> 1 launch!)
// ---------------------------------------------------------------------------
template <int N_STACK>
__global__ __launch_bounds__(kBlock, 4) void loop_pre_attn_fused_b1_kernel(
    StackPtr4 stack_ptrs,
    const uint16_t *__restrict__ partial,
    const float *__restrict__ attn_q,       // [1 or 3, 2304] FP32
    const uint16_t *__restrict__ prev0,     // [1, 2304] BF16
    const uint16_t *__restrict__ prev1,     // [1, 2304] BF16
    const float *__restrict__ cross_q,      // [4, 2304] FP32
    const uint16_t *__restrict__ W_down,    // [3, 64, 4608] BF16
    const uint16_t *__restrict__ W_gain,    // [3, 2304, 64] BF16
    const uint16_t *__restrict__ W_forget,  // [3, 2304, 64] BF16
    const uint16_t *__restrict__ norm_w,    // [1 or 3, 2304] BF16
    int is_local,
    float eps,
    float norm_eps,
    // Preallocated scratch buffers (zero torch.empty per visit!):
    float *__restrict__ ctrl_mix_f32,       // [3, 2304] FP32
    float *__restrict__ ctrl_msg_f32,       // [4, 2304] FP32 (slot 3 = mlp_msg!)
    uint16_t *__restrict__ ctrl_h_bf16,     // [3, 64] BF16
    float *__restrict__ ctrl_merged_f32,    // [3, 2304] FP32
    float *__restrict__ ctrl_sq_part,       // [3, 64] FP32
    uint32_t *__restrict__ ctrl_bar,        // [6] uint32: [0..2]=down, [3..5]=up (zeroed, self-reset)
    uint16_t *__restrict__ out_bf16)        // [3, 2304] BF16 (q, k, v)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(16) uint16_t s_cat[2 * kD]; // 9,216 B
  __shared__ float s_h[kRank];                   //   256 B
  __shared__ float s_red[kWarps][10];            //   320 B
  __shared__ float s_w[6];                       //    24 B
  __shared__ float s_w8[kWarps];                 //    32 B
  __shared__ uint32_t s_is_last;

  const int bid = int(blockIdx.x); // 0..191
  const int s = bid >> 6;          // 0..2 (stream)
  const int r = bid & 63;          // 0..63 (rank / col-tile)
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();

  // Phase 1: Compute stream s's AttnRes mix + cross-pass msg locally in SMEM (0 barrier before down!).
  const int q_idx = is_local ? 0 : s;
  float mix_v[kElems];
  nc_compute_attn_res_mix<false, N_STACK>(
      stack_ptrs, partial, nullptr, attn_q + size_t(q_idx) * kD, eps,
      mix_v, s_red, s_w, tid, warp, lane);
  {
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) sq = __fadd_rn(sq, __fmul_rn(mix_v[i], mix_v[i]));
    const float tot = nc_block_sum(sq, s_w8, warp, lane);
    const float rstd = nc_rsqrt_approx(__fadd_rn(__fdiv_rn(tot, float(kD)), eps));
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const int d = tid + i * kBlock;
      s_cat[d] = f32_to_bf16(__fmul_rn(mix_v[i], rstd));
      if (r == 0) st_global_cg_f32(ctrl_mix_f32 + size_t(s) * kD + d, mix_v[i]);
    }
  }

  float msg_v[kElems];
  nc_compute_cross_msg(
      prev0, prev1, cross_q + size_t(s) * kD, eps,
      msg_v, s_red, s_w, tid, warp, lane);
  {
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) sq = __fadd_rn(sq, __fmul_rn(msg_v[i], msg_v[i]));
    const float tot = nc_block_sum(sq, s_w8, warp, lane);
    const float rstd = nc_rsqrt_approx(__fadd_rn(__fdiv_rn(tot, float(kD)), eps));
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const int d = tid + i * kBlock;
      s_cat[kD + d] = f32_to_bf16(__fmul_rn(msg_v[i], rstd));
      if (r == 0) st_global_cg_f32(ctrl_msg_f32 + size_t(s) * kD + d, msg_v[i]);
    }
  }
  // CTA (s=0, r=1) also computes cross_msg[3] (mlp_msg) for the upcoming pre-MLP controller!
  if (s == 0 && r == 1) {
    float mlp_m[kElems];
    nc_compute_cross_msg(
        prev0, prev1, cross_q + size_t(3) * kD, eps,
        mlp_m, s_red, s_w, tid, warp, lane);
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
      st_global_cg_f32(ctrl_msg_f32 + size_t(3) * kD + tid + i * kBlock, mlp_m[i]);
    }
  }
  __syncthreads();

  // Down GEMV: h[s, r] = dot(s_cat[4608], W_down[s, r, 4608]).
  const uint16_t *w_down_row = W_down + (size_t(s) * kRank + r) * (2 * kD);
  const float h_val = nc_dot_4608_smem_gmem(s_cat, w_down_row, s_w8, tid, warp, lane);
  if (tid == 0) {
    st_global_cg_u16(ctrl_h_bf16 + size_t(s) * kRank + r, f32_to_bf16(h_val));
    fence_acq_rel_gpu();
    atom_acq_rel_add_u32(ctrl_bar + s, 1u);
    while (ld_global_acq_u32(ctrl_bar + s) < uint32_t(kRank)) {}
  }
  __syncthreads();
  pdl_launch_dependents();

  // Phase 2: Per-stream Up GEMV + tanh merge + partial sum-of-squares (36 cols/CTA exact!).
  if (tid < 8) {
    const uint4 hv = ld_global_cg_v4(reinterpret_cast<const uint4 *>(ctrl_h_bf16 + size_t(s) * kRank) + tid);
    const float2 f0 = bf16x2_to_f32x2(hv.x), f1 = bf16x2_to_f32x2(hv.y);
    const float2 f2 = bf16x2_to_f32x2(hv.z), f3 = bf16x2_to_f32x2(hv.w);
    s_h[tid * 8 + 0] = f0.x; s_h[tid * 8 + 1] = f0.y;
    s_h[tid * 8 + 2] = f1.x; s_h[tid * 8 + 3] = f1.y;
    s_h[tid * 8 + 4] = f2.x; s_h[tid * 8 + 5] = f2.y;
    s_h[tid * 8 + 6] = f3.x; s_h[tid * 8 + 7] = f3.y;
  }
  __syncthreads();

  const float h0 = s_h[lane * 2 + 0];
  const float h1 = s_h[lane * 2 + 1];
  const uint32_t *wf_s = reinterpret_cast<const uint32_t *>(W_forget + size_t(s) * kD * kRank);
  const uint32_t *wg_s = reinterpret_cast<const uint32_t *>(W_gain + size_t(s) * kD * kRank);
  const int col_base = r * 36; // 64 * 36 = 2304 exact

  float sq_w = 0.0f;
  #pragma unroll 1
  for (int c = warp; c < 36; c += kWarps) {
    const int col = col_base + c;
    const float2 wf = bf16x2_to_f32x2(ld_w_u32<false>(wf_s + size_t(col) * 32 + lane));
    const float2 wg = bf16x2_to_f32x2(ld_w_u32<false>(wg_s + size_t(col) * 32 + lane));
    const float f_val = nc_warp_sum(fmaf(wf.x, h0, wf.y * h1));
    const float g_val = nc_warp_sum(fmaf(wg.x, h0, wg.y * h1));
    if (lane == 0) {
      const float in_v = ld_global_cg_f32(ctrl_mix_f32 + size_t(s) * kD + col);
      const float mg_v = ld_global_cg_f32(ctrl_msg_f32 + size_t(s) * kD + col);
      const float m_v = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(f_val)), in_v),
                                  __fmul_rn(tanhf(g_val), mg_v));
      st_global_cg_f32(ctrl_merged_f32 + size_t(s) * kD + col, m_v);
      sq_w = __fadd_rn(sq_w, __fmul_rn(m_v, m_v));
    }
  }
  if (lane == 0) s_w8[warp] = sq_w;
  __syncthreads();
  if (warp == 0) {
    const float sq_cta = nc_warp_sum((lane < kWarps) ? s_w8[lane] : 0.0f);
    if (lane == 0) {
      st_global_cg_f32(ctrl_sq_part + size_t(s) * kRank + r, sq_cta);
      fence_acq_rel_gpu();
      const uint32_t prev = atom_acq_rel_add_u32(ctrl_bar + 3 + s, 1u);
      if (prev == uint32_t(kRank - 1)) {
        // All 64 CTAs of stream s have already left ctrl_bar[s] -> race-free reset!
        st_global_rel_u32(ctrl_bar + s, 0u);
        st_global_rel_u32(ctrl_bar + 3 + s, 0u);
        s_is_last = 1u;
      } else {
        s_is_last = 0u;
      }
    }
  }
  __syncthreads();
  if (!s_is_last) return;
  fence_acq_rel_gpu();

  // Phase 3 (last CTA of stream s): RMSNorm merged -> out_bf16[s, 0..2303].
  if (warp == 0) {
    const float v = __fadd_rn(ld_global_cg_f32(ctrl_sq_part + size_t(s) * kRank + lane),
                              ld_global_cg_f32(ctrl_sq_part + size_t(s) * kRank + lane + 32));
    const float tot = nc_warp_sum(v);
    if (lane == 0) s_w8[0] = nc_rsqrt_approx(__fadd_rn(__fdiv_rn(tot, float(kD)), norm_eps));
  }
  __syncthreads();
  const float rstd = s_w8[0];
  const uint16_t *nw_s = norm_w + size_t(is_local ? 0 : s) * kD;
  uint16_t *dst_s = out_bf16 + size_t(s) * kD;
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    const float m = ld_global_cg_f32(ctrl_merged_f32 + size_t(s) * kD + d);
    dst_s[d] = f32_to_bf16(__fmul_rn(__fmul_rn(m, rstd), bf16_to_f32(__ldg(nw_s + d))));
  }
#endif
}

// ---------------------------------------------------------------------------
// 3. Loop-Core Pre-MLP + Router/Top-8 1-Launch Fused (128 co-resident CTAs, 5 -> 1 launch!)
// ---------------------------------------------------------------------------
template <bool HAS_ADDEND, int N_STACK>
__global__ __launch_bounds__(kBlock, 4) void loop_pre_mlp_gate_topk_fused_b1_kernel(
    StackPtr4 stack_ptrs,
    const uint16_t *__restrict__ partial,
    const uint16_t *__restrict__ addend,
    const float *__restrict__ mlp_q,
    const float *__restrict__ mlp_msg_f32,    // ctrl_msg_f32[3] from loop_pre_attn (coherent .cg!)
    const uint16_t *__restrict__ W_down_mlp,  // [64, 4608] BF16
    const uint16_t *__restrict__ W_gain_mlp,  // [2304, 64] BF16
    const uint16_t *__restrict__ W_forget_mlp,// [2304, 64] BF16
    const uint16_t *__restrict__ norm_w,      // [2304] BF16
    const uint16_t *__restrict__ gate_w,      // [128, 2304] BF16
    const float *__restrict__ gate_bias,      // [128] FP32 or nullptr
    float eps,
    float norm_eps,
    float route_scale,
    // Preallocated scratch (reused cleanly across visits):
    float *__restrict__ ctrl_mix_f32,         // [2304] FP32
    float *__restrict__ ctrl_merged_f32,      // [2304] FP32
    float *__restrict__ ctrl_sq_part,         // [256] FP32 ([0..127]=down parts, [128..255]=sq parts)
    uint32_t *__restrict__ mlp_bar,           // [3] uint32: [0]=down, [1]=up, [2]=gate (zeroed, self-reset)
    float *__restrict__ gate_logits_scratch,  // [128] FP32
    uint16_t *__restrict__ out_mlp_input,     // [1, 2304] BF16
    float *__restrict__ out_topk_weights,     // [8] FP32
    int32_t *__restrict__ out_topk_ids)       // [8] int32
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(16) uint16_t s_cat[2 * kD]; // 9,216 B
  __shared__ float s_h[kRank];                   //   256 B
  __shared__ float s_red[kWarps][10];            //   320 B
  __shared__ float s_w[6];                       //    24 B
  __shared__ float s_w8[kWarps];                 //    32 B
  __shared__ uint32_t s_is_last;

  const int bid = int(blockIdx.x); // 0..127
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();

  // Phase 1: Compute mix_mlp + normalized [mix_mlp, mlp_msg] in SMEM + Split-K=2 Down GEMV!
  float mix_v[kElems];
  nc_compute_attn_res_mix<HAS_ADDEND, N_STACK>(
      stack_ptrs, partial, addend, mlp_q, eps, mix_v, s_red, s_w, tid, warp, lane);
  {
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) sq = __fadd_rn(sq, __fmul_rn(mix_v[i], mix_v[i]));
    const float tot = nc_block_sum(sq, s_w8, warp, lane);
    const float rstd = nc_rsqrt_approx(__fadd_rn(__fdiv_rn(tot, float(kD)), eps));
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const int d = tid + i * kBlock;
      s_cat[d] = f32_to_bf16(__fmul_rn(mix_v[i], rstd));
      if (bid == 0) st_global_cg_f32(ctrl_mix_f32 + d, mix_v[i]);
    }
  }
  {
    float msg_v[kElems];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const float m = ld_global_cg_f32(mlp_msg_f32 + tid + i * kBlock);
      msg_v[i] = m;
      sq = __fadd_rn(sq, __fmul_rn(m, m));
    }
    const float tot = nc_block_sum(sq, s_w8, warp, lane);
    const float rstd = nc_rsqrt_approx(__fadd_rn(__fdiv_rn(tot, float(kD)), eps));
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
      s_cat[kD + tid + i * kBlock] = f32_to_bf16(__fmul_rn(msg_v[i], rstd));
    }
  }
  __syncthreads();

  // 128 CTAs = 64 rank rows x 2 halves of K=4608 (each half is 2,304 BF16 = 4.6 KB/CTA!).
  const int r_row = bid >> 1;
  const int kh = bid & 1;
  const float down_part = nc_dot_2304_smem_gmem(
      s_cat + kh * kD,
      W_down_mlp + size_t(r_row) * (2 * kD) + kh * kD,
      s_w8, tid, warp, lane);
  if (tid == 0) {
    st_global_cg_f32(ctrl_sq_part + bid, down_part);
    fence_acq_rel_gpu();
    atom_acq_rel_add_u32(mlp_bar + 0, 1u);
    while (ld_global_acq_u32(mlp_bar + 0) < uint32_t(kExperts)) {}
  }
  __syncthreads();

  // Phase 2: Reconstruct BF16-rounded h[0..63] + Up GEMV (18 cols/CTA exact!) + tanh merge + partial sq.
  if (tid < kRank) {
    const float h0 = ld_global_cg_f32(ctrl_sq_part + tid * 2 + 0);
    const float h1 = ld_global_cg_f32(ctrl_sq_part + tid * 2 + 1);
    s_h[tid] = bf16_to_f32(f32_to_bf16(__fadd_rn(h0, h1)));
  }
  __syncthreads();

  const float hv0 = s_h[lane * 2 + 0];
  const float hv1 = s_h[lane * 2 + 1];
  const uint32_t *wf_p = reinterpret_cast<const uint32_t *>(W_forget_mlp);
  const uint32_t *wg_p = reinterpret_cast<const uint32_t *>(W_gain_mlp);
  const int col_base = bid * 18; // 128 * 18 = 2304 exact

  float sq_w = 0.0f;
  #pragma unroll 1
  for (int c = warp; c < 18; c += kWarps) {
    const int col = col_base + c;
    const float2 wf = bf16x2_to_f32x2(ld_w_u32<false>(wf_p + size_t(col) * 32 + lane));
    const float2 wg = bf16x2_to_f32x2(ld_w_u32<false>(wg_p + size_t(col) * 32 + lane));
    const float f_val = nc_warp_sum(fmaf(wf.x, hv0, wf.y * hv1));
    const float g_val = nc_warp_sum(fmaf(wg.x, hv0, wg.y * hv1));
    if (lane == 0) {
      const float in_v = ld_global_cg_f32(ctrl_mix_f32 + col);
      const float mg_v = ld_global_cg_f32(mlp_msg_f32 + col);
      const float m_v = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(f_val)), in_v),
                                  __fmul_rn(tanhf(g_val), mg_v));
      st_global_cg_f32(ctrl_merged_f32 + col, m_v);
      sq_w = __fadd_rn(sq_w, __fmul_rn(m_v, m_v));
    }
  }
  if (lane == 0) s_w8[warp] = sq_w;
  __syncthreads();
  if (warp == 0) {
    const float sq_cta = nc_warp_sum((lane < kWarps) ? s_w8[lane] : 0.0f);
    if (lane == 0) {
      st_global_cg_f32(ctrl_sq_part + 128 + bid, sq_cta);
      fence_acq_rel_gpu();
      atom_acq_rel_add_u32(mlp_bar + 1, 1u);
      while (ld_global_acq_u32(mlp_bar + 1) < uint32_t(kExperts)) {}
    }
  }
  __syncthreads();
  pdl_launch_dependents();

  // Phase 3: RMSNorm into s_cat[0..2303] (CTA 0 writes out_mlp_input) + Router GEMV + Top-8!
  if (warp == 0) {
    float v = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) v = __fadd_rn(v, ld_global_cg_f32(ctrl_sq_part + 128 + lane + j * 32));
    const float tot = nc_warp_sum(v);
    if (lane == 0) s_w8[0] = nc_rsqrt_approx(__fadd_rn(__fdiv_rn(tot, float(kD)), norm_eps));
  }
  __syncthreads();
  const float rstd = s_w8[0];
  #pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int d = tid + i * kBlock;
    const float m = ld_global_cg_f32(ctrl_merged_f32 + d);
    const uint16_t y = f32_to_bf16(__fmul_rn(__fmul_rn(m, rstd), bf16_to_f32(__ldg(norm_w + d))));
    s_cat[d] = y;
    if (bid == 0) out_mlp_input[d] = y;
  }
  __syncthreads();

  const float logit = nc_dot_2304_smem_gmem(s_cat, gate_w + size_t(bid) * kD, s_w8, tid, warp, lane);
  if (tid == 0) {
    st_global_cg_f32(gate_logits_scratch + bid, logit);
    fence_acq_rel_gpu();
    const uint32_t prev = atom_acq_rel_add_u32(mlp_bar + 2, 1u);
    if (prev == uint32_t(kExperts - 1)) {
      // All 128 CTAs have already passed mlp_bar[0] and mlp_bar[1] -> race-free reset!
      st_global_rel_u32(mlp_bar + 0, 0u);
      st_global_rel_u32(mlp_bar + 1, 0u);
      st_global_rel_u32(mlp_bar + 2, 0u);
      s_is_last = 1u;
    } else {
      s_is_last = 0u;
    }
  }
  __syncthreads();
  if (!s_is_last) return;
  fence_acq_rel_gpu();
  if (warp == 0) {
    nc_finish_topk8_warp0(gate_logits_scratch, gate_bias, route_scale, out_topk_weights, out_topk_ids, lane);
  }
#endif
}

} // namespace norm_ctrl
} // namespace sglang_trellis
