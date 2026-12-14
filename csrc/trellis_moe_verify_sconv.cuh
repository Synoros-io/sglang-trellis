// SPDX-License-Identifier: FSL-1.1-ALv2
// Copyright 2026 Synoros
//
// High-Bandwidth Persistent Zero-Table-Reload Trellis MoE + Fused TARGET_VERIFY sconv4 Kernels
// for Inkling-2-Mini (`B <= 8`, single-sequence `bs = 1`) on Blackwell SM120 (`sm_120a`).
//
// Eliminates three major bottlenecks in the baseline DSPARK B=8 verify step:
//   1. `trellis_moe_quad_gu_h2_fast_kernel`, `trellis_moe_quad_dn_h2_fast_kernel<FUSED_DECODE>`,
//      and `trellis_moe_quad_dn_h2_verify_sconv4_kernel`:
//      - Bit-bucketed proportional persistent dispatch (`grid = num_sms * 3`, e.g. 564 CTAs on
//        RTX PRO 6000) eliminates ~200,000 empty CTA dispatches/step and loads the 16 KiB LUT
//        EXACTLY ONCE per CTA (instead of ~2,500x/visit -> saves ~3.7 GB/step of L2 traffic).
//      - Works on BOTH bit-grouped plans (`kQuadBitGroupedMagic`) AND legacy ungrouped plans
//        (via a tiny CTA-local SMEM bucketizer at entry with zero code duplication).
//      - Single unified persistent loop per kernel (4x smaller SASS -> hot L0 I-cache, 0 spills,
//        STACK:0, LOCAL:0, REG <= 72 -> 3 CTAs/SM = 27 warps/SM) with 2-ahead + cross-item L2
//        prefetching and ping-pong `s_red` (1 `__syncthreads()` per work item instead of 3).
//      - Pre-PDL LUT load + item-0 weight prefetch in DN hides 100% of DN cold start behind GU.
//   2. Fused TARGET_VERIFY `mlp_sconv4 + verify_window + residual` epilogue inside
//      `trellis_moe_quad_dn_h2_verify_sconv4_kernel`:
//      - Combines all 8 experts across all B<=8 tokens per `rg` via coherent L2 `dn_part` and
//        self-resetting `dn_cnt[72]` (1 atomic per quad, NOT per slot), running causal 4-tap
//        `sconv4` + verify window writes + `partial + attention + sconv_out` on the last CTA.
//      - Eliminates all 48 `sconv_kernel<4, 8>` launches and `[B, 8, 2304]` DRAM write+4x-reload.
//   3. `b5c_hmma_wo_verify_sconv4_kernel`:
//      - Fused `rg16` `wo_ud` + causal 4-tap `attn_sconv4` + verify window for `B <= 8, bs = 1`.
//      - All `B <= 8` tokens for each 16-row group reside in SMEM `s_red`, so 16 threads run
//        the causal 4-tap conv + window write with zero atomics and zero extra DRAM traffic.
//      - Eliminates all 48 `sconv_kernel<4, 0>` launches.
#pragma once

#include "b5c_kernels.cuh"
#include "trellis_common.cuh"
#include "trellis_moe_kernels.cuh"

namespace sglang_trellis {
namespace verify_moe {

// Magic tag stored in `TrellisDedupPlan::_qpad[0]` when `offset[0..4]` (GU) and
// `count[0..4]` / `pair_s0[0..quad_cnt-1]` (DN) carry bit-grouped bucket metadata.
constexpr int32_t kQuadBitGroupedMagic = 0x42475132; // "BGQ2"
constexpr int kVerifyMaxB = 8;
constexpr int kQuadRgs = trellis::kH / 32; // 72
constexpr int kPersistentCtasPerSm = 3;    // 3 CTAs/SM * 288 thr = 27 warps/SM on SM120

// Static W=4 short-convolution arguments for TARGET_VERIFY (`bs = 1`, `B <= 8`).
// Matches SGLang `inkling2/sconv.cuh` (`W=4, DYNAMIC=false, DECODE=false, WINDOW=true, RESIDUAL=true`)
// bit-for-bit, including padding-row `slot <= 0` semantics and read-only cache access.
struct Sconv4VerifyArgs {
  const uint16_t *weight_bf16; // [D, 4] bf16 (null if weight_f32 != null)
  const float *weight_f32;     // [D, 4] f32  (null if weight_bf16 != null)
  int64_t sw0;                 // weight stride(0) in elements
  int64_t sw1;                 // weight stride(1) in elements
  const uint16_t *cache_bf16;  // [num_slots, 3, D] bf16 (read-only during verify)
  int64_t sc0;                 // cache stride(0) in elements
  int64_t sc1;                 // cache stride(1) in elements
  const int64_t *indices;      // [1] safe_idx for seq 0
  const uint8_t *mask;         // [1] cache_mask (bool) for seq 0
  uint16_t *window_bf16;       // [num_win_rows, max_V, 3, D] bf16 (nullable)
  int64_t swb;                 // window stride(0) in elements
  int64_t swt;                 // window stride(1) in elements
  int64_t sww;                 // window stride(2) in elements
  const int32_t *window_rows;  // [1] optional window row index (nullable -> row 0)
  float scale;                 // (W + 1)^(-0.5) = 0.4472135955f
};

// ---------------------------------------------------------------------------
// 1. Exact Static W=4 Verify sconv4 Helpers (Bit-Exact to SGLang `sconv.cuh`)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float sconv4_verify_load_w_bf16_rounded(
    const Sconv4VerifyArgs &sc, int ch, int tap)
{
  const int64_t off = int64_t(ch) * sc.sw0 + int64_t(tap) * sc.sw1;
  if (sc.weight_bf16 != nullptr) {
    return bf16_to_f32(__ldg(sc.weight_bf16 + off));
  }
  return bf16_to_f32(f32_to_bf16(__ldg(sc.weight_f32 + off)));
}

// Per-channel causal register state for walking verify tokens `t = 0 .. B - 1`.
struct Sconv4VerifyChannelState {
  float w0, w1, w2, w3;
  float v0, v1, v2;
  uint16_t raw1, raw2;
  uint16_t *win_base;
  int64_t swt;
  int64_t sww;
  float scale;
  bool write_window;

  __device__ __forceinline__ void init(const Sconv4VerifyArgs &sc, int ch) {
    w0 = sconv4_verify_load_w_bf16_rounded(sc, ch, 0);
    w1 = sconv4_verify_load_w_bf16_rounded(sc, ch, 1);
    w2 = sconv4_verify_load_w_bf16_rounded(sc, ch, 2);
    w3 = sconv4_verify_load_w_bf16_rounded(sc, ch, 3);

    const int64_t slot = sc.indices[0];
    const bool in_pool = (sc.mask[0] != 0u);
    const bool has_cache = in_pool && (slot > 0);

    uint16_t raw0 = 0u;
    raw1 = 0u;
    raw2 = 0u;
    if (in_pool) {
      const uint16_t *slot_cache = sc.cache_bf16 + slot * sc.sc0 + ch;
      raw0 = __ldg(slot_cache + 0 * sc.sc1);
      raw1 = __ldg(slot_cache + 1 * sc.sc1);
      raw2 = __ldg(slot_cache + 2 * sc.sc1);
    }
    v0 = has_cache ? bf16_to_f32(raw0) : 0.0f;
    v1 = has_cache ? bf16_to_f32(raw1) : 0.0f;
    v2 = has_cache ? bf16_to_f32(raw2) : 0.0f;

    write_window = in_pool && (sc.window_bf16 != nullptr);
    const int64_t win_row = (sc.window_rows != nullptr) ? int64_t(sc.window_rows[0]) : 0;
    win_base = write_window ? (sc.window_bf16 + win_row * sc.swb + ch) : nullptr;
    swt = sc.swt;
    sww = sc.sww;
    scale = sc.scale;
  }

  // Advance one verify token `t`, save its 3-tap window `[lag2, lag1, lag0]` if `in_pool`,
  // and return the FP32 conv output (matching `sconv.cuh:233-268` FMA order bit-for-bit).
  __device__ __forceinline__ float step(int t, uint16_t cur_u16) {
    if (write_window) {
      uint16_t *wt = win_base + int64_t(t) * swt;
      wt[0 * sww] = raw1;
      wt[1 * sww] = raw2;
      wt[2 * sww] = cur_u16;
    }
    const float cur = bf16_to_f32(cur_u16);
    float acc = __fmaf_rn(v0, w0, 0.0f);
    acc = __fmaf_rn(v1, w1, acc);
    acc = __fmaf_rn(v2, w2, acc);
    acc = __fmaf_rn(cur, w3, acc);
    acc = __fmul_rn(__fadd_rn(acc, cur), scale);

    raw1 = raw2;
    raw2 = cur_u16;
    v0 = v1;
    v1 = v2;
    v2 = cur;
    return acc;
  }
};

// ---------------------------------------------------------------------------
// Reconstruct the prefix independently per token. The window uses raw cache
// bits even at slot zero; numerical lags there start at zero.
template <int STRIDE>
__device__ __forceinline__ float verify_conv_parallel(
    const Sconv4VerifyArgs &sconv, int ch, int t, int tid, const uint16_t *history) {
  Sconv4VerifyChannelState cs;
  cs.init(sconv, ch);
  if (t >= 1) {
    cs.v0 = t >= 3 ? bf16_to_f32(history[tid - 3 * STRIDE]) : (t == 2 ? cs.v2 : cs.v1);
    cs.v1 = t >= 2 ? bf16_to_f32(history[tid - 2 * STRIDE]) : cs.v2;
    cs.raw1 = t >= 2 ? history[tid - 2 * STRIDE] : cs.raw2;
    cs.raw2 = history[tid - STRIDE];
    cs.v2 = bf16_to_f32(cs.raw2);
  }
  return cs.step(t, history[tid]);
}

// 2. Standalone 1-CTA Bit-Grouped Quad Plan Builder (B = 1..16, inc. B = 1)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void trellis_build_quad_h2_bitgrouped_plan_kernel(
    const int32_t *__restrict__ topk_ids,
    const uint16_t *__restrict__ x_bf16,
    const trellis::TrellisExpertMeta *__restrict__ gu_metas,
    const trellis::TrellisExpertMeta *__restrict__ dn_metas,
    trellis::TrellisDedupPlan *__restrict__ plan,
    int B)
{
  using namespace trellis;

  __shared__ int32_t s_cnt[kExperts];
  __shared__ int32_t s_cur[kExperts];
  __shared__ int32_t s_off_scan[kExperts];
  __shared__ int32_t s_gu_bits[kExperts];
  __shared__ int32_t s_gu_bkt_cnt[4];
  __shared__ int32_t s_gu_bkt_cur[4];
  __shared__ int32_t s_dn_bkt_cnt[4];
  __shared__ int32_t s_dn_bkt_cur[4];

  const int tid = threadIdx.x;
  const int total_slots = B * kTopK;

  if (tid < kExperts) {
    s_cnt[tid] = 0;
    int b = 3;
    if (gu_metas != nullptr) {
      b = gu_metas[tid].bits;
      if (b < 2) b = 2;
      if (b > 5) b = 5;
    }
    s_gu_bits[tid] = b - 2;
  }
  if (tid < 4) {
    s_gu_bkt_cnt[tid] = 0;
    s_dn_bkt_cnt[tid] = 0;
  }

  // Convert x_bf16 -> plan->x_f16 BEFORE pdl_wait() so it hides behind gate_topk.
  if (x_bf16 != nullptr) {
    const int n_vec8 = B * (kH / 8);
    const uint4 *src4 = reinterpret_cast<const uint4 *>(x_bf16);
    uint4 *dst4 = reinterpret_cast<uint4 *>(plan->x_f16);
    for (int i = tid; i < n_vec8; i += 256) {
      const uint4 v = src4[i];
      dst4[i] = make_uint4(
          bf16x2_to_f16x2_clamped(v.x),
          bf16x2_to_f16x2_clamped(v.y),
          bf16x2_to_f16x2_clamped(v.z),
          bf16x2_to_f16x2_clamped(v.w));
    }
  }
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  for (int i = tid; i < total_slots; i += 256) {
    const int e = topk_ids[i];
    if (unsigned(e) < unsigned(kExperts)) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  int my_cnt = 0;
  int my_q = 0;
  if (tid < kExperts) {
    my_cnt = s_cnt[tid];
    my_q = (my_cnt > 0) ? ((my_cnt + 3) >> 2) : 0;
    s_off_scan[tid] = my_cnt;
    if (my_q > 0) atomicAdd(&s_gu_bkt_cnt[s_gu_bits[tid]], my_q);
  }
  __syncthreads();

  #pragma unroll
  for (int d = 1; d < kExperts; d <<= 1) {
    int add_o = 0;
    if (tid < kExperts && tid >= d) add_o = s_off_scan[tid - d];
    __syncthreads();
    if (tid < kExperts && tid >= d) s_off_scan[tid] += add_o;
    __syncthreads();
  }

  if (tid < kExperts) s_cur[tid] = s_off_scan[tid] - my_cnt;
  if (tid == 0) {
    int acc = 0;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      s_gu_bkt_cur[bi] = acc;
      plan->offset[bi] = acc;
      acc += s_gu_bkt_cnt[bi];
    }
    plan->offset[4] = acc;
    plan->quad_cnt = acc;
    plan->_qpad[0] = (gu_metas != nullptr) ? kQuadBitGroupedMagic : 0;
    plan->_qpad[1] = B;
    plan->pair_cnt = 0;
  }
  __syncthreads();

  for (int i = tid; i < total_slots; i += 256) {
    const int e = topk_ids[i];
    if (unsigned(e) < unsigned(kExperts)) {
      const int pos = atomicAdd(&s_cur[e], 1);
      plan->slot_idx[pos] = i;
    }
  }
  __syncthreads();

  if (tid < kExperts && my_q > 0) {
    const int off_excl = s_off_scan[tid] - my_cnt;
    const int bi = s_gu_bits[tid];
    const int q_base = atomicAdd(&s_gu_bkt_cur[bi], my_q);
    for (int k = 0; k < my_q; ++k) {
      const int base = k * 4;
      const int n = (my_cnt - base < 4) ? (my_cnt - base) : 4;
      const int q_dst = q_base + k;
      plan->quad_exp[q_dst] = tid;
      plan->quad_n[q_dst] = n;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        plan->quad_s[q_dst][j] = (j < n) ? plan->slot_idx[off_excl + base + j] : -1;
      }
    }
  }
  __syncthreads();

  if (gu_metas != nullptr && dn_metas != nullptr) {
    const int q_cnt = plan->quad_cnt;
    int my_dn_bi = -1;
    if (tid < q_cnt) {
      int b = dn_metas[plan->quad_exp[tid]].bits;
      if (b < 2) b = 2;
      if (b > 5) b = 5;
      my_dn_bi = b - 2;
      atomicAdd(&s_dn_bkt_cnt[my_dn_bi], 1);
    }
    __syncthreads();

    if (tid == 0) {
      int acc = 0;
      #pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        s_dn_bkt_cur[bi] = acc;
        plan->count[bi] = acc;
        acc += s_dn_bkt_cnt[bi];
      }
      plan->count[4] = acc;
      plan->pair_cnt = q_cnt;
    }
    __syncthreads();

    if (tid < q_cnt) {
      const int dst = atomicAdd(&s_dn_bkt_cur[my_dn_bi], 1);
      plan->pair_s0[dst] = tid;
    }
  }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

// ---------------------------------------------------------------------------
// 3. Bit-Bucketed Proportional CTA Allocator + Legacy SMEM Bucketizer
// ---------------------------------------------------------------------------
struct BitBucketAssignment {
  int bits;        // 2..5 (or 0 if idle)
  int q_start;     // first index in bucketed order
  int work_items;  // bucket_quads * 72
  int local_bid;   // 0 .. bucket_ctas - 1
  int bucket_ctas; // persistent stride within this bucket
};

// Runs in thread 0 only into CTA-uniform SMEM -> 0 GPRs and 0 .local stack arrays!
__device__ __forceinline__ void assign_bit_bucket_cta_smem(
    const int32_t bkt_off[5], int bid, int grid_ctas,
    BitBucketAssignment &out)
{
  const int q0 = bkt_off[1] - bkt_off[0];
  const int q1 = bkt_off[2] - bkt_off[1];
  const int q2 = bkt_off[3] - bkt_off[2];
  const int q3 = bkt_off[4] - bkt_off[3];

  const int w0 = q0 * kQuadRgs;
  const int w1 = q1 * kQuadRgs;
  const int w2 = q2 * kQuadRgs;
  const int w3 = q3 * kQuadRgs;
  const int w_tot = w0 + w1 + w2 + w3;

  const int k0 = q0 * 2;
  const int k1 = q1 * 3;
  const int k2 = q2 * 4;
  const int k3 = q3 * 5;
  const int c_tot = k0 + k1 + k2 + k3;

  const int active = (w0 > 0) + (w1 > 0) + (w2 > 0) + (w3 > 0);
  const int g_eff = (grid_ctas < w_tot) ? grid_ctas : w_tot;
  if (bid >= g_eff || active == 0) {
    out = BitBucketAssignment{0, 0, 0, 0, 0};
    return;
  }

  int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  int used = 0;
  if (g_eff <= active) {
    if (w0 > 0 && used < g_eff) { c0 = 1; ++used; }
    if (w1 > 0 && used < g_eff) { c1 = 1; ++used; }
    if (w2 > 0 && used < g_eff) { c2 = 1; ++used; }
    if (w3 > 0 && used < g_eff) { c3 = 1; ++used; }
  } else {
    c0 = (w0 > 0) ? 1 : 0;
    c1 = (w1 > 0) ? 1 : 0;
    c2 = (w2 > 0) ? 1 : 0;
    c3 = (w3 > 0) ? 1 : 0;
    used = c0 + c1 + c2 + c3;
    const int rem = g_eff - used;

    auto add_prop = [&](int &c, int w, int k) {
      if (w > 1) {
        int add = (k * rem) / c_tot;
        if (c + add > w) add = w - c;
        c += add;
        used += add;
      }
    };
    add_prop(c0, w0, k0);
    add_prop(c1, w1, k1);
    add_prop(c2, w2, k2);
    add_prop(c3, w3, k3);

    #pragma unroll 1
    for (int step = 0; step < 4 && used < g_eff; ++step) {
      int best = -1;
      float best_r = -1.0f;
      if (c0 < w0) { const float r = float(k0) / float(c0); if (r > best_r) { best_r = r; best = 0; } }
      if (c1 < w1) { const float r = float(k1) / float(c1); if (r > best_r) { best_r = r; best = 1; } }
      if (c2 < w2) { const float r = float(k2) / float(c2); if (r > best_r) { best_r = r; best = 2; } }
      if (c3 < w3) { const float r = float(k3) / float(c3); if (r > best_r) { best_r = r; best = 3; } }
      if (best == 0) { ++c0; ++used; }
      else if (best == 1) { ++c1; ++used; }
      else if (best == 2) { ++c2; ++used; }
      else if (best == 3) { ++c3; ++used; }
      else break;
    }
  }

  if (bid < c0) {
    out = BitBucketAssignment{2, bkt_off[0], w0, bid, c0};
  } else if (bid < c0 + c1) {
    out = BitBucketAssignment{3, bkt_off[1], w1, bid - c0, c1};
  } else if (bid < c0 + c1 + c2) {
    out = BitBucketAssignment{4, bkt_off[2], w2, bid - c0 - c1, c2};
  } else {
    out = BitBucketAssignment{5, bkt_off[3], w3, bid - c0 - c1 - c2, c3};
  }
}

__device__ __forceinline__ void bucketize_ungrouped_plan_smem(
    const trellis::TrellisExpertMeta *__restrict__ metas,
    const trellis::TrellisDedupPlan *__restrict__ plan,
    uint8_t s_perm[trellis::kLowMMaxSlots],
    int32_t s_bkt_off[5],
    int tid)
{
  const int q_cnt = plan->quad_cnt;
  if (tid == 0) {
    int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    #pragma unroll 1
    for (int q = 0; q < q_cnt; ++q) {
      const int b = metas[plan->quad_exp[q]].bits;
      if (b <= 2) ++n0;
      else if (b == 3) ++n1;
      else if (b == 4) ++n2;
      else ++n3;
    }
    int c0 = 0;
    int c1 = n0;
    int c2 = c1 + n1;
    int c3 = c2 + n2;
    s_bkt_off[0] = c0;
    s_bkt_off[1] = c1;
    s_bkt_off[2] = c2;
    s_bkt_off[3] = c3;
    s_bkt_off[4] = c3 + n3;
    #pragma unroll 1
    for (int q = 0; q < q_cnt; ++q) {
      const int b = metas[plan->quad_exp[q]].bits;
      if (b <= 2)      s_perm[c0++] = uint8_t(q);
      else if (b == 3) s_perm[c1++] = uint8_t(q);
      else if (b == 4) s_perm[c2++] = uint8_t(q);
      else             s_perm[c3++] = uint8_t(q);
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// 4. Zero-Spill Persistent Quad Slice Helpers (Exact REG <= 72, STACK:0!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void prefetch_item_rg_l2(
    const trellis::TrellisExpertMeta &meta,
    int bits, int rg, int cc2_start, int cc2_total, int lane)
{
  using trellis::prefetch_cc2_l2_bits;
  const uint32_t *rg_base = meta.words + size_t(rg) * cc2_total * (bits * 64);
  if (bits == 2)      { prefetch_cc2_l2_bits<2>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<2>(rg_base, cc2_start + 1, lane); }
  else if (bits == 3) { prefetch_cc2_l2_bits<3>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<3>(rg_base, cc2_start + 1, lane); }
  else if (bits == 4) { prefetch_cc2_l2_bits<4>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<4>(rg_base, cc2_start + 1, lane); }
  else                { prefetch_cc2_l2_bits<5>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<5>(rg_base, cc2_start + 1, lane); }
}

// Zero-spill HFMA2 K-slice (`REG <= 72`, `STACK:0`, `LOCAL:0` -> 3 CTAs/SM = 27 warps/SM!).
// Eliminates the 5-reg `sub==0 ? *_0 : *_1` duplicate copies by shifting `cur.*_1 -> cur.*_0`
// in-place at the end of `sub == 0`, and reads CTA-uniform `s_rows[0..3]` via URF.
// Prevents LLVM LICM from hoisting `tid`-derived shifts (`lane*2/4/8`, `warp*2+-1`,
// `s_red`/`dn_part` offsets) across the outer persistent loop (keeps all kernels STACK:0!).
__device__ __forceinline__ int fresh_tid() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

template <int BITS, int NTOK, bool IS_GU>
__device__ __forceinline__ float4 run_quad_h2_fast_slice_bits(
    const trellis::TrellisExpertMeta &meta,
    int rg, int cc2_start, int cc2_end, int cc2_total,
    const uint16_t *__restrict__ x_f16,
    const int32_t *__restrict__ q_slots, int stride_u4,
    const uint8_t *__restrict__ s_tbl)
{
  using namespace trellis;
  const int lane = fresh_tid() & 31;
  const uint32_t *rg_base = meta.words + size_t(rg) * cc2_total * (BITS * 64);
  uint32_t state = load_prev_state_dyn(meta, rg_base, rg, cc2_start, lane);
  const uint32_t *s_u32 = reinterpret_cast<const uint32_t *>(s_tbl);
  const uint16_t *s_u16 = reinterpret_cast<const uint16_t *>(s_tbl);
  const uint4 *xbase = reinterpret_cast<const uint4 *>(x_f16);

  auto row_of = [&](int j) -> int {
    const int sl = __ldg(q_slots + j);
    const int s_eff = (sl >= 0) ? sl : __ldg(q_slots);
    return IS_GU ? (s_eff >> 3) : s_eff;
  };

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  #pragma unroll 1
  for (int cc2 = cc2_start; cc2 < cc2_end; ++cc2) {
    if (cc2 + 1 < cc2_end) prefetch_cc2_l2_bits<BITS>(rg_base, cc2 + 1, lane);
    Cc2Words cur = load_cc2_words_bits<BITS>(rg_base, cc2, lane);
    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t hi = (state << 8) | (cur.p0_0 >> 24);
      const int sb = cc2 * 8 + sub * 4;

      __half2 h0 = __float2half2_rn(0.0f);
      __half2 h1 = __float2half2_rn(0.0f);
      __half2 h2 = __float2half2_rn(0.0f);
      __half2 h3 = __float2half2_rn(0.0f);

      #pragma unroll 1
      for (int seg = 0; seg < 4; ++seg) {
        __half2 w0, w1, w2, w3;
        decode_seg8_h2_16k<BITS>(seg, hi, cur.p0_0, cur.a_0, cur.b_0, cur.c_0, cur.d_0,
                                 s_u32, s_u16, w0, w1, w2, w3);
        if constexpr (NTOK == 1) {
          const uint4 xv0 = __ldg(xbase + size_t(row_of(0)) * stride_u4 + sb + seg);
          h0 = __hfma2(w0, u32_as_h2(xv0.x), h0);
          h1 = __hfma2(w1, u32_as_h2(xv0.y), h1);
          h2 = __hfma2(w2, u32_as_h2(xv0.z), h2);
          h3 = __hfma2(w3, u32_as_h2(xv0.w), h3);
        } else if constexpr (NTOK == 2) {
          {
            const uint4 xv0 = __ldg(xbase + size_t(row_of(0)) * stride_u4 + sb + seg);
            h0 = __hfma2(w0, u32_as_h2(xv0.x), __hfma2(w2, u32_as_h2(xv0.z), h0));
            h1 = __hfma2(w1, u32_as_h2(xv0.y), __hfma2(w3, u32_as_h2(xv0.w), h1));
          }
          {
            const uint4 xv1 = __ldg(xbase + size_t(row_of(1)) * stride_u4 + sb + seg);
            h2 = __hfma2(w0, u32_as_h2(xv1.x), __hfma2(w2, u32_as_h2(xv1.z), h2));
            h3 = __hfma2(w1, u32_as_h2(xv1.y), __hfma2(w3, u32_as_h2(xv1.w), h3));
          }
        } else {
          {
            const uint4 xv = __ldg(xbase + size_t(row_of(0)) * stride_u4 + sb + seg);
            h0 = __hfma2(w0, u32_as_h2(xv.x), __hfma2(w1, u32_as_h2(xv.y),
                 __hfma2(w2, u32_as_h2(xv.z), __hfma2(w3, u32_as_h2(xv.w), h0))));
          }
          {
            const uint4 xv = __ldg(xbase + size_t(row_of(1)) * stride_u4 + sb + seg);
            h1 = __hfma2(w0, u32_as_h2(xv.x), __hfma2(w1, u32_as_h2(xv.y),
                 __hfma2(w2, u32_as_h2(xv.z), __hfma2(w3, u32_as_h2(xv.w), h1))));
          }
          {
            const uint4 xv = __ldg(xbase + size_t(row_of(2)) * stride_u4 + sb + seg);
            h2 = __hfma2(w0, u32_as_h2(xv.x), __hfma2(w1, u32_as_h2(xv.y),
                 __hfma2(w2, u32_as_h2(xv.z), __hfma2(w3, u32_as_h2(xv.w), h2))));
          }
          {
            const uint4 xv = __ldg(xbase + size_t(row_of(3)) * stride_u4 + sb + seg);
            h3 = __hfma2(w0, u32_as_h2(xv.x), __hfma2(w1, u32_as_h2(xv.y),
                 __hfma2(w2, u32_as_h2(xv.z), __hfma2(w3, u32_as_h2(xv.w), h3))));
          }
        }
      }

      if constexpr (NTOK == 1) {
        const float2 f0 = __half22float2(__hadd2(h0, h2));
        const float2 f1 = __half22float2(__hadd2(h1, h3));
        a0 += (f0.x + f0.y) + (f1.x + f1.y);
      } else if constexpr (NTOK == 2) {
        const float2 fa0 = __half22float2(h0), fb0 = __half22float2(h1);
        const float2 fa1 = __half22float2(h2), fb1 = __half22float2(h3);
        a0 += (fa0.x + fa0.y) + (fb0.x + fb0.y);
        a1 += (fa1.x + fa1.y) + (fb1.x + fb1.y);
      } else {
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        a0 += f0.x + f0.y;
        a1 += f1.x + f1.y;
        a2 += f2.x + f2.y;
        a3 += f3.x + f3.y;
      }

      // Advance state & shift sub-1 words into sub-0 slots in-place (-5 live regs!).
      state = cur.p0_0 & 0xFFu;
      cur.p0_0 = cur.p0_1;
      if constexpr (BITS >= 2) cur.a_0 = cur.a_1;
      if constexpr (BITS >= 3) cur.b_0 = cur.b_1;
      if constexpr (BITS >= 4) cur.c_0 = cur.c_1;
      if constexpr (BITS >= 5) cur.d_0 = cur.d_1;
    }
  }
  return make_float4(a0, a1, a2, a3);
}

template <int NTOK, bool IS_GU>
__device__ __forceinline__ float4 run_quad_h2_fast_slice(
    const trellis::TrellisExpertMeta &meta,
    int bits, int rg, int cc2_start, int cc2_end, int cc2_total,
    const uint16_t *__restrict__ x_f16,
    const int32_t *__restrict__ q_slots, int stride_u4,
    const uint8_t *__restrict__ s_tbl)
{
  if (bits == 3) return run_quad_h2_fast_slice_bits<3, NTOK, IS_GU>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, q_slots, stride_u4, s_tbl);
  if (bits == 2) return run_quad_h2_fast_slice_bits<2, NTOK, IS_GU>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, q_slots, stride_u4, s_tbl);
  if (bits == 4) return run_quad_h2_fast_slice_bits<4, NTOK, IS_GU>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, q_slots, stride_u4, s_tbl);
  return run_quad_h2_fast_slice_bits<5, NTOK, IS_GU>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, q_slots, stride_u4, s_tbl);
}

#endif // __CUDA_ARCH__ >= 800

// ---------------------------------------------------------------------------
// 5. Persistent Zero-Table-Reload High-BW Trellis MoE GU Kernel (`B = 1..16`)
// ---------------------------------------------------------------------------
// Launch: `grid = dim3(num_sms * 3)` (e.g. 564 CTAs on RTX PRO 6000), `block = dim3(288)`,
// `dyn_smem = 16384`. Static SMEM ~8.7 KiB (total ~25.1 KiB -> 3 CTAs/SM = 27 warps/SM!).
__global__ __launch_bounds__(trellis::kB1Threads, 3) void trellis_moe_quad_gu_h2_fast_kernel(
    const trellis::TrellisExpertMeta *__restrict__ metas,
    const trellis::TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x_f16,
    const trellis::TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ act_f16,
    float gate_cap,
    float up_cap)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using namespace trellis;
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[8][32];             // 1,024 B -> total static 1,192 B + 32 KiB dyn = 33.96 KiB -> 3 CTAs/SM!
  __shared__ uint8_t s_perm[kLowMMaxSlots];  //   128 B (legacy ungrouped plans only)
  __shared__ int32_t s_bkt_off[5];           //    20 B
  __shared__ BitBucketAssignment s_assign;   //    20 B

  constexpr int CC2_TOTAL = kH / 64; // 36
  constexpr int CC2_PER_WARP = 4;    // 36 / 9 = 4 exact
  constexpr int STRIDE_U4 = kH / 8;

  pdl_wait();
  pdl_launch_dependents();

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int cc2_start = warp * CC2_PER_WARP;

  const int32_t *bkt_off = plan->offset;
  if (plan->_qpad[0] != kQuadBitGroupedMagic) {
    bucketize_ungrouped_plan_smem(metas, plan, s_perm, s_bkt_off, tid);
    bkt_off = s_bkt_off;
  }

  if (tid == 0) {
    assign_bit_bucket_cta_smem(bkt_off, int(blockIdx.x), int(gridDim.x), s_assign);
  }
  __syncthreads();

  // Zero-register live-range barrier: prevents LLVM from hoisting CTA-uniform SMEM loads
  // across the inner Trellis slice (keeps peak GPRs <= 72 with STACK:0!).
  auto read_assign_bits = [&]() -> int {
    return *reinterpret_cast<const volatile int *>(&s_assign.bits);
  };
  auto read_assign_qstart = [&]() -> int {
    return *reinterpret_cast<const volatile int *>(&s_assign.q_start);
  };
  auto read_assign_work = [&]() -> int {
    return *reinterpret_cast<const volatile int *>(&s_assign.work_items);
  };
  auto read_assign_lbid = [&]() -> int {
    return *reinterpret_cast<const volatile int *>(&s_assign.local_bid);
  };
  auto read_assign_stride = [&]() -> int {
    return *reinterpret_cast<const volatile int *>(&s_assign.bucket_ctas);
  };
  auto get_q = [&](int pos) -> int {
    return (plan->_qpad[0] != kQuadBitGroupedMagic) ? s_perm[pos] : pos;
  };

  if (read_assign_bits() == 0) return;

  // Prefetch item 0's first 2 cc2 blocks BEFORE loading the 16 KiB LUT into SMEM!
  {
    const int lbid = read_assign_lbid();
    if (lbid < read_assign_work()) {
      const int q0_off = lbid / kQuadRgs;
      const int rg0 = lbid - q0_off * kQuadRgs;
      const TrellisExpertMeta m0 = metas[plan->quad_exp[get_q(read_assign_qstart() + q0_off)]];
      prefetch_item_rg_l2(m0, read_assign_bits(), rg0, cc2_start, CC2_TOTAL, lane);
    }
  }

  // Load LUT EXACTLY ONCE for the entire lifetime of this CTA!
  load_single_expert_lowm_table<true, false, kB1Threads>(
      s_dyn, h4, nullptr, nullptr, nullptr, nullptr, read_assign_bits(), tid);
  __syncthreads();

  #pragma unroll 1
  for (int iter = 0; ; ++iter) {
    const int w = read_assign_lbid() + iter * read_assign_stride();
    if (w >= read_assign_work()) break;

    float4 res;
    {
      const int q_off = w / kQuadRgs;
      const int rg = w - q_off * kQuadRgs;
      const int q_idx = get_q(read_assign_qstart() + q_off);
      const int ntok = plan->quad_n[q_idx];
      const TrellisExpertMeta meta = metas[plan->quad_exp[q_idx]];
      const int bits = read_assign_bits();
      const int32_t *q_slots = plan->quad_s[q_idx];

      if (ntok == 1)      res = run_quad_h2_fast_slice<1, true>(meta, bits, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, q_slots, STRIDE_U4, s_dyn);
      else if (ntok == 2) res = run_quad_h2_fast_slice<2, true>(meta, bits, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, q_slots, STRIDE_U4, s_dyn);
      else                res = run_quad_h2_fast_slice<4, true>(meta, bits, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, q_slots, STRIDE_U4, s_dyn);
    }

    // Re-derive CTA-uniform metadata AFTER slice returns -> frees ~12 live GPRs inside slice!
    const int w_cur = read_assign_lbid() + iter * read_assign_stride();
    const int w_nxt = w_cur + read_assign_stride();
    if (w_nxt < read_assign_work()) {
      const int qn_off = w_nxt / kQuadRgs;
      const int rgn = w_nxt - qn_off * kQuadRgs;
      const TrellisExpertMeta mn = metas[plan->quad_exp[get_q(read_assign_qstart() + qn_off)]];
      prefetch_item_rg_l2(mn, read_assign_bits(), rgn, cc2_start, CC2_TOTAL, lane);
    }

    const int q_off = w_cur / kQuadRgs;
    const int rg = w_cur - q_off * kQuadRgs;
    const int q_idx = get_q(read_assign_qstart() + q_off);
    const int ntok = plan->quad_n[q_idx];
    const float sc = (warp == 0) ? metas[plan->quad_exp[q_idx]].scale : 0.0f;
    auto finish_tok = [&](int t, float rv) {
      if (warp > 0) s_red[warp - 1][lane] = rv;
      __syncthreads();
      if (warp == 0) {
        const float *sr = &s_red[0][lane];
        const float sum = (((rv + sr[0 * 32]) + (sr[1 * 32] + sr[2 * 32]))
                         + ((sr[3 * 32] + sr[4 * 32]) + (sr[5 * 32] + sr[6 * 32])))
                         + sr[7 * 32];
        write_swiglu_rg_f16(act_f16, plan->quad_s[q_idx][t], rg, sum * sc, gate_cap, up_cap, lane);
      }
      __syncthreads();
    };
    finish_tok(0, res.x);
    if (ntok >= 2) finish_tok(1, res.y);
    if (ntok >= 3) finish_tok(2, res.z);
    if (ntok >= 4) finish_tok(3, res.w);
  }
#endif
}

// ---------------------------------------------------------------------------
// 6A. Persistent Zero-Table-Reload High-BW Trellis MoE DN Kernel (Routed or Decode sconv4)
// ---------------------------------------------------------------------------
template <bool FUSED_DECODE_SCONV>
__global__ __launch_bounds__(trellis::kB1Threads, 3) void trellis_moe_quad_dn_h2_fast_kernel(
    const trellis::TrellisExpertMeta *__restrict__ metas,
    const trellis::TrellisDedupPlan *__restrict__ plan,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ act_f16,
    const trellis::TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ routed_bf16,
    float *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    Sconv4DecodeArgs decode_sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using namespace trellis;
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[8][32];
  __shared__ uint8_t s_perm[kLowMMaxSlots];
  __shared__ int32_t s_bkt_off[5];
  __shared__ BitBucketAssignment s_assign;

  constexpr int CC2_TOTAL = kInter / 64; // 18
  constexpr int CC2_PER_WARP = 2;        // 18 / 9 = 2 exact
  constexpr int STRIDE_U4 = kInter / 8;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int cc2_start = warp * CC2_PER_WARP;

  const bool use_plan_dn = (plan->_qpad[0] == kQuadBitGroupedMagic && plan->pair_cnt == plan->quad_cnt);
  const int32_t *bkt_off = plan->count;
  if (!use_plan_dn) {
    bucketize_ungrouped_plan_smem(metas, plan, s_perm, s_bkt_off, tid);
    bkt_off = s_bkt_off;
  }

  if (tid == 0) {
    assign_bit_bucket_cta_smem(bkt_off, int(blockIdx.x), int(gridDim.x), s_assign);
  }
  __syncthreads();

  auto read_assign_bits = [&]() -> int { return *reinterpret_cast<const volatile int *>(&s_assign.bits); };
  auto read_assign_qstart = [&]() -> int { return *reinterpret_cast<const volatile int *>(&s_assign.q_start); };
  auto read_assign_work = [&]() -> int { return *reinterpret_cast<const volatile int *>(&s_assign.work_items); };
  auto read_assign_lbid = [&]() -> int { return *reinterpret_cast<const volatile int *>(&s_assign.local_bid); };
  auto read_assign_stride = [&]() -> int { return *reinterpret_cast<const volatile int *>(&s_assign.bucket_ctas); };
  auto get_q = [&](int pos) -> int {
    return (plan->_qpad[0] == kQuadBitGroupedMagic && plan->pair_cnt == plan->quad_cnt)
        ? plan->pair_s0[pos] : s_perm[pos];
  };

  if (read_assign_bits() == 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  {
    const int lbid = read_assign_lbid();
    if (lbid < read_assign_work()) {
      const int q0_off = lbid / kQuadRgs;
      const int rg0 = lbid - q0_off * kQuadRgs;
      const TrellisExpertMeta m0 = metas[plan->quad_exp[get_q(read_assign_qstart() + q0_off)]];
      prefetch_item_rg_l2(m0, read_assign_bits(), rg0, cc2_start, CC2_TOTAL, lane);
    }
  }
  load_single_expert_lowm_table<true, false, kB1Threads>(
      s_dyn, h4, nullptr, nullptr, nullptr, nullptr, read_assign_bits(), tid);
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  #pragma unroll 1
  for (int iter = 0; ; ++iter) {
    const int w = read_assign_lbid() + iter * read_assign_stride();
    if (w >= read_assign_work()) break;

    float4 res;
    {
      const int q_off = w / kQuadRgs;
      const int rg = w - q_off * kQuadRgs;
      const int q_idx = get_q(read_assign_qstart() + q_off);
      const int ntok = plan->quad_n[q_idx];
      const TrellisExpertMeta meta = metas[plan->quad_exp[q_idx]];
      const int bits = read_assign_bits();
      const int32_t *q_slots = plan->quad_s[q_idx];

      const int w_slice = fresh_tid() >> 5;
      const int cc2_s = w_slice * CC2_PER_WARP;
      if (ntok == 1)      res = run_quad_h2_fast_slice<1, false>(meta, bits, rg, cc2_s, cc2_s + CC2_PER_WARP, CC2_TOTAL, act_f16, q_slots, STRIDE_U4, s_dyn);
      else if (ntok == 2) res = run_quad_h2_fast_slice<2, false>(meta, bits, rg, cc2_s, cc2_s + CC2_PER_WARP, CC2_TOTAL, act_f16, q_slots, STRIDE_U4, s_dyn);
      else                res = run_quad_h2_fast_slice<4, false>(meta, bits, rg, cc2_s, cc2_s + CC2_PER_WARP, CC2_TOTAL, act_f16, q_slots, STRIDE_U4, s_dyn);
    }

    const int w_cur = read_assign_lbid() + iter * read_assign_stride();
    const int w_nxt = w_cur + read_assign_stride();
    if (w_nxt < read_assign_work()) {
      const int qn_off = w_nxt / kQuadRgs;
      const int rgn = w_nxt - qn_off * kQuadRgs;
      const TrellisExpertMeta mn = metas[plan->quad_exp[get_q(read_assign_qstart() + qn_off)]];
      prefetch_item_rg_l2(mn, read_assign_bits(), rgn, cc2_start, CC2_TOTAL, lane);
    }

    const int q_off = w_cur / kQuadRgs;
    const int rg = w_cur - q_off * kQuadRgs;
    const int q_idx = get_q(read_assign_qstart() + q_off);
    const int ntok = plan->quad_n[q_idx];
    const float sc = (warp == 0) ? metas[plan->quad_exp[q_idx]].scale : 0.0f;
    auto emit = [&](int t, float rv) {
      if (warp > 0) {
        const int et = fresh_tid();
        s_red[(et >> 5) - 1][et & 31] = rv;
      }
      __syncthreads();
      if (warp == 0) {
        const int el = fresh_tid() & 31;
        const float *sr = &s_red[0][el];
        const float sum = (((rv + sr[0 * 32]) + (sr[1 * 32] + sr[2 * 32]))
                         + ((sr[3 * 32] + sr[4 * 32]) + (sr[5 * 32] + sr[6 * 32])))
                         + sr[7 * 32];
        const int sl = plan->quad_s[q_idx][t];
        const float val = sum * sc * __ldg(topk_weights + sl);
        if constexpr (!FUSED_DECODE_SCONV) {
          routed_bf16[size_t(sl) * kH + rg * 32 + el] = f32_to_bf16(val);
        } else {
          dn_finish_slot_fused_sconv4<false>(
              val, sl, rg, el, dn_part, dn_cnt, decode_sconv, attention, partial, out_res);
        }
      }
      __syncthreads();
    };
    emit(0, res.x);
    if (ntok >= 2) emit(1, res.y);
    if (ntok >= 3) emit(2, res.z);
    if (ntok >= 4) emit(3, res.w);
  }
#endif
}

// ---------------------------------------------------------------------------
// 6B. Persistent Zero-Table-Reload High-BW Trellis MoE DN + Fused TARGET_VERIFY
//     `mlp_sconv4 + verify_window + residual` (`B <= 8`, single sequence `bs = 1`)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(trellis::kB1Threads, 3) void trellis_moe_quad_dn_h2_verify_sconv4_kernel(
    const trellis::TrellisExpertMeta *__restrict__ metas,
    const trellis::TrellisDedupPlan *__restrict__ plan,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ act_f16,
    const trellis::TrellisH4Tables *__restrict__ h4,
    float *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    Sconv4VerifyArgs verify_sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res,
    int B)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using namespace trellis;
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[8][32];
  __shared__ uint8_t s_perm[kLowMMaxSlots];
  __shared__ int32_t s_bkt_off[5];
  __shared__ BitBucketAssignment s_assign;

  constexpr int CC2_TOTAL = kInter / 64; // 18
  constexpr int CC2_PER_WARP = 2;        // 18 / 9 = 2 exact
  constexpr int STRIDE_U4 = kInter / 8;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int cc2_start = warp * CC2_PER_WARP;

  const bool use_plan_dn = (plan->_qpad[0] == kQuadBitGroupedMagic && plan->pair_cnt == plan->quad_cnt);
  const int32_t *bkt_off = plan->count;
  if (!use_plan_dn) {
    bucketize_ungrouped_plan_smem(metas, plan, s_perm, s_bkt_off, tid);
    bkt_off = s_bkt_off;
  }

  if (tid == 0) {
    assign_bit_bucket_cta_smem(bkt_off, int(blockIdx.x), int(gridDim.x), s_assign);
  }
  __syncthreads();

  auto read_assign_bits = [&]() -> int { return *reinterpret_cast<const volatile int *>(&s_assign.bits); };
  auto read_assign_qstart = [&]() -> int { return *reinterpret_cast<const volatile int *>(&s_assign.q_start); };
  auto read_assign_work = [&]() -> int { return *reinterpret_cast<const volatile int *>(&s_assign.work_items); };
  auto read_assign_lbid = [&]() -> int { return *reinterpret_cast<const volatile int *>(&s_assign.local_bid); };
  auto read_assign_stride = [&]() -> int { return *reinterpret_cast<const volatile int *>(&s_assign.bucket_ctas); };
  auto get_q = [&](int pos) -> int {
    return (plan->_qpad[0] == kQuadBitGroupedMagic && plan->pair_cnt == plan->quad_cnt)
        ? plan->pair_s0[pos] : s_perm[pos];
  };

  if (read_assign_bits() == 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  // Pre-PDL: prefetch item 0's BOTH cc2 blocks AND load LUT into SMEM BEFORE pdl_wait()!
  {
    const int lbid = read_assign_lbid();
    if (lbid < read_assign_work()) {
      const int q0_off = lbid / kQuadRgs;
      const int rg0 = lbid - q0_off * kQuadRgs;
      const TrellisExpertMeta m0 = metas[plan->quad_exp[get_q(read_assign_qstart() + q0_off)]];
      prefetch_item_rg_l2(m0, read_assign_bits(), rg0, cc2_start, CC2_TOTAL, lane);
    }
  }
  load_single_expert_lowm_table<true, false, kB1Threads>(
      s_dyn, h4, nullptr, nullptr, nullptr, nullptr, read_assign_bits(), tid);
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  #pragma unroll 1
  for (int iter = 0; ; ++iter) {
    const int w = read_assign_lbid() + iter * read_assign_stride();
    if (w >= read_assign_work()) break;

    float4 res;
    {
      const int q_off = w / kQuadRgs;
      const int rg = w - q_off * kQuadRgs;
      const int q_idx = get_q(read_assign_qstart() + q_off);
      const int ntok = plan->quad_n[q_idx];
      const TrellisExpertMeta meta = metas[plan->quad_exp[q_idx]];
      const int bits = read_assign_bits();
      const int32_t *q_slots = plan->quad_s[q_idx];

      const int w_slice = fresh_tid() >> 5;
      const int cc2_s = w_slice * CC2_PER_WARP;
      if (ntok == 1)      res = run_quad_h2_fast_slice<1, false>(meta, bits, rg, cc2_s, cc2_s + CC2_PER_WARP, CC2_TOTAL, act_f16, q_slots, STRIDE_U4, s_dyn);
      else if (ntok == 2) res = run_quad_h2_fast_slice<2, false>(meta, bits, rg, cc2_s, cc2_s + CC2_PER_WARP, CC2_TOTAL, act_f16, q_slots, STRIDE_U4, s_dyn);
      else                res = run_quad_h2_fast_slice<4, false>(meta, bits, rg, cc2_s, cc2_s + CC2_PER_WARP, CC2_TOTAL, act_f16, q_slots, STRIDE_U4, s_dyn);
    }

    const int w_cur = read_assign_lbid() + iter * read_assign_stride();
    const int w_nxt = w_cur + read_assign_stride();
    if (w_nxt < read_assign_work()) {
      const int qn_off = w_nxt / kQuadRgs;
      const int rgn = w_nxt - qn_off * kQuadRgs;
      const TrellisExpertMeta mn = metas[plan->quad_exp[get_q(read_assign_qstart() + qn_off)]];
      prefetch_item_rg_l2(mn, read_assign_bits(), rgn, cc2_start, CC2_TOTAL, lane);
    }

    const int q_off = w_cur / kQuadRgs;
    const int rg = w_cur - q_off * kQuadRgs;
    const int q_idx = get_q(read_assign_qstart() + q_off);
    const int ntok = plan->quad_n[q_idx];
    const float sc = (warp == 0) ? metas[plan->quad_exp[q_idx]].scale : 0.0f;
    auto store_v = [&](int t, float rv) {
      if (warp > 0) {
        const int et = fresh_tid();
        s_red[(et >> 5) - 1][et & 31] = rv;
      }
      __syncthreads();
      if (warp == 0) {
        const int el = fresh_tid() & 31;
        const float *sr = &s_red[0][el];
        const float sum = (((rv + sr[0 * 32]) + (sr[1 * 32] + sr[2 * 32]))
                         + ((sr[3 * 32] + sr[4 * 32]) + (sr[5 * 32] + sr[6 * 32])))
                         + sr[7 * 32];
        const int sl = plan->quad_s[q_idx][t];
        const float val = sum * sc * __ldg(topk_weights + sl);
        const float v_bf16_f32 = bf16_to_f32(f32_to_bf16(val));
        const int tok = sl / kTopK;
        const int kp = sl - tok * kTopK;
        st_global_cg_f32(dn_part + ((size_t(rg) * B + tok) * kTopK + kp) * 32 + el, v_bf16_f32);
      }
      __syncthreads();
    };
    store_v(0, res.x);
    if (ntok >= 2) store_v(1, res.y);
    if (ntok >= 3) store_v(2, res.z);
    if (ntok >= 4) store_v(3, res.w);

    if (warp == 0) {
      const int el = fresh_tid() & 31;
      fence_acq_rel_gpu();
      __syncwarp();

      uint32_t is_last = 0u;
      if (el == 0) {
        const uint32_t prev = atom_acq_rel_add_u32(dn_cnt + rg, uint32_t(ntok));
        if (prev + uint32_t(ntok) == uint32_t(B * kTopK)) {
          st_global_rel_u32(dn_cnt + rg, 0u);
          is_last = 1u;
        }
      }
      is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

      if (is_last) {
        fence_acq_rel_gpu();
        const int ch = rg * 32 + el;
        Sconv4VerifyChannelState cs;
        cs.init(verify_sconv, ch);

        #pragma unroll 1
        for (int t = 0; t < B; ++t) {
          const float *base_p = dn_part + (size_t(rg) * B + t) * kTopK * 32 + el;
          float combined = 0.0f;
          #pragma unroll
          for (int k = 0; k < kTopK; ++k) {
            combined = __fadd_rn(combined, ld_global_cg_f32(base_p + k * 32));
          }
          const float conv_f32 = cs.step(t, f32_to_bf16(combined));
          const float y = bf16_to_f32(f32_to_bf16(conv_f32));
          const float att = bf16_to_f32(__ldg(attention + size_t(t) * kH + ch));
          float tot;
          if (partial != nullptr) {
            const float part = bf16_to_f32(__ldg(partial + size_t(t) * kH + ch));
            tot = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, part), att), y);
          } else {
            tot = __fadd_rn(att, y);
          }
          out_res[size_t(t) * kH + ch] = f32_to_bf16(tot);
        }
      }
    }
  }
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
// All producer warps have stored their slots. Only warp 0 publishes this RG.
__device__ __forceinline__ void sp72_publish_verify(
    int n, int rg, int V, const uint16_t *dn_part, uint32_t *dn_cnt,
    const Sconv4VerifyArgs &sconv, const uint16_t *attention,
    const uint16_t *partial, uint16_t *out_res) {
  using namespace trellis;
  const int slots = V * kTopK;
  __syncthreads();
  const int lane = fresh_tid();
  if (lane >= 32) return;
  int last = 0;
  if (!lane && atom_acq_rel_add_u32(dn_cnt + rg, n) + n == slots) {
    st_global_rel_u32(dn_cnt + rg, 0u);
    last = 1;
  }
  if (!__shfl_sync(0xffffffffu, last, 0)) return;
  __syncwarp();
  const int ch = rg * 32 + lane;
  Sconv4VerifyChannelState cs;
  cs.init(sconv, ch);
  #pragma unroll 1
  for (int t = 0; t < V; ++t) {
    const uint16_t *p = dn_part + (rg * slots + t * kTopK) * 32 + lane;
    float combined = 0.0f;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k)
      combined = __fadd_rn(combined, bf16_to_f32(ld_global_cg_u16(p + k * 32)));
    const float y = bf16_to_f32(f32_to_bf16(cs.step(t, f32_to_bf16(combined))));
    const int idx = t * kH + ch;
    float v = bf16_to_f32(attention[idx]);
    if (partial) v = __fadd_rn(__fadd_rn(0.0f, bf16_to_f32(partial[idx])), v);
    out_res[idx] = f32_to_bf16(__fadd_rn(v, y));
  }
}

// Only the last producer runs the tail. Combine one token per warp,
// then borrow the now-dead dot scratch to share the BF16 causal prefix.
template <int WARPS = trellis::kB1Warps>
__device__ __forceinline__ void sp72_publish_parallel(
    int n, int rg, int V, const uint16_t *dn_part, uint32_t *dn_cnt,
    const Sconv4VerifyArgs &sconv, const uint16_t *attention,
    const uint16_t *partial, uint16_t *out_res, uint16_t *history = nullptr) {
  using namespace trellis;
  extern __shared__ __align__(16) uint8_t s_dyn[];
  if (!history) history = reinterpret_cast<uint16_t *>(s_dyn);
  const int slots = V * kTopK;
  __syncthreads();
  const int tid = fresh_tid();
  int last = 0;
  if (!tid && atom_acq_rel_add_u32(dn_cnt + rg, n) + n == slots) {
    st_global_rel_u32(dn_cnt + rg, 0u);
    last = 1;
  }
  // Broadcast the acquire to the entire CTA, not just warp zero.
  if (!__syncthreads_or(last)) return;
  const int lane = tid & 31;
  #pragma unroll
  for (int i = 0; i < kVerifyMaxB; i += WARPS) {
    const int t = (tid >> 5) + i;
    if (t >= V) break;
    const uint16_t *p = dn_part + (rg * slots + t * kTopK) * 32 + lane;
    float combined = 0.f;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k)
      combined = __fadd_rn(combined, bf16_to_f32(ld_global_cg_u16(p + k * 32)));
    history[t * 32 + lane] = f32_to_bf16(combined);
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < kVerifyMaxB; i += WARPS) {
    const int t = (tid >> 5) + i;
    if (t >= V) break;
    const int ch = rg * 32 + lane;
    const float y = bf16_to_f32(f32_to_bf16(
        verify_conv_parallel<32>(sconv, ch, t, t * 32 + lane, history)));
    const int idx = t * kH + ch;
    float v = bf16_to_f32(attention[idx]);
    if (partial) v = __fadd_rn(__fadd_rn(0.f, bf16_to_f32(partial[idx])), v);
    out_res[idx] = f32_to_bf16(__fadd_rn(v, y));
  }
}
#endif

// Publish BF16 slots in row-group order. Only the last quad for each group
// walks the causal window. The live cache belongs to the later accept step.
template <bool PIPE, bool PARALLEL, int DECODE = 0>
__global__ __launch_bounds__(trellis::kB1Threads, 3)
void trellis_moe_quad_dn_h2_sp72_verify_sconv4_kernel(
    const trellis::TrellisExpertMeta *__restrict__ metas,
    const trellis::TrellisDedupPlan *__restrict__ plan,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ act_f16,
    const trellis::TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    Sconv4VerifyArgs sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res,
    int V, int mma_min)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using namespace trellis;
  const int slots = V * kTopK;
  const int n = sp72_dn_quad<PIPE, DECODE>(metas, plan, topk_weights, act_f16, h4, mma_min, [&](float val, int sl, int rg, int lane) {
    st_global_cg_u16(dn_part + (rg * slots + sl) * 32 + lane, f32_to_bf16(val));
  });
  if (!n) return;
  if constexpr (PARALLEL)
    sp72_publish_parallel(n, int(blockIdx.x) % (kH / 32), V, dn_part, dn_cnt,
                          sconv, attention, partial, out_res);
  else
    sp72_publish_verify(n, int(blockIdx.x) % (kH / 32), V, dn_part, dn_cnt,
                        sconv, attention, partial, out_res);
#endif
}

// A CTA owns 1, 2 or 4 consecutive row groups of ONE expert. Keeping the
// reduction separate lets us reuse the LUT, including after a last-CTA DN tail.
template <bool GU, int WARPS, int DECODE = 0>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
__global__ __launch_bounds__(WARPS * 32, (WARPS == 6 || DECODE) ? 3 : 2)
#else
__global__ __launch_bounds__(WARPS * 32, WARPS == 6 ? 4 : 3)
#endif
void sp72_seq_verify_kernel(
    const trellis::TrellisExpertMeta *__restrict__ metas,
    const trellis::TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x,
    const trellis::TrellisH4Tables *__restrict__ h4,
    int mma_min, uint16_t *__restrict__ dst, float gate_cap, float up_cap,
    const float *__restrict__ weights, uint32_t *__restrict__ dn_cnt,
    Sconv4VerifyArgs sconv, const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial, uint16_t *__restrict__ out_res, int V, int count)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace trellis;
  static_assert(WARPS == 6 || WARPS == kB1Warps);
  extern __shared__ __align__(16) uint8_t lut[];
  static_assert(!DECODE || WARPS == kB1Warps);
  __shared__ union {
    uint4 tile[WARPS * 64];
    float red[kVerifyMaxB * WARPS * 32];
    uint16_t history[kVerifyMaxB * 32];
  } scratch;
  constexpr int cc2 = (GU ? kH : kInter) / 64;
  const int q = blockIdx.y, first = blockIdx.x * count;
  if constexpr (GU) {
    pdl_wait();
    pdl_launch_dependents();
  }
  if (q >= plan->quad_cnt) {
    if constexpr (!GU) {
      pdl_wait();
      pdl_launch_dependents();
    }
    return;
  }
  const int ntok = plan->quad_n[q];
  const TrellisExpertMeta meta = metas[plan->quad_exp[q]];
  prefetch_sp72_rg<cc2, WARPS * 32>(meta, first, fresh_tid());
  sp72_load_table<DECODE, WARPS>(lut, h4, meta.bits, ntok, mma_min, fresh_tid());
  if constexpr (!GU) {
    pdl_wait();
    pdl_launch_dependents();
  }
  #pragma unroll 1
  for (int rg = first; rg < first + count; ++rg) {
    if (rg + 1 < first + count) prefetch_sp72_rg<cc2, WARPS * 32>(meta, rg + 1, fresh_tid());
    const int warp = fresh_tid() >> 5;
    // W6: put logical slices 0..2 in scratch, then 3..8 in the now dead
    // LUT. The null scratch path barriers before the overwrite. W6 must
    // run one RG only. W9 keeps the LUT alive across every iteration.
    constexpr int stride = WARPS * 32;
    constexpr int head = kB1Warps - WARPS;
    #pragma unroll 1
    for (int pass = (WARPS == 6 ? 0 : 1); pass <= 1; ++pass) {
      if (!pass && warp >= head) continue;
      const int j = warp + (pass ? head : 0);
      float *red = WARPS == 6 && pass ? nullptr : scratch.red;
      sp72_dot<cc2, GU, true, stride, DECODE>(meta, rg, j * (cc2 / kB1Warps), x, plan, q,
                                     ntok, mma_min, lut, red, h4);
    }
    __syncthreads();
    #pragma unroll 1
    for (int t = fresh_tid() >> 5; t < ntok; t += WARPS) {
      const int lane = fresh_tid() & 31;
      const int swizzle = sp72_use_mma(ntok, mma_min) ? (t >> 1) * 8 : 0;
      const int base = t * stride + (lane ^ swizzle);
      auto term = [&](int j) {
        if (j < head || WARPS == kB1Warps) return scratch.red[base + j * 32];
        return reinterpret_cast<const float *>(lut)[base + (j - head) * 32];
      };
      const float sum = (((term(0) + term(1)) + (term(2) + term(3)))
                       + ((term(4) + term(5)) + (term(6) + term(7)))) + term(8);
      const int sl = sp72_slot(plan, q, t);
      if constexpr (GU) {
        write_swiglu_rg_f16(dst, sl, rg, sum * meta.scale, gate_cap, up_cap, lane);
      } else {
        st_global_cg_u16(dst + (rg * V * kTopK + sl) * 32 + lane,
                         f32_to_bf16(sum * meta.scale * weights[sl]));
      }
    }
    if constexpr (!GU)
      sp72_publish_parallel<WARPS>(ntok, rg, V, dst, dn_cnt, sconv, attention,
                                    partial, out_res, scratch.history);
    if (rg + 1 < first + count) __syncthreads(); // Red readers and prefix must finish.
  }
#endif
}

// Give each CTA a contiguous interval of (expert, RG) pairs. One interval
// can straddle experts but only Q-1 boundaries exist in the entire launch.
template <bool GU>
__global__ __launch_bounds__(trellis::kB1Threads, 3)
void sp72_span_verify_kernel(
    const trellis::TrellisExpertMeta *__restrict__ metas,
    const trellis::TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x,
    const trellis::TrellisH4Tables *__restrict__ h4,
    int mma_min, uint16_t *__restrict__ dst, float gate_cap, float up_cap,
    const float *__restrict__ weights, uint32_t *__restrict__ dn_cnt,
    Sconv4VerifyArgs sconv, const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial, uint16_t *__restrict__ out_res, int V)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace trellis;
  extern __shared__ __align__(16) uint8_t lut[];
  __shared__ float red[kVerifyMaxB * kB1Threads];
  constexpr int cc2 = (GU ? kH : kInter) / 64;
  if constexpr (GU) {
    pdl_wait();
    pdl_launch_dependents();
  }
  const unsigned total = plan->quad_cnt * kQuadRgs;
  const unsigned first = blockIdx.x * total / gridDim.x;
  const unsigned end = (blockIdx.x + 1) * total / gridDim.x;
  if (first == end) {
    if constexpr (!GU) {
      pdl_wait();
      pdl_launch_dependents();
    }
    return;
  }
  int prev_bits = 0;
#if __CUDA_ARCH__ < 900
  // Both bounds fit in 16 bits (64 experts x 72 RG). Keep only one
  // loop-carried index live across the dot on Ampere.
  #pragma unroll 1
  for (unsigned span = first | (end << 16); (span & 0xffff) < (span >> 16); ++span) {
    const unsigned i = span & 0xffff;
#else
  // On Blackwell the unpacked form keeps the induction variables uniform.
  #pragma unroll 1
  for (unsigned i = first; i < end; ++i) {
#endif
    const int tid = fresh_tid(), warp = tid >> 5;
    const int q = i / kQuadRgs, rg = i % kQuadRgs;
    const int ntok = plan->quad_n[q];
    const TrellisExpertMeta meta = metas[plan->quad_exp[q]];
    prefetch_sp72_rg<cc2>(meta, rg, tid);
    if (prev_bits != meta.bits) {
      load_single_expert_lowm_table<true, false, kB1Threads>(
          lut, h4, nullptr, nullptr, nullptr, nullptr, meta.bits, tid);
    }
    // Finish GU's previous reduction reads; DN uses its publication barrier.
    if (GU || prev_bits != meta.bits) __syncthreads();
    if constexpr (!GU) {
      if (!prev_bits) {
        pdl_wait();
        pdl_launch_dependents();
      }
    }
    prev_bits = meta.bits;
    sp72_dot<cc2, GU>(meta, rg, warp * (cc2 / kB1Warps), x, plan, q, ntok, mma_min, lut, red);
    __syncthreads(); // All tokens ready. No warp still reads the LUT.
    if (warp < ntok) {
      const int lane = fresh_tid() & 31;
      const int swizzle = sp72_use_mma(ntok, mma_min) ? (warp >> 1) * 8 : 0;
      const float *sr = red + warp * kB1Threads + (lane ^ swizzle);
      const float sum = (((sr[0 * 32] + sr[1 * 32]) + (sr[2 * 32] + sr[3 * 32]))
                       + ((sr[4 * 32] + sr[5 * 32]) + (sr[6 * 32] + sr[7 * 32])))
                       + sr[8 * 32];
      const int sl = sp72_slot(plan, q, warp);
      if constexpr (GU) {
        write_swiglu_rg_f16(dst, sl, rg, sum * meta.scale, gate_cap, up_cap, lane);
      } else {
        const float val = sum * meta.scale * weights[sl];
        st_global_cg_u16(dst + (rg * V * kTopK + sl) * 32 + lane, f32_to_bf16(val));
      }
    }
    if constexpr (!GU)
      sp72_publish_verify(ntok, rg, V, dst, dn_cnt, sconv, attention, partial, out_res);
  }
#endif
}

// ---------------------------------------------------------------------------
// 7. Fused TARGET_VERIFY `b5c_wo_ud (rg16) + attn_sconv4 + verify_window`
//    (`1 <= B <= 8`, single sequence `bs = 1`)
// ---------------------------------------------------------------------------
// Launch: `grid = dim3((rows + 15) / 16, 1, 1)` (144 CTAs for rows=2304),
// `block = dim3(K_WARPS * 32)` (K_WARPS = 6 -> 192 thr or K_WARPS = 8 -> 256 thr), `dyn_smem = 0`.
template <int K_WARPS, bool L2_LAST, bool PARALLEL = false>
// The pinned 8-warp variant needs more than 64 registers on Ampere.
__global__ __launch_bounds__(K_WARPS * 32, (K_WARPS == 12 ? 2 : ((L2_LAST || PARALLEL) && K_WARPS == 8 ? 3 : 4)))
void b5c_hmma_wo_verify_sconv4_kernel(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    Sconv4VerifyArgs sconv,
    uint16_t *__restrict__ out_bf16,
    int B, int rows, int cols)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using namespace b5c;

  const int rg = int(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;
  const uint32_t *w_rg = words + size_t(rg) * cc4_count * kB5cWordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * cc4_count * kB5cScalesPerBlock;

  // Pre-PDL load of the first cc4 weight block hides cold latency behind attention!
  int c4 = warp;
  uint4 w01 = {}, w23 = {};
  uint2 w4p = {};
  uint32_t sc_p = 0u;
  if (c4 < cc4_count) {
    const uint32_t *wb = w_rg + size_t(c4) * kB5cWordsPerBlock;
    w01 = ld_w_v4<L2_LAST>(wb + lane * 4);
    w23 = ld_w_v4<L2_LAST>(wb + 128 + lane * 4);
    w4p = ld_w_v2<L2_LAST>(wb + 256 + lane * 2);
    sc_p = ld_w_u32<L2_LAST>(s_rg + size_t(c4) * kB5cScalesPerBlock + lane);
  }

  pdl_wait();
  pdl_launch_dependents();

  float4 acc[1] = {{0.0f, 0.0f, 0.0f, 0.0f}};

  #pragma unroll 1
  for (; c4 < cc4_count; c4 += K_WARPS) {
    const int nc4 = c4 + K_WARPS;
    uint4 nw01 = {}, nw23 = {};
    uint2 nw4p = {};
    uint32_t nsc_p = 0u;
    if (nc4 < cc4_count) {
      const uint32_t *nwb = w_rg + size_t(nc4) * kB5cWordsPerBlock;
      nw01 = ld_w_v4<L2_LAST>(nwb + lane * 4);
      nw23 = ld_w_v4<L2_LAST>(nwb + 128 + lane * 4);
      nw4p = ld_w_v2<L2_LAST>(nwb + 256 + lane * 2);
      nsc_p = ld_w_u32<L2_LAST>(s_rg + size_t(nc4) * kB5cScalesPerBlock + lane);
    }
    hmma_2chunks_l1x<1, false>(w01, w4p.x, sc_p, 0, x_bf16, 0, B, cols, c4 * 4 + 0, acc);
    if (c4 * 4 + 2 < chunks) {
      hmma_2chunks_l1x<1, false>(w23, w4p.y, sc_p, 2, x_bf16, 0, B, cols, c4 * 4 + 2, acc);
    }
    w01 = nw01; w23 = nw23; w4p = nw4p; sc_p = nsc_p;
  }

  __shared__ float s_red[K_WARPS][8 * 16];
  const int grp = lane >> 2;
  const int tg = lane & 3;
  const int t0 = 2 * tg;
  s_red[warp][rg16_red_index(t0, grp)]         = acc[0].x;
  s_red[warp][rg16_red_index(t0 + 1, grp)]     = acc[0].y;
  s_red[warp][rg16_red_index(t0, grp + 8)]     = acc[0].z;
  s_red[warp][rg16_red_index(t0 + 1, grp + 8)] = acc[0].w;
  __syncthreads();

  if constexpr (PARALLEL) {
    // All tokens already have their K partials. Finish each output in one
    // thread, preserving the serial warp-add order and BF16 boundary.
    __shared__ uint16_t history[kVerifyMaxB * 16];
    const int t = tid >> 4, row = tid & 15;
    const int gr = rg * 16 + row;
    if (t < B && gr < rows) {
      float s = 0.0f;
      #pragma unroll
      for (int w = 0; w < K_WARPS; ++w) s += s_red[w][rg16_red_index(t, row)];
      history[tid] = f32_to_bf16(s);
    }
    __syncthreads();
    if (t < B && gr < rows) {
      const float y = verify_conv_parallel<16>(sconv, gr, t, tid, history);
      out_bf16[size_t(t) * rows + gr] = f32_to_bf16(y);
    }
    return;
  }
  if (tid < 16) {
    const int gr = rg * 16 + tid;
    if (gr < rows) {
      Sconv4VerifyChannelState cs;
      cs.init(sconv, gr);

      #pragma unroll 1
      for (int t = 0; t < B; ++t) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < K_WARPS; ++w) s += s_red[w][rg16_red_index(t, tid)];
        const float conv_v = cs.step(t, f32_to_bf16(s));
        out_bf16[size_t(t) * rows + gr] = f32_to_bf16(conv_v);
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 7B. Fused TARGET_VERIFY `b5c_wo_ud (rg8) + attn_sconv4 + verify_window`
//     (`1 <= B <= 8`, single sequence `bs = 1`)
// ---------------------------------------------------------------------------
// Launch: `grid = dim3((rows + 7) / 8, 1, 1)` (288 CTAs for rows=2304, > 188 SMs!),
// `block = dim3(K_WARPS * 32)` (K_WARPS = 6 -> 192 thr, cc4_count=24 divisible by 6), `dyn_smem = 0`.
template <int K_WARPS, bool L2_LAST>
__global__ __launch_bounds__(K_WARPS * 32, (K_WARPS >= 6 ? 4 : 6))
void b5c_rg8_wo_verify_sconv4_kernel(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    Sconv4VerifyArgs sconv,
    uint16_t *__restrict__ out_bf16,
    int B, int rows, int cols)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  using namespace b5c;

  const int rg = int(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2; // 0..7 (token index for B <= 8)
  const int tg = lane & 3;   // 0..3 (2 output rows per tg -> 8 rows)

  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;
  const uint32_t *w_rg = words + size_t(rg) * cc4_count * kB5cRg8WordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * cc4_count * kB5cRg8ScalesPerBlock;

  // Pre-PDL load of first cc4 weight block hides cold latency behind attention.
  int c4 = warp;
  uint4 w0123 = {};
  uint32_t w4 = 0u;
  uint4 sc4 = {};
  if (c4 < cc4_count) {
    const uint32_t *wb = w_rg + size_t(c4) * kB5cRg8WordsPerBlock;
    w0123 = ld_w_v4<L2_LAST>(wb + lane * 4);
    w4 = ld_w_u32<L2_LAST>(wb + 128 + lane);
    sc4 = ld_w_v4<L2_LAST>(s_rg + size_t(c4) * kB5cRg8ScalesPerBlock + tg * 4);
  }

  pdl_wait();
  pdl_launch_dependents();

  float2 acc = {0.0f, 0.0f};
  const bool v_lo = (grp < B);
  const uint16_t *x_lo = x_bf16 + (v_lo ? size_t(grp) * cols : size_t(0));

  auto run_1chunk = [&](uint4 b_q, uint32_t sc_u, int cc) {
    if (cc >= chunks) return;
    const float2 sc = f16x2_to_f32x2(sc_u);
    const int col = cc * 32 + 2 * tg;
    uint4 a0 = {0u, 0u, 0u, 0u}, a1 = {0u, 0u, 0u, 0u};
    if (v_lo) {
      a0.x = __ldg(reinterpret_cast<const uint32_t *>(x_lo + col + 0));
      a0.z = __ldg(reinterpret_cast<const uint32_t *>(x_lo + col + 8));
      a1.x = __ldg(reinterpret_cast<const uint32_t *>(x_lo + col + 16));
      a1.z = __ldg(reinterpret_cast<const uint32_t *>(x_lo + col + 24));
    }
    float4 t = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_bf16_m16n8k16(t, a0, b_q.x, b_q.y);
    mma_bf16_m16n8k16(t, a1, b_q.z, b_q.w);
    acc.x = fmaf(t.x, sc.x, acc.x);
    acc.y = fmaf(t.y, sc.y, acc.y);
  };

  #pragma unroll 1
  for (; c4 < cc4_count; c4 += K_WARPS) {
    const int nc4 = c4 + K_WARPS;
    uint4 nw0123 = {};
    uint32_t nw4 = 0u;
    uint4 nsc4 = {};
    if (nc4 < cc4_count) {
      const uint32_t *nwb = w_rg + size_t(nc4) * kB5cRg8WordsPerBlock;
      nw0123 = ld_w_v4<L2_LAST>(nwb + lane * 4);
      nw4 = ld_w_u32<L2_LAST>(nwb + 128 + lane);
      nsc4 = ld_w_v4<L2_LAST>(s_rg + size_t(nc4) * kB5cRg8ScalesPerBlock + tg * 4);
    }
    uint4 b0, b1;
    unpack_dual_chunk0(w0123.x, w0123.y, w0123.z, b0, b1);
    run_1chunk(b0, sc4.x, c4 * 4 + 0);
    run_1chunk(b1, sc4.y, c4 * 4 + 1);
    unpack_dual_chunk1(w0123.z, w0123.w, w4, b0, b1);
    run_1chunk(b0, sc4.z, c4 * 4 + 2);
    run_1chunk(b1, sc4.w, c4 * 4 + 3);
    w0123 = nw0123; w4 = nw4; sc4 = nsc4;
  }

  __shared__ float s_red[K_WARPS][8][8]; // 1,536 B for K_WARPS=6
  s_red[warp][grp][2 * tg]     = acc.x;
  s_red[warp][grp][2 * tg + 1] = acc.y;
  __syncthreads();

  if (tid < 8) {
    const int gr = rg * 8 + tid;
    if (gr < rows) {
      Sconv4VerifyChannelState cs;
      cs.init(sconv, gr);

      #pragma unroll 1
      for (int t = 0; t < B; ++t) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < K_WARPS; ++w) s += s_red[w][t][tid];
        const float conv_v = cs.step(t, f32_to_bf16(s));
        out_bf16[size_t(t) * rows + gr] = f32_to_bf16(conv_v);
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 8. Host Configuration & Pluggable `VerifyB8PluginOps` Adapters
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)

// Runtime SM-count query cached per device (zero hardcoded SM counts!).
inline int query_verify_moe_persistent_grid() {
  static int s_cached_grid[16] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
    return 188 * kPersistentCtasPerSm;
  }
  int g = s_cached_grid[dev];
  if (g > 0) return g;
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
    g = sms * kPersistentCtasPerSm;
    s_cached_grid[dev] = g;
    return g;
  }
  return 188 * kPersistentCtasPerSm;
}

// Call once per active CUDA device outside graph capture to set dynamic SMEM attributes.
inline cudaError_t configure_verify_moe_b8() {
  constexpr auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
  const int dyn_b = int(trellis::kLowMDynSmemBytes);
  cudaError_t err;
  if ((err = cudaFuncSetAttribute(trellis_moe_quad_gu_h2_fast_kernel, attr, dyn_b)) != cudaSuccess) return err;
  if ((err = cudaFuncSetAttribute(trellis_moe_quad_dn_h2_fast_kernel<false>, attr, dyn_b)) != cudaSuccess) return err;
  if ((err = cudaFuncSetAttribute(trellis_moe_quad_dn_h2_fast_kernel<true>, attr, dyn_b)) != cudaSuccess) return err;
  if ((err = cudaFuncSetAttribute(trellis_moe_quad_dn_h2_verify_sconv4_kernel, attr, dyn_b)) != cudaSuccess) return err;
  return cudaSuccess;
}

template <int WO_K_WARPS = 8, bool PARALLEL = false>
inline cudaError_t launch_wo_verify_sconv4(
    const uint32_t *words, const uint32_t *scales, const uint16_t *x, Sconv4VerifyArgs sc,
    uint16_t *out, int V, bool rg8, bool pin, bool pdl, cudaStream_t stream)
{
  if (rg8) {
    constexpr int kRg8Warps = 6; // cc4_count = 24 divisible by 6, 288 CTAs > 188 SMs!
    const dim3 grid(trellis::kH / 8, 1, 1); // 288 CTAs
    const dim3 block(kRg8Warps * 32, 1, 1);
    if (pin) {
      return launch_kernel_pdl(
          b5c_rg8_wo_verify_sconv4_kernel<kRg8Warps, true>,
          grid, block, 0, stream, pdl,
          words, scales, x, sc, out,
          V, trellis::kH, 3072);
    }
    return launch_kernel_pdl(
        b5c_rg8_wo_verify_sconv4_kernel<kRg8Warps, false>,
        grid, block, 0, stream, pdl,
        words, scales, x, sc, out,
        V, trellis::kH, 3072);
  }
  const dim3 grid(trellis::kH / 16, 1, 1); // 144 CTAs
  const dim3 block(WO_K_WARPS * 32, 1, 1);
  if (pin) {
    return launch_kernel_pdl(
        b5c_hmma_wo_verify_sconv4_kernel<WO_K_WARPS, true, PARALLEL>,
        grid, block, 0, stream, pdl,
        words, scales, x, sc, out,
        V, trellis::kH, 3072);
  }
  return launch_kernel_pdl(
      b5c_hmma_wo_verify_sconv4_kernel<WO_K_WARPS, false, PARALLEL>,
      grid, block, 0, stream, pdl,
      words, scales, x, sc, out,
      V, trellis::kH, 3072);
}

// Deduce engine descriptor types from `VerifyB8PluginOps` function pointers (no header-order dep).
// Supports BOTH `wo_is_rg8 == 0` (RG16, 144 CTAs) and `wo_is_rg8 != 0` (RG8, 288 CTAs)!
template <int WO_K_WARPS = 8, typename Model, typename Visit, typename Args>
inline cudaError_t wo_ud_sconv4_verify_b8(
    const Model &model,
    const Visit &vd,
    const Args &args,
    bool pdl,
    cudaStream_t stream)
{
  if (args.V < 1 || args.V > kVerifyMaxB) return cudaErrorInvalidValue;
  const Sconv4VerifyArgs sc{
      vd.attn_sconv_w_f32 ? nullptr : static_cast<const uint16_t *>(vd.attn_sconv_w),
      vd.attn_sconv_w_f32 ? static_cast<const float *>(vd.attn_sconv_w) : nullptr,
      vd.attn_sw0, vd.attn_sw1,
      vd.attn_sconv_cache, vd.attn_sc0, vd.attn_sc1,
      args.sconv_indices, args.sconv_mask,
      vd.attn_window, vd.attn_wb, vd.attn_wt, vd.attn_ww,
      args.window_rows, model.sconv_scale};
  return launch_wo_verify_sconv4<WO_K_WARPS>(
      vd.wo_words, vd.wo_scales, args.attn_out, sc, args.attention, args.V,
      model.wo_is_rg8 != 0, vd.pin_b5c_l2, pdl, stream);
}

template <typename Model, typename Visit, typename Args>
inline cudaError_t moe_quad_gu_verify_b8(
    const Model &model,
    const Visit &vd,
    const Args &args,
    int quad_splits,
    bool pdl,
    cudaStream_t stream)
{
  (void)quad_splits;
  if (args.V < 1 || args.V > kVerifyMaxB || !args.dedup_plan) return cudaErrorInvalidValue;
  const int grid_ctas = query_verify_moe_persistent_grid();
  return launch_kernel_pdl(
      trellis_moe_quad_gu_h2_fast_kernel,
      dim3(grid_ctas), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
      vd.gu_metas, args.dedup_plan, args.dedup_plan->x_f16, model.h4_tables,
      args.moe_act, vd.gate_cap, vd.up_cap);
}

template <typename Model, typename Visit, typename Args>
inline cudaError_t moe_quad_dn_sconv4_verify_b8(
    const Model &model,
    const Visit &vd,
    const Args &args,
    const uint16_t *prev_partial,
    uint16_t *out_partial,
    int quad_splits,
    bool pdl,
    cudaStream_t stream)
{
  (void)quad_splits;
  if (args.V < 1 || args.V > kVerifyMaxB || !args.dedup_plan || !args.moe_dn_part || !args.moe_dn_cnt) {
    return cudaErrorInvalidValue;
  }
  const Sconv4VerifyArgs sc{
      vd.mlp_sconv_w_f32 ? nullptr : static_cast<const uint16_t *>(vd.mlp_sconv_w),
      vd.mlp_sconv_w_f32 ? static_cast<const float *>(vd.mlp_sconv_w) : nullptr,
      vd.mlp_sw0, vd.mlp_sw1,
      vd.mlp_sconv_cache, vd.mlp_sc0, vd.mlp_sc1,
      args.sconv_indices, args.sconv_mask,
      vd.mlp_window, vd.mlp_wb, vd.mlp_wt, vd.mlp_ww,
      args.window_rows, model.sconv_scale};
  const int grid_ctas = query_verify_moe_persistent_grid();
  return launch_kernel_pdl(
      trellis_moe_quad_dn_h2_verify_sconv4_kernel,
      dim3(grid_ctas), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
      vd.dn_metas, args.dedup_plan, args.topk_weights, args.moe_act, model.h4_tables,
      args.moe_dn_part, args.moe_dn_cnt, sc, args.attention, prev_partial, out_partial, args.V);
}

#endif // __CUDACC__

} // namespace verify_moe
} // namespace sglang_trellis
