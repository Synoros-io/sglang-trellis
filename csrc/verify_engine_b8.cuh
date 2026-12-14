// SPDX-License-Identifier: FSL-1.1-ALv2
// Copyright 2026 Synoros
//
// Full 48-Visit C++/CUDA TARGET_VERIFY (`bs=1, V in 1..8`) Orchestrator for Inkling-2-Mini on SM120.
// Replaces SGLang's 1,140-launch Python loop with ~339 CUDA launches/step (with Lane 1 fused
// norm/ctrl & verify-sconv plugins) or ~531 self-contained launches/step (built-in fallbacks),
// 100% CUDA-Graph capturable and zero Python/PyTorch inside the 48 visits.
//
// Architecture:
//   - No 564-CTA global spin-barriers: every visit runs clean, PDL-pipelined per-visit kernels.
//   - Uses precomputed hazard-free `h_slots[0..7]` `[V, 2304]` schedule (prelude 0..5, 3x looped
//     core 6..17 with 2-block LoopMessageBank between passes, coda 18..23).
//   - Captures DSPARK auxiliary hidden states into packed `[V, num_captures * 2304]` BF16 at any
//     configured `capture_visits` (e.g. `[5, 23, 41, 48]`), matching `inkling2.py` exactly:
//     visits `< num_visits` capture `state.partial` BEFORE the visit; `visit == num_visits` (48)
//     captures the POST-final-norm `hidden` state — both fused with zero extra launches.
//   - Pluggable `VerifyB8PluginOps` table lets Lane 1 drop in fused `verify_norm_ctrl.cuh` and
//     `trellis_moe_verify_sconv.cuh` kernels without touching this file, while built-in zero-spill
//     fallback kernels keep the engine self-contained and immediately runnable.

#pragma once

#include "trellis_common.cuh"
#include "b5c_kernels.cuh"
#include "trellis_moe_kernels.cuh"
#include "swa_verify_fused.cuh"
#include "tq_verify_fused.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace sglang_trellis {
namespace verify_b8 {

constexpr int kVerifyD = 2304;
constexpr float kVerifyInvD = 1.0f / float(kVerifyD);
constexpr int kVerifyMaxV = 8;
constexpr int kVerifyVisits = 48;
constexpr int kVerifyHiddenSlots = 8;
constexpr int kVerifyMaxCaptures = 8;
constexpr int kVerifyRank = 64;
constexpr int kVerifyExperts = 128;
constexpr int kVerifyTopK = 8;
constexpr int kVerifyAttnDim = 3072;
constexpr int kVerifyKvqrB5cRg16 = 536;
constexpr int kVerifyKvqrSinkRows = 24;
constexpr int kVerifyKvqrTotalRows = kVerifyKvqrB5cRg16 * 16 + kVerifyKvqrSinkRows; // 8600
constexpr int kVerifyBlock = 256;
constexpr int kVerifyWarps = 8;
constexpr int kVerifyElems = kVerifyD / kVerifyBlock; // 9 exact

// ---------------------------------------------------------------------------
// 1. Static Model / Visit Descriptors & Per-Step Runtime Arguments
// ---------------------------------------------------------------------------
// Every pointer in `VerifyB8VisitDesc` and `VerifyB8ModelDesc` is stable across
// CUDA Graph captures for a given `(model, kv_pool, sconv_verify_window_pool)`.
struct VerifyB8VisitDesc {
  uint8_t is_local;           // 1 = local SWA, 0 = global TQ
  uint8_t has_msg;            // 1 = loop core pass 1/2 (messages != None)
  uint8_t attn_n_stack;       // 0..4
  uint8_t attn_blk_idx[4];    // indices into h_slots[0..7]
  uint8_t attn_partial_idx;   // index into h_slots[0..7]
  uint8_t msg_prev_idx[2];    // indices into h_slots[0..7] (valid when has_msg)
  uint8_t mlp_is_boundary;    // 1 if layer_id % n_layers_per_attn_res_block == 0
  uint8_t mlp_n_stack;        // 1..4
  uint8_t mlp_blk_idx[4];     // indices into h_slots[0..7]
  uint8_t out_partial_idx;    // destination slot into h_slots[0..7]
  uint8_t pin_b5c_l2;         // 1 if core layer pinned in L2 (L2::evict_last on kvqr & wo_ud)
  uint8_t manage_pk;          // 1 on global visit 0, else 0
  uint8_t kv_sconv_w_f32;     // 1 if k/v_sconv weight is FP32 else BF16
  uint8_t qr_scale_f32;       // 1 if q_scale/r_scale is FP32 else BF16
  uint8_t attn_sconv_w_f32;   // 1 if attn_sconv weight is FP32 else BF16
  uint8_t mlp_sconv_w_f32;    // 1 if mlp_sconv weight is FP32 else BF16
  uint8_t _pad[2];

  // Pre-Attn & Pre-MLP queries, norms, and loop controllers:
  const float *attn_q;        // [1 or 3, 2304] FP32 (nullptr on visit 0)
  const float *mlp_q;         // [2304] FP32
  const float *cross_q;       // [4, 2304] FP32 (nullptr when !has_msg)
  const uint16_t *attn_norm_w;// [1 or 3, 2304] BF16
  const uint16_t *mlp_norm_w; // [2304] BF16
  const uint16_t *ctrl_down;  // [4, 64, 4608] BF16 (nullptr when !has_msg)
  const uint16_t *ctrl_gain;  // [4, 2304, 64] BF16
  const uint16_t *ctrl_forget;// [4, 2304, 64] BF16
  float attn_norm_eps;
  float mlp_norm_eps;

  // KVQR (b5c [rg16, cc4] + BF16 sink):
  const uint32_t *kvqr_words;
  const uint32_t *kvqr_scales;
  const uint16_t *kvqr_sink_w;

  // Attention weights, read-only sconv caches, and verify intermediate windows:
  const void *k_sconv_w;      // [1024, 4] (local) or [4, 1024] (global)
  const void *v_sconv_w;
  int64_t kv_sw0, kv_sw1;
  const uint16_t *k_sconv_cache;
  const uint16_t *v_sconv_cache;
  int64_t kv_sc0, kv_sc1;
  uint16_t *k_window;         // [num_win_rows, max_V, 3, 1024] BF16 (nullable)
  uint16_t *v_window;         // [num_win_rows, max_V, 3, 1024] BF16 (nullable)
  int64_t k_swb, k_swt, k_sww;
  int64_t v_swb, v_swt, v_sww;

  const uint16_t *k_wproj;    // [32, 2304] BF16 (global only)
  const uint16_t *v_wproj;    // [32, 2304] BF16
  const void *q_scale;        // [24, 128]
  const void *r_scale;        // [24, 16]
  const uint16_t *rel_proj_T; // [1024, 16] BF16
  uint16_t *swa_k_cache;      // local only
  uint16_t *swa_v_cache;      // local only
  const float *tq_signs;      // [128] FP32 (global only)
  uint32_t *tq_words;         // global only
  uint32_t *tq_scales;        // global only
  uint16_t *pk_k_rot;         // global only
  uint16_t *pk_v_rot;         // global only

  // wo_ud (b5c RG16 or RG8) + attn_sconv4 verify window:
  const uint32_t *wo_words;
  const uint32_t *wo_scales;
  const void *attn_sconv_w;
  int64_t attn_sw0, attn_sw1;
  const uint16_t *attn_sconv_cache;
  int64_t attn_sc0, attn_sc1;
  uint16_t *attn_window;      // [num_win_rows, max_V, 3, 2304] BF16 (nullable)
  int64_t attn_wb, attn_wt, attn_ww;

  // Router + Trellis MoE + mlp_sconv4 verify window:
  const uint16_t *gate_w;     // [128, 2304] BF16
  const float *gate_bias;     // [128] FP32 (nullable)
  float route_scale;
  float gate_cap;
  float up_cap;
  const trellis::TrellisExpertMeta *gu_metas;
  const trellis::TrellisExpertMeta *dn_metas;
  const void *mlp_sconv_w;
  int64_t mlp_sw0, mlp_sw1;
  const uint16_t *mlp_sconv_cache;
  int64_t mlp_sc0, mlp_sc1;
  uint16_t *mlp_window;       // [num_win_rows, max_V, 3, 2304] BF16 (nullable)
  int64_t mlp_wb, mlp_wt, mlp_ww;
};

struct VerifyB8ModelDesc {
  const uint16_t *embed_w;      // [padded_vocab, 2304] BF16
  const uint16_t *embed_norm_w; // [2304] BF16
  float embed_norm_eps;
  float _pad_emb;
  const float *final_out_q;     // [2304] FP32
  const uint16_t *final_norm_w; // [2304] BF16
  float final_norm_eps;
  uint8_t final_n_stack;        // 0..4
  uint8_t final_blk_idx[4];
  uint8_t final_partial_idx;
  uint8_t wo_is_rg8;            // 1 if wo_ud uses RG8 layout, 0 if RG16 (default)
  uint8_t _pad_fin[1];

  // Optional b5c lm_head (run at end of step when out_logits_f32 or out_logits_bf16 != nullptr):
  const uint32_t *lm_head_words;
  const uint32_t *lm_head_scales;
  int lm_head_padded_vocab;     // padded row count (multiple of 16)
  int lm_head_vocab_size;       // unpadded vocab_size (columns >= this masked to -inf)
  float lm_head_softcap;        // <= 0 disables softcap
  int num_captures;             // 0..kVerifyMaxCaptures (e.g. 4 for DSPARK [5, 23, 41, 48])
  int capture_visits[kVerifyMaxCaptures]; // sorted visit indices; `num_visits` = post-final-norm

  // Trellis MoE tables:
  const trellis::TrellisH4Tables *h4_tables;
  const float *tbl2_f32;
  const float *tbl3_f32;
  const float *tbl4_f32;
  const float *tbl5_f32;

  // Shared lock-free TurboQuant prefix-keep allocator:
  int32_t *loc_to_pk;
  uint32_t *pk_bitmap;
  uint32_t *pk_hint;
  int pk_cap;

  // Global attention & sconv constants:
  float softmax_scale;
  float qk_threshold;
  float rel_threshold;
  float clip_eps;
  float v_norm_eps;
  float attn_res_eps;
  float sconv_scale;            // (4 + 1)^(-0.5)
  float tau_floor_rcp;          // 1.0f / 8192.0f (<= 0 disables log scaling)
  float tau_alpha;              // 0.1f
  int window_size;              // config.sliding_window_size - 1 (1023)
  int num_visits;               // 48

  VerifyB8VisitDesc visits[kVerifyVisits];
};

struct VerifyB8RuntimeArgs {
  // Per-step dynamic SGLang input/cache metadata pointers:
  const void *input_ids;          // [V] int32 or int64 (nullable if input_embeds != nullptr)
  const uint16_t *input_embeds;   // [V, 2304] BF16 (optional alternative to input_ids)
  const int64_t *positions;       // [V] logical token positions
  const int32_t *seq_lens;        // [1] total seq_len INCLUDING the V verify tokens
  const int32_t *swa_page_table;  // [1, swa_page_table_stride]
  const void *swa_write_locs;     // [V] int32 or int64 physical SWA slots
  const int32_t *tq_req_to_token; // [max_reqs, tq_req_stride]
  const int32_t *tq_req_idx;      // [1] req_pool_index for seq 0
  const int64_t *tq_out_cache_loc;// [V] physical TQ slots
  const int64_t *sconv_indices;   // [1] safe_idx for seq 0
  const uint8_t *sconv_mask;      // [1] cache_mask for seq 0
  const int32_t *window_rows;     // [1] verify scratch row index (nullable -> row 0)

  // Preallocated GPU scratch buffers (sized for V <= 8):
  uint16_t *h_slots;              // [8, V, 2304] BF16
  uint16_t *x_qkv;                // [3, V, 2304] BF16 (0=Q/local, 1=K, 2=V)
  uint16_t *projected;            // [V, 8600] BF16
  uint16_t *attn_out;             // [V, 3072] BF16
  uint16_t *wo_raw;               // [V, 2304] BF16 (used when wo_ud+sconv not fused)
  uint16_t *attention;            // [V, 2304] BF16
  uint16_t *mlp_in;               // [V, 2304] BF16
  float *mlp_msg_f32;             // [V, 2304] FP32 (cross-pass MLP message)
  void *ctrl_workspace;           // optional extra scratch for Lane 1 norm/ctrl plugin
  float *gate_logits;             // [V, 128] FP32
  uint32_t *gate_cnt;             // [V] uint32 (zeroed, self-resetting)
  float *topk_weights;            // [V, 8] FP32
  int32_t *topk_ids;              // [V, 8] int32
  trellis::TrellisDedupPlan *dedup_plan; // 1 TrellisDedupPlan struct on GPU
  uint16_t *moe_act;              // [V * 8, 1152] FP16 (for quad_h2 / b1_h2)
  uint16_t *moe_routed;           // [V * 8, 2304] BF16 (used when DN+sconv not fused)
  float *moe_dn_part;             // [V * 72 * 8 * 32] FP32 (used by fused DN+sconv plugin)
  uint32_t *moe_dn_cnt;           // [V * 72] uint32 (zeroed, self-resetting, for fused DN+sconv)
  float *attn_part_o;             // [max_splits * V * 24 * 128] FP32
  float *attn_part_m;             // [max_splits * V * 24] FP32
  float *attn_part_l;             // [max_splits * V * 24] FP32
  uint32_t *attn_split_cnt;       // [8] uint32 (zeroed, self-resetting)

  // Outputs:
  uint16_t *out_hidden;           // [V, 2304] BF16 (post-final-norm hidden states)
  uint16_t *out_aux_hidden;       // [V, num_captures * 2304] BF16 (nullable if num_captures == 0)
  float *out_logits_f32;          // [V, lm_head_padded_vocab] FP32 (nullable)
  uint16_t *out_logits_bf16;      // [V, lm_head_padded_vocab] BF16 (nullable)

  // Step scalars:
  int V;                          // 1..8 verify tokens for bs=1
  int swa_page_table_stride;
  int swa_page_size;
  int tq_req_stride;
  int swa_splits;                 // 1..64 (typically 16)
  int tq_splits;                  // 1..64
  int moe_quad_splits;            // divisor of 72 (default 72 for V=2..8)
  uint8_t input_ids_is_i32;
  uint8_t skip_embed_norm;        // 1 if input_embeds is already post-embed_norm
  uint8_t swa_write_locs_is_i32;
  uint8_t use_pdl;
};

// Pluggable callback table for Lane 1's dedicated fused `B <= 8` kernels
// (`verify_norm_ctrl.cuh` and `trellis_moe_verify_sconv.cuh`). Any null entry
// transparently uses the built-in zero-spill kernel below.
struct VerifyB8PluginOps {
  // Fused pre-attn AttnRes + optional loop controller + RMSNorm (+ optional aux capture copy).
  // Must write `args.x_qkv` (`[1 or 3, V, 2304]`), `args.mlp_msg_f32` when `vd.has_msg`, and
  // if `aux_capture_dst != nullptr` copy `h_slots[vd.attn_partial_idx][t, d]` to
  // `aux_capture_dst[t * aux_row_stride + d]`.
  cudaError_t (*pre_attn_norm_ctrl_b8)(
      const VerifyB8ModelDesc &model,
      const VerifyB8VisitDesc &vd,
      const VerifyB8RuntimeArgs &args,
      uint16_t *aux_capture_dst,
      size_t aux_row_stride,
      bool pdl,
      cudaStream_t stream);

  // Fused `wo_ud + static W=4 attn_sconv` verify (reads `args.attn_out`, writes `args.attention`
  // and `vd.attn_window` without mutating `vd.attn_sconv_cache`).
  cudaError_t (*wo_ud_sconv4_verify_b8)(
      const VerifyB8ModelDesc &model,
      const VerifyB8VisitDesc &vd,
      const VerifyB8RuntimeArgs &args,
      bool pdl,
      cudaStream_t stream);

  // Fused pre-MLP AttnRes + optional loop controller + RMSNorm + router top-8 + quad plan.
  // Must write `args.mlp_in`, `args.topk_ids`, `args.topk_weights`, and `args.dedup_plan`.
  cudaError_t (*pre_mlp_gate_plan_b8)(
      const VerifyB8ModelDesc &model,
      const VerifyB8VisitDesc &vd,
      const VerifyB8RuntimeArgs &args,
      bool pdl,
      cudaStream_t stream);

  // Fused Trellis MoE GU (e.g. bit-grouped persistent zero-table-reload GU).
  // Must write `args.moe_act`.
  cudaError_t (*moe_quad_gu_verify_b8)(
      const VerifyB8ModelDesc &model,
      const VerifyB8VisitDesc &vd,
      const VerifyB8RuntimeArgs &args,
      int quad_splits,
      bool pdl,
      cudaStream_t stream);

  // Fused Trellis MoE DN + top-8 combine + static W=4 `mlp_sconv` verify + residual update.
  // Must write `out_partial` (`h_slots[vd.out_partial_idx]`) and `vd.mlp_window` without
  // mutating `vd.mlp_sconv_cache`.
  cudaError_t (*moe_quad_dn_sconv4_verify_b8)(
      const VerifyB8ModelDesc &model,
      const VerifyB8VisitDesc &vd,
      const VerifyB8RuntimeArgs &args,
      const uint16_t *prev_partial, // nullptr on block boundary
      uint16_t *out_partial,
      int quad_splits,
      bool pdl,
      cudaStream_t stream);
};

// ---------------------------------------------------------------------------
// 2. Device Math & Shared 256-Thread AttnRes / Cross-Pass Helpers (STACK:0!)
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

__device__ __forceinline__ float vb8_rsqrt(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float vb8_warp_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  return __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
}

__device__ __forceinline__ float vb8_block_sum(float v, float s_w[kVerifyWarps], int warp, int lane) {
  v = vb8_warp_sum(v);
  if (lane == 0) s_w[warp] = v;
  __syncthreads();
  if (warp == 0) {
    const float tot = vb8_warp_sum((lane < kVerifyWarps) ? s_w[lane] : 0.0f);
    if (lane == 0) s_w[0] = tot;
  }
  __syncthreads();
  const float res = s_w[0];
  __syncthreads();
  return res;
}

struct VerifyBlkPtrs4 {
  const uint16_t *p0, *p1, *p2, *p3;
  __device__ __forceinline__ const uint16_t *get(int n) const {
    return (n == 0) ? p0 : ((n == 1) ? p1 : ((n == 2) ? p2 : p3));
  }
};

// Exact Inkling-2 normalized-value AttnRes mix across `n_stack` (0..4) blocks + `partial`
// (+ optional `addend`) for token `t`. Matches `norm_ctrl_sm120.cuh` bit-for-bit.
__device__ __forceinline__ void vb8_attn_res_mix_256(
    VerifyBlkPtrs4 blks,
    int n_stack,
    const uint16_t *__restrict__ partial_row,
    const uint16_t *__restrict__ addend_row,
    const float *__restrict__ query,
    float eps,
    float (&mix)[kVerifyElems],
    float s_red[kVerifyWarps][10],
    float s_w[kVerifyWarps],
    int tid, int warp, int lane)
{
  if (n_stack == 0) {
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) {
      const int d = tid + i * kVerifyBlock;
      float x = bf16_to_f32(__ldg(partial_row + d));
      if (addend_row != nullptr) x = __fadd_rn(x, bf16_to_f32(__ldg(addend_row + d)));
      mix[i] = x;
    }
    return;
  }

  const int n_src = n_stack + 1;
  float qv[kVerifyElems];
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) qv[i] = __ldg(query + tid + i * kVerifyBlock);

  #pragma unroll 1
  for (int n = 0; n < n_stack; ++n) {
    const uint16_t *src = blks.get(n);
    float sq = 0.0f, dp = 0.0f;
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) {
      const float x = bf16_to_f32(__ldg(src + tid + i * kVerifyBlock));
      sq += x * x;
      dp += qv[i] * x;
    }
    const float vs = vb8_warp_sum(sq);
    const float vd = vb8_warp_sum(dp);
    if (lane == 0) {
      s_red[warp][n] = vs;
      s_red[warp][n_src + n] = vd;
    }
  }
  {
    float sq = 0.0f, dp = 0.0f;
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) {
      const int d = tid + i * kVerifyBlock;
      float x = bf16_to_f32(__ldg(partial_row + d));
      if (addend_row != nullptr) x = __fadd_rn(x, bf16_to_f32(__ldg(addend_row + d)));
      sq += x * x;
      dp += qv[i] * x;
    }
    const float vs = vb8_warp_sum(sq);
    const float vd = vb8_warp_sum(dp);
    if (lane == 0) {
      s_red[warp][n_stack] = vs;
      s_red[warp][n_src + n_stack] = vd;
    }
  }
  __syncthreads();

  if (warp == 0) {
    float max_l = -INFINITY;
    #pragma unroll 1
    for (int n = 0; n < n_src; ++n) {
      const float vs = vb8_warp_sum((lane < kVerifyWarps) ? s_red[lane][n] : 0.0f);
      const float ir = vb8_rsqrt(__fadd_rn(__fmul_rn(vs, kVerifyInvD), eps));
      const float vd = vb8_warp_sum((lane < kVerifyWarps) ? s_red[lane][n_src + n] : 0.0f);
      const float lg = vd * ir;
      if (lane == 0) {
        s_w[n] = ir;
        s_red[0][n] = lg;
        max_l = fmaxf(max_l, lg);
      }
    }
    if (lane == 0) {
      float sum_e = 0.0f;
      #pragma unroll 1
      for (int n = 0; n < n_src; ++n) {
        const float ex = expf(s_red[0][n] - max_l);
        s_w[n] = ex * s_w[n];
        sum_e += ex;
      }
      s_w[n_src] = 1.0f / sum_e;
    }
  }
  __syncthreads();

  const float wl = s_w[n_stack];
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) {
    const int d = tid + i * kVerifyBlock;
    float x = bf16_to_f32(__ldg(partial_row + d));
    if (addend_row != nullptr) x = __fadd_rn(x, bf16_to_f32(__ldg(addend_row + d)));
    mix[i] = wl * x;
  }
  #pragma unroll 1
  for (int n = 0; n < n_stack; ++n) {
    const uint16_t *src = blks.get(n);
    const float wn = s_w[n];
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) {
      mix[i] += wn * bf16_to_f32(__ldg(src + tid + i * kVerifyBlock));
    }
  }
  const float inv_sum = s_w[n_src];
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) mix[i] *= inv_sum;
  __syncthreads();
}

// 2-block cross-pass LoopMessageBank mix (`prev0`, `prev1`, `cross_q`).
__device__ __forceinline__ void vb8_cross_msg_256(
    const uint16_t *__restrict__ prev0_row,
    const uint16_t *__restrict__ prev1_row,
    const float *__restrict__ cross_q,
    float eps,
    float (&msg)[kVerifyElems],
    float s_red[kVerifyWarps][10],
    float s_w[kVerifyWarps],
    int tid, int warp, int lane)
{
  float sq0 = 0.0f, sq1 = 0.0f, a = 0.0f, b = 0.0f;
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) {
    const int d = tid + i * kVerifyBlock;
    const float qv = __ldg(cross_q + d);
    const float v0 = bf16_to_f32(__ldg(prev0_row + d));
    const float v1 = bf16_to_f32(__ldg(prev1_row + d));
    sq0 += v0 * v0;
    sq1 += v1 * v1;
    a += qv * v0;
    b += qv * v1;
  }
  sq0 = vb8_warp_sum(sq0);
  sq1 = vb8_warp_sum(sq1);
  a = vb8_warp_sum(a);
  b = vb8_warp_sum(b);
  if (lane == 0) {
    s_red[warp][0] = sq0; s_red[warp][1] = sq1;
    s_red[warp][2] = a;   s_red[warp][3] = b;
  }
  __syncthreads();
  if (warp == 0) {
    const float v0 = vb8_warp_sum((lane < kVerifyWarps) ? s_red[lane][0] : 0.0f);
    const float v1 = vb8_warp_sum((lane < kVerifyWarps) ? s_red[lane][1] : 0.0f);
    const float inv0 = vb8_rsqrt(__fadd_rn(__fmul_rn(v0, kVerifyInvD), eps));
    const float inv1 = vb8_rsqrt(__fadd_rn(__fmul_rn(v1, kVerifyInvD), eps));
    const float l0 = vb8_warp_sum((lane < kVerifyWarps) ? s_red[lane][2] : 0.0f) * inv0;
    const float l1 = vb8_warp_sum((lane < kVerifyWarps) ? s_red[lane][3] : 0.0f) * inv1;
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
  for (int i = 0; i < kVerifyElems; ++i) {
    const int d = tid + i * kVerifyBlock;
    const float v0 = bf16_to_f32(__ldg(prev0_row + d));
    const float v1 = bf16_to_f32(__ldg(prev1_row + d));
    msg[i] = (w0 * v0 + w1 * v1) * inv_s;
  }
  __syncthreads();
}

// Single-CTA rank-64 message controller (`down -> forget/gain -> merge -> RMSNorm`), zero global barriers!
struct alignas(16) VerifyCtrlSmem {
  float s_mix[kVerifyD];          // 9,216 B
  float s_msg[kVerifyD];          // 9,216 B
  uint16_t s_cat[2 * kVerifyD];   // 9,216 B
  float s_h[kVerifyRank];         //   256 B
  float s_red[kVerifyWarps][10];  //   320 B
  float s_w[kVerifyWarps];        //    32 B
}; // Total 28,256 B (~27.6 KiB -> 3 CTAs/SM on SM120!)
static_assert(sizeof(VerifyCtrlSmem) <= 32768, "VerifyCtrlSmem must fit inside 32 KiB");

__device__ __forceinline__ void vb8_run_controller_and_norm_256(
    VerifyCtrlSmem &sm,
    const uint16_t *__restrict__ w_down,   // [64, 4608] BF16
    const uint16_t *__restrict__ w_gain,   // [2304, 64] BF16
    const uint16_t *__restrict__ w_forget, // [2304, 64] BF16
    const uint16_t *__restrict__ norm_w,   // [2304] BF16
    float attn_res_eps,
    float norm_eps,
    uint16_t *__restrict__ out_row,        // [2304] BF16
    int tid, int warp, int lane)
{
  // 1. RMSNorm s_mix and s_msg into s_cat[0..2303] and s_cat[2304..4607] BF16.
  {
    float sq_m = 0.0f, sq_g = 0.0f;
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) {
      const int d = tid + i * kVerifyBlock;
      const float mv = sm.s_mix[d];
      const float gv = sm.s_msg[d];
      sq_m = __fadd_rn(sq_m, __fmul_rn(mv, mv));
      sq_g = __fadd_rn(sq_g, __fmul_rn(gv, gv));
    }
    const float rstd_m = vb8_rsqrt(__fadd_rn(__fmul_rn(vb8_block_sum(sq_m, sm.s_w, warp, lane), kVerifyInvD), attn_res_eps));
    const float rstd_g = vb8_rsqrt(__fadd_rn(__fmul_rn(vb8_block_sum(sq_g, sm.s_w, warp, lane), kVerifyInvD), attn_res_eps));
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) {
      const int d = tid + i * kVerifyBlock;
      sm.s_cat[d] = f32_to_bf16(__fmul_rn(sm.s_mix[d], rstd_m));
      sm.s_cat[kVerifyD + d] = f32_to_bf16(__fmul_rn(sm.s_msg[d], rstd_g));
    }
  }
  __syncthreads();

  // 2. Down projection: 8 warps compute 64 rank rows (8 rows/warp), coalesced LDG.128!
  const uint4 *cat4 = reinterpret_cast<const uint4 *>(sm.s_cat);
  constexpr int kCatVecs = (2 * kVerifyD) / 8; // 576 uint4 (576 / 32 = 18 exact!)
  #pragma unroll 1
  for (int r = warp; r < kVerifyRank; r += kVerifyWarps) {
    const uint4 *wr4 = reinterpret_cast<const uint4 *>(w_down + size_t(r) * (2 * kVerifyD));
    float acc = 0.0f;
    #pragma unroll 1
    for (int vi = lane; vi < kCatVecs; vi += 32) {
      const uint4 xv = cat4[vi];
      const uint4 wv = __ldg(wr4 + vi);
      const float2 x0 = bf16x2_to_f32x2(xv.x), wt0 = bf16x2_to_f32x2(wv.x);
      const float2 x1 = bf16x2_to_f32x2(xv.y), wt1 = bf16x2_to_f32x2(wv.y);
      const float2 x2 = bf16x2_to_f32x2(xv.z), wt2 = bf16x2_to_f32x2(wv.z);
      const float2 x3 = bf16x2_to_f32x2(xv.w), wt3 = bf16x2_to_f32x2(wv.w);
      acc = fmaf(x0.x, wt0.x, fmaf(x0.y, wt0.y, acc));
      acc = fmaf(x1.x, wt1.x, fmaf(x1.y, wt1.y, acc));
      acc = fmaf(x2.x, wt2.x, fmaf(x2.y, wt2.y, acc));
      acc = fmaf(x3.x, wt3.x, fmaf(x3.y, wt3.y, acc));
    }
    const float hr = vb8_warp_sum(acc);
    if (lane == 0) sm.s_h[r] = bf16_to_f32(f32_to_bf16(hr));
  }
  __syncthreads();

  // 3. Up projections (W_forget & W_gain): warp-per-output-dim, 100% coalesced 128 B loads!
  const float hv0 = sm.s_h[lane * 2 + 0];
  const float hv1 = sm.s_h[lane * 2 + 1];
  const uint32_t *wf32 = reinterpret_cast<const uint32_t *>(w_forget);
  const uint32_t *wg32 = reinterpret_cast<const uint32_t *>(w_gain);
  float sq_w = 0.0f;
  #pragma unroll 1
  for (int col = warp; col < kVerifyD; col += kVerifyWarps) {
    const float2 wf = bf16x2_to_f32x2(__ldg(wf32 + size_t(col) * 32 + lane));
    const float2 wg = bf16x2_to_f32x2(__ldg(wg32 + size_t(col) * 32 + lane));
    const float fv = vb8_warp_sum(fmaf(wf.x, hv0, wf.y * hv1));
    const float gv = vb8_warp_sum(fmaf(wg.x, hv0, wg.y * hv1));
    if (lane == 0) {
      const float mv = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv)), sm.s_mix[col]),
                                 __fmul_rn(tanhf(gv), sm.s_msg[col]));
      sm.s_mix[col] = mv;
      sq_w = __fadd_rn(sq_w, __fmul_rn(mv, mv));
    }
  }
  if (lane == 0) sm.s_w[warp] = sq_w;
  __syncthreads();
  if (warp == 0) {
    const float tot = vb8_warp_sum((lane < kVerifyWarps) ? sm.s_w[lane] : 0.0f);
    if (lane == 0) sm.s_w[0] = vb8_rsqrt(__fadd_rn(__fmul_rn(tot, kVerifyInvD), norm_eps));
  }
  __syncthreads();

  const float rstd = sm.s_w[0];
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) {
    const int d = tid + i * kVerifyBlock;
    const float w = bf16_to_f32(__ldg(norm_w + d));
    out_row[d] = f32_to_bf16(__fmul_rn(__fmul_rn(sm.s_mix[d], rstd), w));
  }
}

#endif // __CUDA_ARCH__ >= 750

// ---------------------------------------------------------------------------
// 3. Built-In Zero-Spill B <= 8 Verify Kernels
// ---------------------------------------------------------------------------

// 3A. Embed + Embed RMSNorm -> h_slots[0] [V, 2304] BF16 (grid = V, block = 256).
__global__ __launch_bounds__(kVerifyBlock, 4) void verify_embed_norm_b8_kernel(
    const void *__restrict__ input_ids,
    const uint16_t *__restrict__ input_embeds,
    const uint16_t *__restrict__ embed_w,
    const uint16_t *__restrict__ embed_norm_w,
    float embed_norm_eps,
    uint16_t *__restrict__ out_slot0,
    int input_ids_is_i32,
    int skip_embed_norm)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ float s_w[kVerifyWarps];
  const int t = int(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();
  pdl_launch_dependents();

  const uint16_t *src = nullptr;
  if (input_embeds != nullptr) {
    src = input_embeds + size_t(t) * kVerifyD;
  } else {
    const int64_t tok_id = input_ids_is_i32
        ? int64_t(static_cast<const int32_t *>(input_ids)[t])
        : static_cast<const int64_t *>(input_ids)[t];
    src = embed_w + size_t(tok_id) * kVerifyD;
  }

  uint16_t *dst = out_slot0 + size_t(t) * kVerifyD;
  if (skip_embed_norm) {
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) {
      const int d = tid + i * kVerifyBlock;
      dst[d] = __ldg(src + d);
    }
    return;
  }

  float x[kVerifyElems];
  float sq = 0.0f;
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) {
    const float v = bf16_to_f32(__ldg(src + tid + i * kVerifyBlock));
    x[i] = v;
    sq = __fadd_rn(sq, __fmul_rn(v, v));
  }
  const float tot = vb8_block_sum(sq, s_w, warp, lane);
  const float rstd = vb8_rsqrt(__fadd_rn(__fmul_rn(tot, kVerifyInvD), embed_norm_eps));
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) {
    const int d = tid + i * kVerifyBlock;
    const float w = bf16_to_f32(__ldg(embed_norm_w + d));
    dst[d] = f32_to_bf16(__fmul_rn(__fmul_rn(x[i], rstd), w));
  }
#endif
}

// 3B. 1-Launch Pre-Attn AttnRes + Optional Loop Controller + RMSNorm (+ Optional Aux Capture!).
// Grid: (V, n_streams), where n_streams = has_msg ? 4 : (is_local ? 1 : 3).
// Stream 0=Q/local, 1=K, 2=V, 3=mlp_msg_f32 (only when has_msg).
__global__ __launch_bounds__(kVerifyBlock, 3) void verify_pre_attn_norm_ctrl_b8_kernel(
    const uint16_t *__restrict__ h_slots,
    uint8_t blk0, uint8_t blk1, uint8_t blk2, uint8_t blk3,
    int n_stack,
    uint8_t partial_idx,
    uint8_t prev0_idx,
    uint8_t prev1_idx,
    int is_local,
    int has_msg,
    const float *__restrict__ attn_q,
    const float *__restrict__ cross_q,
    const uint16_t *__restrict__ ctrl_down,
    const uint16_t *__restrict__ ctrl_gain,
    const uint16_t *__restrict__ ctrl_forget,
    const uint16_t *__restrict__ attn_norm_w,
    float attn_res_eps,
    float norm_eps,
    uint16_t *__restrict__ x_qkv,         // [3, V, 2304] BF16
    float *__restrict__ mlp_msg_f32,      // [V, 2304] FP32 (written by stream 3 when has_msg)
    uint16_t *__restrict__ aux_capture_dst, // nullable: base + cap_idx * 2304
    size_t aux_row_stride,
    int V)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ VerifyCtrlSmem sm;
  const int t = int(blockIdx.x);
  const int s = int(blockIdx.y);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();
  pdl_launch_dependents();

  const size_t slot_stride = size_t(V) * kVerifyD;
  const uint16_t *part_row = h_slots + size_t(partial_idx) * slot_stride + size_t(t) * kVerifyD;

  // Fused zero-overhead DSPARK aux capture of state.partial BEFORE this visit.
  if (s == 0 && aux_capture_dst != nullptr) {
    uint16_t *cap_row = aux_capture_dst + size_t(t) * aux_row_stride;
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) {
      const int d = tid + i * kVerifyBlock;
      cap_row[d] = __ldg(part_row + d);
    }
  }

  // Stream 3 (only launched when has_msg != 0): compute cross-pass MLP message into FP32 scratch.
  if (s == 3) {
    const uint16_t *p0 = h_slots + size_t(prev0_idx) * slot_stride + size_t(t) * kVerifyD;
    const uint16_t *p1 = h_slots + size_t(prev1_idx) * slot_stride + size_t(t) * kVerifyD;
    float msg[kVerifyElems];
    vb8_cross_msg_256(
        p0, p1, cross_q + size_t(3) * kVerifyD, attn_res_eps,
        msg, sm.s_red, sm.s_w, tid, warp, lane);
    float *dst = mlp_msg_f32 + size_t(t) * kVerifyD;
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) dst[tid + i * kVerifyBlock] = msg[i];
    return;
  }

  VerifyBlkPtrs4 blks{};
  blks.p0 = h_slots + size_t(blk0) * slot_stride + size_t(t) * kVerifyD;
  blks.p1 = h_slots + size_t(blk1) * slot_stride + size_t(t) * kVerifyD;
  blks.p2 = h_slots + size_t(blk2) * slot_stride + size_t(t) * kVerifyD;
  blks.p3 = h_slots + size_t(blk3) * slot_stride + size_t(t) * kVerifyD;

  const int q_idx = is_local ? 0 : s;
  const float *q_ptr = (attn_q != nullptr) ? (attn_q + size_t(q_idx) * kVerifyD) : nullptr;
  const uint16_t *nw = attn_norm_w + size_t(is_local ? 0 : s) * kVerifyD;
  uint16_t *out_row = x_qkv + (size_t(s) * V + t) * kVerifyD;

  float mix[kVerifyElems];
  vb8_attn_res_mix_256(
      blks, n_stack, part_row, nullptr, q_ptr, attn_res_eps,
      mix, sm.s_red, sm.s_w, tid, warp, lane);

  if (!has_msg) {
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) sq = __fadd_rn(sq, __fmul_rn(mix[i], mix[i]));
    const float tot = vb8_block_sum(sq, sm.s_w, warp, lane);
    const float rstd = vb8_rsqrt(__fadd_rn(__fmul_rn(tot, kVerifyInvD), norm_eps));
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) {
      const int d = tid + i * kVerifyBlock;
      const float w = bf16_to_f32(__ldg(nw + d));
      out_row[d] = f32_to_bf16(__fmul_rn(__fmul_rn(mix[i], rstd), w));
    }
    return;
  }

  // Loop-core pass 1/2: mix with cross-pass message controller -> RMSNorm.
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) sm.s_mix[tid + i * kVerifyBlock] = mix[i];

  const uint16_t *p0 = h_slots + size_t(prev0_idx) * slot_stride + size_t(t) * kVerifyD;
  const uint16_t *p1 = h_slots + size_t(prev1_idx) * slot_stride + size_t(t) * kVerifyD;
  float msg[kVerifyElems];
  vb8_cross_msg_256(
      p0, p1, cross_q + size_t(s) * kVerifyD, attn_res_eps,
      msg, sm.s_red, sm.s_w, tid, warp, lane);
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) sm.s_msg[tid + i * kVerifyBlock] = msg[i];
  __syncthreads();

  vb8_run_controller_and_norm_256(
      sm,
      ctrl_down + size_t(s) * kVerifyRank * (2 * kVerifyD),
      ctrl_gain + size_t(s) * kVerifyD * kVerifyRank,
      ctrl_forget + size_t(s) * kVerifyD * kVerifyRank,
      nw, attn_res_eps, norm_eps, out_row, tid, warp, lane);
#endif
}

// 3C. 1-Launch Pre-MLP AttnRes + Optional Loop Controller + RMSNorm (grid = V, block = 256).
__global__ __launch_bounds__(kVerifyBlock, 3) void verify_pre_mlp_norm_ctrl_b8_kernel(
    const uint16_t *__restrict__ h_slots,
    uint8_t blk0, uint8_t blk1, uint8_t blk2, uint8_t blk3,
    int n_stack,
    uint8_t partial_idx,
    int is_boundary,
    int has_msg,
    const uint16_t *__restrict__ attention,
    const float *__restrict__ mlp_q,
    const float *__restrict__ mlp_msg_f32,
    const uint16_t *__restrict__ ctrl_down,
    const uint16_t *__restrict__ ctrl_gain,
    const uint16_t *__restrict__ ctrl_forget,
    const uint16_t *__restrict__ mlp_norm_w,
    float attn_res_eps,
    float norm_eps,
    uint16_t *__restrict__ out_mlp_in,
    int V)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ VerifyCtrlSmem sm;
  const int t = int(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();
  pdl_launch_dependents();

  const size_t slot_stride = size_t(V) * kVerifyD;
  VerifyBlkPtrs4 blks{};
  blks.p0 = h_slots + size_t(blk0) * slot_stride + size_t(t) * kVerifyD;
  blks.p1 = h_slots + size_t(blk1) * slot_stride + size_t(t) * kVerifyD;
  blks.p2 = h_slots + size_t(blk2) * slot_stride + size_t(t) * kVerifyD;
  blks.p3 = h_slots + size_t(blk3) * slot_stride + size_t(t) * kVerifyD;

  const uint16_t *attn_row = attention + size_t(t) * kVerifyD;
  const uint16_t *part_row = is_boundary
      ? attn_row
      : (h_slots + size_t(partial_idx) * slot_stride + size_t(t) * kVerifyD);
  const uint16_t *add_row = is_boundary ? nullptr : attn_row;
  uint16_t *out_row = out_mlp_in + size_t(t) * kVerifyD;

  float mix[kVerifyElems];
  vb8_attn_res_mix_256(
      blks, n_stack, part_row, add_row, mlp_q, attn_res_eps,
      mix, sm.s_red, sm.s_w, tid, warp, lane);

  if (!has_msg) {
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) sq = __fadd_rn(sq, __fmul_rn(mix[i], mix[i]));
    const float tot = vb8_block_sum(sq, sm.s_w, warp, lane);
    const float rstd = vb8_rsqrt(__fadd_rn(__fmul_rn(tot, kVerifyInvD), norm_eps));
    #pragma unroll
    for (int i = 0; i < kVerifyElems; ++i) {
      const int d = tid + i * kVerifyBlock;
      const float w = bf16_to_f32(__ldg(mlp_norm_w + d));
      out_row[d] = f32_to_bf16(__fmul_rn(__fmul_rn(mix[i], rstd), w));
    }
    return;
  }

  const float *msg_row = mlp_msg_f32 + size_t(t) * kVerifyD;
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) {
    const int d = tid + i * kVerifyBlock;
    sm.s_mix[d] = mix[i];
    sm.s_msg[d] = __ldg(msg_row + d);
  }
  __syncthreads();

  vb8_run_controller_and_norm_256(
      sm,
      ctrl_down + size_t(3) * kVerifyRank * (2 * kVerifyD),
      ctrl_gain + size_t(3) * kVerifyD * kVerifyRank,
      ctrl_forget + size_t(3) * kVerifyD * kVerifyRank,
      mlp_norm_w, attn_res_eps, norm_eps, out_row, tid, warp, lane);
#endif
}

// 3D. Static W=4 Verify Short-Conv (`attn_sconv`: grid = 18, block = 128, 1 ch/thread).
// Matches `inkling2/sconv.cuh` bit-for-bit: read-only cache, forward tap order 0..3,
// verify window save (`in_pool`), residual + scale, BF16 output.
__global__ __launch_bounds__(128, 8) void verify_attn_sconv4_b8_kernel(
    const uint16_t *__restrict__ x_bf16,      // [V, 2304] BF16
    const void *__restrict__ weight,          // [2304, 4] BF16 or FP32
    int64_t sw0, int64_t sw1, int w_is_f32,
    const uint16_t *__restrict__ cache_bf16,  // [pool, 3, 2304] BF16 (read-only!)
    int64_t sc0, int64_t sc1,
    const int64_t *__restrict__ indices,      // [1]
    const uint8_t *__restrict__ mask,         // [1]
    uint16_t *__restrict__ window,            // [num_win_rows, max_V, 3, 2304] (nullable)
    int64_t swb, int64_t swt, int64_t sww,
    const int32_t *__restrict__ window_rows,  // [1] (nullable -> 0)
    float scale,
    uint16_t *__restrict__ out_bf16,          // [V, 2304] BF16
    int V)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int ch = int(blockIdx.x) * 128 + threadIdx.x;
  if (ch >= kVerifyD) return;

  // Preload static weights & read-only sconv prefix BEFORE pdl_wait().
  float w[4];
  #pragma unroll
  for (int tap = 0; tap < 4; ++tap) {
    const int64_t off = int64_t(ch) * sw0 + int64_t(tap) * sw1;
    w[tap] = w_is_f32
        ? bf16_to_f32(f32_to_bf16(__ldg(static_cast<const float *>(weight) + off)))
        : bf16_to_f32(__ldg(static_cast<const uint16_t *>(weight) + off));
  }
  const int64_t slot = indices[0];
  const bool in_pool = (mask[0] != 0u);
  const bool has_cache = in_pool && (slot > 0);
  const int64_t win_row = (window_rows != nullptr) ? int64_t(window_rows[0]) : 0;

  uint16_t raw0 = 0u, raw1 = 0u, raw2 = 0u;
  if (in_pool) {
    const uint16_t *sc = cache_bf16 + slot * sc0 + ch;
    raw0 = sc[0 * sc1];
    raw1 = sc[1 * sc1];
    raw2 = sc[2 * sc1];
  }
  float c0 = has_cache ? bf16_to_f32(raw0) : 0.0f;
  float c1 = has_cache ? bf16_to_f32(raw1) : 0.0f;
  float c2 = has_cache ? bf16_to_f32(raw2) : 0.0f;

  pdl_wait();
  pdl_launch_dependents();

  #pragma unroll 1
  for (int t = 0; t < V; ++t) {
    const uint16_t cur_u16 = __ldg(x_bf16 + size_t(t) * kVerifyD + ch);
    const float cur = bf16_to_f32(cur_u16);

    if (in_pool && window != nullptr) {
      uint16_t *wdst = window + win_row * swb + int64_t(t) * swt + ch;
      wdst[0 * sww] = raw1;
      wdst[1 * sww] = raw2;
      wdst[2 * sww] = cur_u16;
    }

    float acc = __fmaf_rn(c0, w[0], 0.0f);
    acc = __fmaf_rn(c1, w[1], acc);
    acc = __fmaf_rn(c2, w[2], acc);
    acc = __fmaf_rn(cur, w[3], acc);
    out_bf16[size_t(t) * kVerifyD + ch] = f32_to_bf16(__fmul_rn(__fadd_rn(acc, cur), scale));

    raw0 = raw1; raw1 = raw2; raw2 = cur_u16;
    c0 = c1; c1 = c2; c2 = cur;
  }
#endif
}

// 3E. Fused Top-8 Combine + Static W=4 Verify `mlp_sconv` + Residual Update (grid = 18, block = 128).
// Matches `inkling2/sconv.cuh` `TOP_K=8, WINDOW=true, EPILOGUE=1/2` bit-for-bit!
__global__ __launch_bounds__(128, 8) void verify_mlp_combine_sconv4_res_b8_kernel(
    const uint16_t *__restrict__ routed_bf16, // [V * 8, 2304] BF16
    const void *__restrict__ weight,          // [2304, 4] BF16 or FP32
    int64_t sw0, int64_t sw1, int w_is_f32,
    const uint16_t *__restrict__ cache_bf16,  // [pool, 3, 2304] BF16 (read-only!)
    int64_t sc0, int64_t sc1,
    const int64_t *__restrict__ indices,      // [1]
    const uint8_t *__restrict__ mask,         // [1]
    uint16_t *__restrict__ window,            // [num_win_rows, max_V, 3, 2304] (nullable)
    int64_t swb, int64_t swt, int64_t sww,
    const int32_t *__restrict__ window_rows,  // [1] (nullable -> 0)
    float scale,
    const uint16_t *__restrict__ attention,   // [V, 2304] BF16
    const uint16_t *__restrict__ prev_partial,// [V, 2304] BF16 (nullptr on block boundary!)
    uint16_t *__restrict__ out_partial,       // [V, 2304] BF16
    int V)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int ch = int(blockIdx.x) * 128 + threadIdx.x;
  if (ch >= kVerifyD) return;

  float w[4];
  #pragma unroll
  for (int tap = 0; tap < 4; ++tap) {
    const int64_t off = int64_t(ch) * sw0 + int64_t(tap) * sw1;
    w[tap] = w_is_f32
        ? bf16_to_f32(f32_to_bf16(__ldg(static_cast<const float *>(weight) + off)))
        : bf16_to_f32(__ldg(static_cast<const uint16_t *>(weight) + off));
  }
  const int64_t slot = indices[0];
  const bool in_pool = (mask[0] != 0u);
  const bool has_cache = in_pool && (slot > 0);
  const int64_t win_row = (window_rows != nullptr) ? int64_t(window_rows[0]) : 0;

  uint16_t raw0 = 0u, raw1 = 0u, raw2 = 0u;
  if (in_pool) {
    const uint16_t *sc = cache_bf16 + slot * sc0 + ch;
    raw0 = sc[0 * sc1];
    raw1 = sc[1 * sc1];
    raw2 = sc[2 * sc1];
  }
  float c0 = has_cache ? bf16_to_f32(raw0) : 0.0f;
  float c1 = has_cache ? bf16_to_f32(raw1) : 0.0f;
  float c2 = has_cache ? bf16_to_f32(raw2) : 0.0f;

  pdl_wait();
  pdl_launch_dependents();

  #pragma unroll 1
  for (int t = 0; t < V; ++t) {
    // Sum 8 routed expert outputs in top-k order and round to BF16 (matching sconv.cuh Gather<8>).
    float sum_k = 0.0f;
    #pragma unroll
    for (int k = 0; k < kVerifyTopK; ++k) {
      sum_k = __fadd_rn(sum_k, bf16_to_f32(__ldg(routed_bf16 + size_t(t * kVerifyTopK + k) * kVerifyD + ch)));
    }
    const uint16_t cur_u16 = f32_to_bf16(sum_k);
    const float cur = bf16_to_f32(cur_u16);

    if (in_pool && window != nullptr) {
      uint16_t *wdst = window + win_row * swb + int64_t(t) * swt + ch;
      wdst[0 * sww] = raw1;
      wdst[1 * sww] = raw2;
      wdst[2 * sww] = cur_u16;
    }

    float acc = __fmaf_rn(c0, w[0], 0.0f);
    acc = __fmaf_rn(c1, w[1], acc);
    acc = __fmaf_rn(c2, w[2], acc);
    acc = __fmaf_rn(cur, w[3], acc);
    const float conv_bf = bf16_to_f32(f32_to_bf16(__fmul_rn(__fadd_rn(acc, cur), scale)));

    const float attn_v = bf16_to_f32(__ldg(attention + size_t(t) * kVerifyD + ch));
    float res;
    if (prev_partial != nullptr) {
      const float part_v = bf16_to_f32(__ldg(prev_partial + size_t(t) * kVerifyD + ch));
      res = __fadd_rn(__fadd_rn(part_v, attn_v), conv_bf);
    } else {
      res = __fadd_rn(attn_v, conv_bf);
    }
    out_partial[size_t(t) * kVerifyD + ch] = f32_to_bf16(res);

    raw0 = raw1; raw1 = raw2; raw2 = cur_u16;
    c0 = c1; c1 = c2; c2 = cur;
  }
#endif
}

// 3F. Final AttnRes + Final RMSNorm (+ Optional Post-Final-Norm DSPARK Capture Visit 48!).
// Grid = V, block = 256.
__global__ __launch_bounds__(kVerifyBlock, 4) void verify_final_norm_b8_kernel(
    const uint16_t *__restrict__ h_slots,
    uint8_t blk0, uint8_t blk1, uint8_t blk2, uint8_t blk3,
    int n_stack,
    uint8_t partial_idx,
    const float *__restrict__ out_q,
    const uint16_t *__restrict__ final_norm_w,
    float attn_res_eps,
    float final_norm_eps,
    uint16_t *__restrict__ out_hidden,
    uint16_t *__restrict__ aux_capture_dst, // nullable: base + cap_idx * 2304
    size_t aux_row_stride,
    int V)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ float s_red[kVerifyWarps][10];
  __shared__ float s_w[kVerifyWarps];
  const int t = int(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();
  pdl_launch_dependents();

  const size_t slot_stride = size_t(V) * kVerifyD;
  VerifyBlkPtrs4 blks{};
  blks.p0 = h_slots + size_t(blk0) * slot_stride + size_t(t) * kVerifyD;
  blks.p1 = h_slots + size_t(blk1) * slot_stride + size_t(t) * kVerifyD;
  blks.p2 = h_slots + size_t(blk2) * slot_stride + size_t(t) * kVerifyD;
  blks.p3 = h_slots + size_t(blk3) * slot_stride + size_t(t) * kVerifyD;
  const uint16_t *part_row = h_slots + size_t(partial_idx) * slot_stride + size_t(t) * kVerifyD;

  float mix[kVerifyElems];
  vb8_attn_res_mix_256(
      blks, n_stack, part_row, nullptr, out_q, attn_res_eps,
      mix, s_red, s_w, tid, warp, lane);

  float sq = 0.0f;
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) sq = __fadd_rn(sq, __fmul_rn(mix[i], mix[i]));
  const float tot = vb8_block_sum(sq, s_w, warp, lane);
  const float rstd = vb8_rsqrt(__fadd_rn(__fmul_rn(tot, kVerifyInvD), final_norm_eps));

  uint16_t *dst = out_hidden + size_t(t) * kVerifyD;
  uint16_t *cap = (aux_capture_dst != nullptr) ? (aux_capture_dst + size_t(t) * aux_row_stride) : nullptr;
  #pragma unroll
  for (int i = 0; i < kVerifyElems; ++i) {
    const int d = tid + i * kVerifyBlock;
    const float w = bf16_to_f32(__ldg(final_norm_w + d));
    const uint16_t y = f32_to_bf16(__fmul_rn(__fmul_rn(mix[i], rstd), w));
    dst[d] = y;
    if (cap != nullptr) cap[d] = y;
  }
#endif
}

// ---------------------------------------------------------------------------
// 4. Host Orchestrator: `run_verify_b8_step` (Zero Python, 100% CUDA Graph Safe!)
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)

inline cudaError_t ensure_verify_b8_smem_attrs() {
  static std::atomic<int> configured[16];
  int dev = 0;
  cudaGetDevice(&dev);
  const int slot = (dev >= 0 && dev < 16) ? dev : 0;
  if (configured[slot].load(std::memory_order_acquire) != 0) return cudaSuccess;

  const int lowm_b = int(trellis::kLowMDynSmemBytes);
  auto set_one = [&](auto fn, int nb) -> cudaError_t {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, nb);
    if (e != cudaSuccess) return e;
    return cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  };
  cudaError_t err;
  if ((err = set_one(trellis::trellis_moe_b1_gu_h2_kernel, lowm_b)) != cudaSuccess) return err;
  if ((err = set_one(trellis::trellis_moe_b1_dn_h2_kernel<false>, lowm_b)) != cudaSuccess) return err;
  if ((err = set_one(trellis::trellis_moe_quad_gu_h2_kernel, lowm_b)) != cudaSuccess) return err;
  if ((err = set_one(trellis::trellis_moe_quad_dn_h2_kernel<false>, lowm_b)) != cudaSuccess) return err;
  if ((err = set_one(trellis::trellis_moe_quad_gu_h2_sp72_kernel<false>, lowm_b)) != cudaSuccess) return err;
  if ((err = set_one(trellis::trellis_moe_quad_dn_h2_sp72_kernel<false>, lowm_b)) != cudaSuccess) return err;

  configured[slot].store(1, std::memory_order_release);
  return cudaSuccess;
}

inline int find_capture_slot(const VerifyB8ModelDesc &model, int visit_id) {
  for (int i = 0; i < model.num_captures && i < kVerifyMaxCaptures; ++i) {
    if (model.capture_visits[i] == visit_id) return i;
  }
  return -1;
}

inline cudaError_t run_verify_b8_step(
    const VerifyB8ModelDesc &model,
    const VerifyB8RuntimeArgs &args,
    cudaStream_t stream,
    const VerifyB8PluginOps *plugins = nullptr)
{
  const int V = args.V;
  if (V <= 0 || V > kVerifyMaxV) return cudaErrorInvalidValue;
  if (model.num_visits <= 0 || model.num_visits > kVerifyVisits) return cudaErrorInvalidValue;
  if (!args.h_slots || !args.x_qkv || !args.projected || !args.attn_out ||
      !args.attention || !args.mlp_in || !args.out_hidden || !args.seq_lens ||
      !args.positions || !args.sconv_indices || !args.sconv_mask || !args.dedup_plan ||
      !args.moe_act || !args.topk_ids || !args.topk_weights) {
    return cudaErrorInvalidValue;
  }
  if (!args.input_embeds && (!args.input_ids || !model.embed_w)) return cudaErrorInvalidValue;
  if (args.swa_splits <= 0 || args.swa_splits > 64 || args.tq_splits <= 0 || args.tq_splits > 64) {
    return cudaErrorInvalidValue;
  }

  // Only configure dynamic SMEM attributes when NOT capturing a CUDA Graph.
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool not_capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                              cap_status == cudaStreamCaptureStatusNone);
  if (not_capturing) {
    cudaError_t attr_err = ensure_verify_b8_smem_attrs();
    if (attr_err != cudaSuccess) return attr_err;
  }

  const bool do_timing = not_capturing && []() {
    const char *e = std::getenv("SGLANG_TRELLIS_VERIFY_B8_TIMING");
    return e && e[0] == '1';
  }();
  static int s_timing_printed = 0;
  const bool profile_this = do_timing && (s_timing_printed < 8);
  cudaEvent_t ev_a = nullptr, ev_b = nullptr;
  float tm_embed = 0, tm_pre_attn = 0, tm_kvqr = 0, tm_swa = 0, tm_tq = 0;
  float tm_wo = 0, tm_pre_mlp = 0, tm_gu = 0, tm_dn = 0, tm_final = 0;
  if (profile_this) {
    cudaEventCreate(&ev_a);
    cudaEventCreate(&ev_b);
  }
  auto tic = [&]() { if (profile_this) cudaEventRecord(ev_a, stream); };
  auto toc = [&](float &acc) {
    if (profile_this) {
      cudaEventRecord(ev_b, stream);
      cudaEventSynchronize(ev_b);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, ev_a, ev_b);
      acc += ms;
    }
  };

  const bool pdl = (args.use_pdl != 0);
  const size_t slot_stride = size_t(V) * kVerifyD;
  const size_t aux_row_stride = size_t(model.num_captures) * kVerifyD;
  const int mma_min = trellis::sp72_mma_min();
  const int quad_splits = (args.moe_quad_splits > 0 && (72 % args.moe_quad_splits) == 0)
      ? args.moe_quad_splits : 72;

  // 1. Embed + embed_norm -> h_slots[0] [V, 2304] BF16.
  tic();
  cudaError_t err = launch_kernel_pdl(
      verify_embed_norm_b8_kernel,
      dim3(V), dim3(kVerifyBlock), 0, stream, pdl,
      args.input_ids, args.input_embeds, model.embed_w, model.embed_norm_w,
      model.embed_norm_eps, args.h_slots, int(args.input_ids_is_i32), int(args.skip_embed_norm));
  toc(tm_embed);
  if (err != cudaSuccess) return err;

  // 2. All 48 visits (prelude 0..5, 3x core 6..17, coda 18..23).
  for (int v = 0; v < model.num_visits; ++v) {
    const VerifyB8VisitDesc &vd = model.visits[v];
    const int cap_slot = find_capture_slot(model, v);
    uint16_t *aux_dst = (cap_slot >= 0 && args.out_aux_hidden != nullptr)
        ? (args.out_aux_hidden + size_t(cap_slot) * kVerifyD) : nullptr;

    // 2A. Pre-Attn AttnRes + optional LoopMessageBank controller + RMSNorm (+ aux capture).
    tic();
    if (plugins != nullptr && plugins->pre_attn_norm_ctrl_b8 != nullptr) {
      err = plugins->pre_attn_norm_ctrl_b8(model, vd, args, aux_dst, aux_row_stride, pdl, stream);
    } else {
      const int n_streams = vd.has_msg ? 4 : (vd.is_local ? 1 : 3);
      err = launch_kernel_pdl(
          verify_pre_attn_norm_ctrl_b8_kernel,
          dim3(V, n_streams), dim3(kVerifyBlock), 0, stream, pdl,
          args.h_slots,
          vd.attn_blk_idx[0], vd.attn_blk_idx[1], vd.attn_blk_idx[2], vd.attn_blk_idx[3],
          int(vd.attn_n_stack), vd.attn_partial_idx,
          vd.msg_prev_idx[0], vd.msg_prev_idx[1],
          int(vd.is_local), int(vd.has_msg),
          vd.attn_q, vd.cross_q, vd.ctrl_down, vd.ctrl_gain, vd.ctrl_forget,
          vd.attn_norm_w, model.attn_res_eps, vd.attn_norm_eps,
          args.x_qkv, args.mlp_msg_f32, aux_dst, aux_row_stride, V);
    }
    toc(tm_pre_attn);
    if (err != cudaSuccess) return err;

    // 2B. 1-Launch 3-Source b5c KVQR (+ BF16 Tensor-Core Sinks) -> projected [V, 8600].
    tic();
    const bool multi_src = (vd.has_msg != 0) || (vd.is_local == 0);
    const uint16_t *x_q = args.x_qkv;
    const uint16_t *x_k = multi_src ? (args.x_qkv + 1 * slot_stride) : args.x_qkv;
    const uint16_t *x_v = multi_src ? (args.x_qkv + 2 * slot_stride) : args.x_qkv;
    const int sink_ctas = (vd.kvqr_sink_w != nullptr)
        ? ((kVerifyKvqrSinkRows + b5c::kLowmSinkRowsPerCta - 1) / b5c::kLowmSinkRowsPerCta) : 0;
    const dim3 kvqr_grid(kVerifyKvqrB5cRg16 + sink_ctas, 1, 1);
    if (vd.pin_b5c_l2) {
      err = launch_kernel_pdl(
          b5c::b5c_hmma_kvqr_3src_kernel<1, 6, true>,
          kvqr_grid, dim3(6 * 32), 0, stream, pdl,
          vd.kvqr_words, vd.kvqr_scales, vd.kvqr_sink_w,
          x_k, x_v, x_q, args.projected, V, kVerifyD,
          64, 64, kVerifyKvqrB5cRg16, kVerifyKvqrSinkRows);
    } else {
      err = launch_kernel_pdl(
          b5c::b5c_hmma_kvqr_3src_kernel<1, 6, false>,
          kvqr_grid, dim3(6 * 32), 0, stream, pdl,
          vd.kvqr_words, vd.kvqr_scales, vd.kvqr_sink_w,
          x_k, x_v, x_q, args.projected, V, kVerifyD,
          64, 64, kVerifyKvqrB5cRg16, kVerifyKvqrSinkRows);
    }
    toc(tm_kvqr);
    if (err != cudaSuccess) return err;

    // 2C. 1-Launch Fused Verify Attention (Local SWA or Global TurboQuant).
    tic();
    if (vd.is_local) {
      swa::SwaVerifyArgs sa{};
      sa.projected = args.projected;
      sa.proj_stride = kVerifyKvqrTotalRows;
      sa.k_sconv_w = vd.k_sconv_w;
      sa.v_sconv_w = vd.v_sconv_w;
      sa.sw0 = vd.kv_sw0;
      sa.sw1 = vd.kv_sw1;
      sa.w_is_f32 = int(vd.kv_sconv_w_f32);
      sa.k_sconv_cache = vd.k_sconv_cache;
      sa.v_sconv_cache = vd.v_sconv_cache;
      sa.sc0 = vd.kv_sc0;
      sa.sc1 = vd.kv_sc1;
      sa.sconv_indices = args.sconv_indices;
      sa.sconv_mask = args.sconv_mask;
      sa.k_window = vd.k_window;
      sa.v_window = vd.v_window;
      sa.k_swb = vd.k_swb; sa.k_swt = vd.k_swt; sa.k_sww = vd.k_sww;
      sa.v_swb = vd.v_swb; sa.v_swt = vd.v_swt; sa.v_sww = vd.v_sww;
      sa.window_rows = args.window_rows;
      sa.q_scale = vd.q_scale;
      sa.r_scale = vd.r_scale;
      sa.scale_is_f32 = int(vd.qr_scale_f32);
      sa.rel_proj_T = vd.rel_proj_T;
      sa.k_cache = vd.swa_k_cache;
      sa.v_cache = vd.swa_v_cache;
      sa.page_size = args.swa_page_size;
      sa.page_table = args.swa_page_table;
      sa.page_table_stride = args.swa_page_table_stride;
      sa.seq_lens = args.seq_lens;
      sa.write_locs = args.swa_write_locs;
      sa.write_locs_is_i32 = int(args.swa_write_locs_is_i32);
      sa.softmax_scale = model.softmax_scale;
      sa.qk_threshold = model.qk_threshold;
      sa.rel_threshold = model.rel_threshold;
      sa.clip_eps = model.clip_eps;
      sa.norm_eps = model.v_norm_eps;
      sa.window_size = model.window_size;
      sa.part_o = args.attn_part_o;
      sa.part_m = args.attn_part_m;
      sa.part_l = args.attn_part_l;
      sa.split_cnt = args.attn_split_cnt;
      sa.out_bf16 = args.attn_out;
      sa.V = V;
      sa.num_splits = args.swa_splits;

      err = launch_kernel_pdl(
          swa::swa_verify_fused_gqa3_kernel,
          dim3(swa::kSwaHkv, args.swa_splits, 1), dim3(swa::kSwaThreads), 0, stream, pdl, sa);
      toc(tm_swa);
    } else {
      tq_verify::TqVerifyArgs ta{};
      ta.projected = args.projected;
      ta.proj_stride = kVerifyKvqrTotalRows;
      ta.src_k = x_k;
      ta.src_v = x_v;
      ta.k_wproj = vd.k_wproj;
      ta.v_wproj = vd.v_wproj;
      ta.k_static_w = vd.k_sconv_w;
      ta.v_static_w = vd.v_sconv_w;
      ta.sw0 = vd.kv_sw0;
      ta.sw1 = vd.kv_sw1;
      ta.w_is_f32 = int(vd.kv_sconv_w_f32);
      ta.k_sconv_cache = vd.k_sconv_cache;
      ta.v_sconv_cache = vd.v_sconv_cache;
      ta.sc0 = vd.kv_sc0;
      ta.sc1 = vd.kv_sc1;
      ta.sconv_indices = args.sconv_indices;
      ta.sconv_mask = args.sconv_mask;
      ta.k_window = vd.k_window;
      ta.v_window = vd.v_window;
      ta.k_swb = vd.k_swb; ta.k_swt = vd.k_swt; ta.k_sww = vd.k_sww;
      ta.v_swb = vd.v_swb; ta.v_swt = vd.v_swt; ta.v_sww = vd.v_sww;
      ta.window_rows = args.window_rows;
      ta.q_scale = vd.q_scale;
      ta.r_scale = vd.r_scale;
      ta.scale_is_f32 = int(vd.qr_scale_f32);
      ta.rel_proj_T = vd.rel_proj_T;
      ta.signs = vd.tq_signs;
      ta.tq_words = vd.tq_words;
      ta.tq_scales = vd.tq_scales;
      ta.loc_to_pk = model.loc_to_pk;
      ta.pk_bitmap = model.pk_bitmap;
      ta.pk_hint = model.pk_hint;
      ta.pk_k_rot = vd.pk_k_rot;
      ta.pk_v_rot = vd.pk_v_rot;
      ta.pk_cap = model.pk_cap;
      ta.manage_pk = int(vd.manage_pk);
      ta.req_to_token = args.tq_req_to_token;
      ta.req_stride = args.tq_req_stride;
      ta.req_idx = args.tq_req_idx;
      ta.positions = args.positions;
      ta.seq_lens = args.seq_lens;
      ta.out_cache_loc = args.tq_out_cache_loc;
      ta.softmax_scale = model.softmax_scale;
      ta.qk_threshold = model.qk_threshold;
      ta.rel_threshold = model.rel_threshold;
      ta.clip_eps = model.clip_eps;
      ta.norm_eps = model.v_norm_eps;
      ta.tau_floor_rcp = model.tau_floor_rcp;
      ta.tau_alpha = model.tau_alpha;
      ta.part_o = args.attn_part_o;
      ta.part_m = args.attn_part_m;
      ta.part_l = args.attn_part_l;
      ta.split_cnt = args.attn_split_cnt;
      ta.out_bf16 = args.attn_out;
      ta.V = V;
      ta.num_splits = args.tq_splits;

      err = launch_kernel_pdl(
          tq_verify::tq_verify_fused_gqa3_kernel,
          dim3(tq_verify::kTqVerifyHkv, args.tq_splits, 1), dim3(tq_verify::kTqVerifyThreads),
          0, stream, pdl, ta);
      toc(tm_tq);
    }
    if (err != cudaSuccess) return err;

    // 2D. wo_ud + static W=4 attn_sconv4 verify (saves attn_window, read-only cache).
    tic();
    if (plugins != nullptr && plugins->wo_ud_sconv4_verify_b8 != nullptr) {
      err = plugins->wo_ud_sconv4_verify_b8(model, vd, args, pdl, stream);
    } else {
      if (!args.wo_raw) return cudaErrorInvalidValue;
      const Sconv4DecodeArgs dummy_sc{};
      if (model.wo_is_rg8) {
        const dim3 wo_grid(kVerifyD / 8, 1, 1); // 288 CTAs
        if (V == 1) {
          err = vd.pin_b5c_l2
              ? launch_kernel_pdl(b5c::b5c_rg8_lowm_kernel<false, 6, true, true>,
                                  wo_grid, dim3(6 * 32), 0, stream, pdl,
                                  vd.wo_words, vd.wo_scales, args.attn_out, dummy_sc,
                                  args.wo_raw, static_cast<float *>(nullptr), V, kVerifyD, kVerifyAttnDim, 0.0f)
              : launch_kernel_pdl(b5c::b5c_rg8_lowm_kernel<false, 6, false, true>,
                                  wo_grid, dim3(6 * 32), 0, stream, pdl,
                                  vd.wo_words, vd.wo_scales, args.attn_out, dummy_sc,
                                  args.wo_raw, static_cast<float *>(nullptr), V, kVerifyD, kVerifyAttnDim, 0.0f);
        } else {
          err = vd.pin_b5c_l2
              ? launch_kernel_pdl(b5c::b5c_rg8_lowm_kernel<false, 6, true, false>,
                                  wo_grid, dim3(6 * 32), 0, stream, pdl,
                                  vd.wo_words, vd.wo_scales, args.attn_out, dummy_sc,
                                  args.wo_raw, static_cast<float *>(nullptr), V, kVerifyD, kVerifyAttnDim, 0.0f)
              : launch_kernel_pdl(b5c::b5c_rg8_lowm_kernel<false, 6, false, false>,
                                  wo_grid, dim3(6 * 32), 0, stream, pdl,
                                  vd.wo_words, vd.wo_scales, args.attn_out, dummy_sc,
                                  args.wo_raw, static_cast<float *>(nullptr), V, kVerifyD, kVerifyAttnDim, 0.0f);
        }
      } else {
        const dim3 wo_grid(kVerifyD / 16, 1, 1); // 144 CTAs, cc4_count=24 divisible by 8!
        if (V == 1) {
          err = vd.pin_b5c_l2
              ? launch_kernel_pdl(b5c::b5c_hmma_linear_kernel<1, 8, true, true>,
                                  wo_grid, dim3(8 * 32), 0, stream, pdl,
                                  vd.wo_words, vd.wo_scales, args.attn_out,
                                  args.wo_raw, static_cast<float *>(nullptr), V, kVerifyD, kVerifyAttnDim, 0.0f, 0)
              : launch_kernel_pdl(b5c::b5c_hmma_linear_kernel<1, 8, false, true>,
                                  wo_grid, dim3(8 * 32), 0, stream, pdl,
                                  vd.wo_words, vd.wo_scales, args.attn_out,
                                  args.wo_raw, static_cast<float *>(nullptr), V, kVerifyD, kVerifyAttnDim, 0.0f, 0);
        } else {
          err = vd.pin_b5c_l2
              ? launch_kernel_pdl(b5c::b5c_hmma_linear_kernel<1, 8, true, false>,
                                  wo_grid, dim3(8 * 32), 0, stream, pdl,
                                  vd.wo_words, vd.wo_scales, args.attn_out,
                                  args.wo_raw, static_cast<float *>(nullptr), V, kVerifyD, kVerifyAttnDim, 0.0f, 0)
              : launch_kernel_pdl(b5c::b5c_hmma_linear_kernel<1, 8, false, false>,
                                  wo_grid, dim3(8 * 32), 0, stream, pdl,
                                  vd.wo_words, vd.wo_scales, args.attn_out,
                                  args.wo_raw, static_cast<float *>(nullptr), V, kVerifyD, kVerifyAttnDim, 0.0f, 0);
        }
      }
      if (err != cudaSuccess) return err;
      err = launch_kernel_pdl(
          verify_attn_sconv4_b8_kernel,
          dim3(kVerifyD / 128), dim3(128), 0, stream, pdl,
          args.wo_raw, vd.attn_sconv_w, vd.attn_sw0, vd.attn_sw1, int(vd.attn_sconv_w_f32),
          vd.attn_sconv_cache, vd.attn_sc0, vd.attn_sc1,
          args.sconv_indices, args.sconv_mask,
          vd.attn_window, vd.attn_wb, vd.attn_wt, vd.attn_ww, args.window_rows,
          model.sconv_scale, args.attention, V);
    }
    toc(tm_wo);
    if (err != cudaSuccess) return err;

    // 2E. Pre-MLP AttnRes + optional Loop Controller + RMSNorm + Router Top-8 + Quad Plan.
    tic();
    if (plugins != nullptr && plugins->pre_mlp_gate_plan_b8 != nullptr) {
      err = plugins->pre_mlp_gate_plan_b8(model, vd, args, pdl, stream);
    } else {
      if (!args.gate_logits || !args.gate_cnt) return cudaErrorInvalidValue;
      err = launch_kernel_pdl(
          verify_pre_mlp_norm_ctrl_b8_kernel,
          dim3(V), dim3(kVerifyBlock), 0, stream, pdl,
          args.h_slots,
          vd.mlp_blk_idx[0], vd.mlp_blk_idx[1], vd.mlp_blk_idx[2], vd.mlp_blk_idx[3],
          int(vd.mlp_n_stack), vd.attn_partial_idx,
          int(vd.mlp_is_boundary), int(vd.has_msg),
          args.attention, vd.mlp_q, args.mlp_msg_f32,
          vd.ctrl_down, vd.ctrl_gain, vd.ctrl_forget,
          vd.mlp_norm_w, model.attn_res_eps, vd.mlp_norm_eps,
          args.mlp_in, V);
      if (err != cudaSuccess) return err;

      err = b5c::launch_gate_topk(stream, pdl,
          args.mlp_in, vd.gate_w, vd.gate_bias,
          args.gate_logits, args.gate_cnt, args.topk_ids, args.topk_weights,
          vd.route_scale, V);
      if (err != cudaSuccess) return err;

      const bool oct = V >= 2 && V <= 8 && quad_splits == 72 &&
          (!plugins || (!plugins->moe_quad_gu_verify_b8 && !plugins->moe_quad_dn_sconv4_verify_b8));
      err = launch_kernel_pdl(
          oct ? trellis::trellis_build_quad_h2_plan_kernel<true> : trellis::trellis_build_quad_h2_plan_kernel<false>,
          dim3(oct ? trellis::sp72_plan_ctas(V) : 1), dim3(256), 0, stream, pdl,
          args.topk_ids, args.mlp_in, args.dedup_plan, V);
    }
    toc(tm_pre_mlp);
    if (err != cudaSuccess) return err;

    // 2F. Trellis MoE GU + DN + Combine + `mlp_sconv4_verify` + Residual -> h_slots[out_partial_idx].
    const uint16_t *prev_partial = vd.mlp_is_boundary
        ? nullptr : (args.h_slots + size_t(vd.attn_partial_idx) * slot_stride);
    uint16_t *out_partial = args.h_slots + size_t(vd.out_partial_idx) * slot_stride;

    tic();
    if (plugins != nullptr && plugins->moe_quad_gu_verify_b8 != nullptr) {
      err = plugins->moe_quad_gu_verify_b8(model, vd, args, quad_splits, pdl, stream);
    } else if (V == 1) {
      constexpr int kB1Splits = 72;
      err = launch_kernel_pdl(
          trellis::trellis_moe_b1_gu_h2_kernel,
          dim3(kVerifyTopK * kB1Splits), dim3(trellis::kLowMThreads),
          trellis::kLowMDynSmemBytes, stream, pdl,
          vd.gu_metas, args.topk_ids, args.dedup_plan->x_f16, model.h4_tables,
          args.moe_act, kB1Splits, vd.gate_cap, vd.up_cap);
    } else if (quad_splits == 72) {
      const int grid_ctas = V * kVerifyTopK * 72;
      err = launch_kernel_pdl(
          trellis::trellis_moe_quad_gu_h2_sp72_kernel<false>,
          dim3(grid_ctas), dim3(trellis::kB1Threads),
          trellis::kLowMDynSmemBytes, stream, pdl,
          vd.gu_metas, args.dedup_plan, args.dedup_plan->x_f16, model.h4_tables,
          args.moe_act, vd.gate_cap, vd.up_cap, mma_min);
    } else {
      const int grid_ctas = V * kVerifyTopK * quad_splits;
      err = launch_kernel_pdl(
          trellis::trellis_moe_quad_gu_h2_kernel,
          dim3(grid_ctas), dim3(trellis::kLowMThreads),
          trellis::kLowMDynSmemBytes, stream, pdl,
          vd.gu_metas, args.dedup_plan, args.dedup_plan->x_f16, model.h4_tables,
          args.moe_act, quad_splits, vd.gate_cap, vd.up_cap);
    }
    toc(tm_gu);
    if (err != cudaSuccess) return err;

    tic();
    if (plugins != nullptr && plugins->moe_quad_dn_sconv4_verify_b8 != nullptr) {
      err = plugins->moe_quad_dn_sconv4_verify_b8(
          model, vd, args, prev_partial, out_partial, quad_splits, pdl, stream);
    } else {
      if (!args.moe_routed) return cudaErrorInvalidValue;
      const Sconv4DecodeArgs dummy_sc{};
      if (V == 1) {
        constexpr int kB1Splits = 72;
        err = launch_kernel_pdl(
            trellis::trellis_moe_b1_dn_h2_kernel<false>,
            dim3(kVerifyTopK * kB1Splits), dim3(trellis::kLowMThreads),
            trellis::kLowMDynSmemBytes, stream, pdl,
            vd.dn_metas, args.topk_ids, args.topk_weights, args.moe_act, model.h4_tables,
            args.moe_routed, static_cast<float *>(nullptr), static_cast<uint32_t *>(nullptr),
            dummy_sc, static_cast<const uint16_t *>(nullptr), static_cast<const uint16_t *>(nullptr),
            static_cast<uint16_t *>(nullptr), kB1Splits);
      } else if (quad_splits == 72) {
        const int grid_ctas = V * kVerifyTopK * 72;
        err = launch_kernel_pdl(
            trellis::trellis_moe_quad_dn_h2_sp72_kernel<false>,
            dim3(grid_ctas), dim3(trellis::kB1Threads),
            trellis::kLowMDynSmemBytes, stream, pdl,
            vd.dn_metas, args.dedup_plan, args.topk_weights, args.moe_act, model.h4_tables,
            args.moe_routed, static_cast<float *>(nullptr), static_cast<uint32_t *>(nullptr),
            dummy_sc, static_cast<const uint16_t *>(nullptr), static_cast<const uint16_t *>(nullptr),
            static_cast<uint16_t *>(nullptr), mma_min);
      } else {
        const int grid_ctas = V * kVerifyTopK * quad_splits;
        err = launch_kernel_pdl(
            trellis::trellis_moe_quad_dn_h2_kernel<false>,
            dim3(grid_ctas), dim3(trellis::kLowMThreads),
            trellis::kLowMDynSmemBytes, stream, pdl,
            vd.dn_metas, args.dedup_plan, args.topk_weights, args.moe_act, model.h4_tables,
            args.moe_routed, static_cast<float *>(nullptr), static_cast<uint32_t *>(nullptr),
            dummy_sc, static_cast<const uint16_t *>(nullptr), static_cast<const uint16_t *>(nullptr),
            static_cast<uint16_t *>(nullptr), quad_splits);
      }
      if (err != cudaSuccess) return err;

      err = launch_kernel_pdl(
          verify_mlp_combine_sconv4_res_b8_kernel,
          dim3(kVerifyD / 128), dim3(128), 0, stream, pdl,
          args.moe_routed, vd.mlp_sconv_w, vd.mlp_sw0, vd.mlp_sw1, int(vd.mlp_sconv_w_f32),
          vd.mlp_sconv_cache, vd.mlp_sc0, vd.mlp_sc1,
          args.sconv_indices, args.sconv_mask,
          vd.mlp_window, vd.mlp_wb, vd.mlp_wt, vd.mlp_ww, args.window_rows,
          model.sconv_scale, args.attention, prev_partial, out_partial, V);
    }
    toc(tm_dn);
    if (err != cudaSuccess) return err;
  }

  // 3. Final AttnRes + Final RMSNorm (+ DSPARK capture visit == num_visits, e.g. 48!).
  tic();
  const int final_cap_slot = find_capture_slot(model, model.num_visits);
  uint16_t *final_aux_dst = (final_cap_slot >= 0 && args.out_aux_hidden != nullptr)
      ? (args.out_aux_hidden + size_t(final_cap_slot) * kVerifyD) : nullptr;
  err = launch_kernel_pdl(
      verify_final_norm_b8_kernel,
      dim3(V), dim3(kVerifyBlock), 0, stream, pdl,
      args.h_slots,
      model.final_blk_idx[0], model.final_blk_idx[1], model.final_blk_idx[2], model.final_blk_idx[3],
      int(model.final_n_stack), model.final_partial_idx,
      model.final_out_q, model.final_norm_w, model.attn_res_eps, model.final_norm_eps,
      args.out_hidden, final_aux_dst, aux_row_stride, V);
  toc(tm_final);
  if (profile_this) {
    const float tot = tm_embed + tm_pre_attn + tm_kvqr + tm_swa + tm_tq + tm_wo + tm_pre_mlp + tm_gu + tm_dn + tm_final;
    std::fprintf(stderr,
        "[VB8_TIMING #%d V=%d swa_sp=%d tq_sp=%d] total=%.3fms | embed=%.3f pre_attn=%.3f kvqr=%.3f swa=%.3f tq=%.3f wo=%.3f pre_mlp=%.3f moe_gu=%.3f moe_dn=%.3f final=%.3f\n",
        s_timing_printed++, V, args.swa_splits, args.tq_splits, tot,
        tm_embed, tm_pre_attn, tm_kvqr, tm_swa, tm_tq, tm_wo, tm_pre_mlp, tm_gu, tm_dn, tm_final);
    std::fflush(stderr);
    cudaEventDestroy(ev_a);
    cudaEventDestroy(ev_b);
  }
  if (err != cudaSuccess) return err;

  // 4. Optional fused b5c lm_head (+ softcap + vocab_mask_from).
  if ((args.out_logits_f32 != nullptr || args.out_logits_bf16 != nullptr) &&
      model.lm_head_words != nullptr && model.lm_head_scales != nullptr &&
      model.lm_head_padded_vocab > 0) {
    const int rg16 = (model.lm_head_padded_vocab + 15) / 16;
    if (V == 1) {
      err = launch_kernel_pdl(
          b5c::b5c_hmma_linear_kernel<1, 3, false, true>,
          dim3(rg16, 1, 1), dim3(3 * 32), 0, stream, pdl,
          model.lm_head_words, model.lm_head_scales, args.out_hidden,
          args.out_logits_bf16, args.out_logits_f32,
          V, model.lm_head_padded_vocab, kVerifyD,
          model.lm_head_softcap, model.lm_head_vocab_size);
    } else {
      err = launch_kernel_pdl(
          b5c::b5c_hmma_linear_kernel<1, 3, false, false>,
          dim3(rg16, 1, 1), dim3(3 * 32), 0, stream, pdl,
          model.lm_head_words, model.lm_head_scales, args.out_hidden,
          args.out_logits_bf16, args.out_logits_f32,
          V, model.lm_head_padded_vocab, kVerifyD,
          model.lm_head_softcap, model.lm_head_vocab_size);
    }
    if (err != cudaSuccess) return err;
  }

  return cudaSuccess;
}

#endif // __CUDACC__

} // namespace verify_b8
} // namespace sglang_trellis
