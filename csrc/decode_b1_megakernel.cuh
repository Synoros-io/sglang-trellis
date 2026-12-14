// SPDX-License-Identifier: FSL-1.1-ALv2
// Copyright 2026 Synoros
//
// 100%-Ours SM120 Provider Runtime for Inkling-2-Mini B=1 Decode (Zero SGLang Compute Modules).
// Provides BOTH:
//   1. `V2-Mega` (`inkling2_b1_decode_megakernel`): 1 persistent 564-CTA (188 SMs x 3 CTAs/SM,
//      192 threads = 6 warps, 32 KiB union SMEM) launch covering embed + embed_norm + all 48
//      visits (40 local SWA + 8 global TQ + loop controllers + routers + sconv4 + persistent
//      Trellis MoE) + final_attn_res_norm -> 2 CUDA launches total per token (with lm_head)!
//   2. `V2-Split2` (`inkling2_b1_visit_attn_to_router_kernel` + `trellis_moe_b1_fused_gu_dn_kernel`):
//      2 launches/visit (~98 launches/tok, zero SGLang compute modules) isolating Trellis MoE's
//      33.4 KiB / 94-reg envelope from the Attention-to-Router phases for instant silicon A/B.
//
// Cache coherence invariant: EVERY mutable inter-phase scratch buffer (`h_slots`, `x_qkv`,
// `projected`, `attn_out`, `attention`, `mlp_in`, `topk_*`, `ctrl_*`, `gate_logits`, `moe_act`,
// `dn_part`) uses L1-bypassing `.cg` loads/stores across GPU-scope acquire/release barriers.
// Read-only weights use `__ldg` / `ld_w_*` with `L2::evict_last` on pinned core layers 6..10
// and `L2::evict_first` on single-use streamed weights.

#pragma once

#include "trellis_common.cuh"
#include "b5c_kernels.cuh"
#include "trellis_moe_kernels.cuh"
#include "swa_decode_fused.cuh"
#include "tq_decode_fused.cuh"

namespace sglang_trellis {
namespace mega {

constexpr int kMegaThreads = 192; // 6 warps: 192 * 12 = 2304 exact, 3 CTAs/SM = 564 CTAs on 188 SMs
constexpr int kMegaWarps = 6;
constexpr int kMegaD = 2304;
constexpr int kMegaElems = 12;    // 192 * 12 = 2304 exact
constexpr float kMegaInvD = 1.0f / float(kMegaD);
constexpr int kMegaRank = 64;
constexpr int kMegaExperts = 128;
constexpr int kMegaTopK = 8;
constexpr int kMegaVisits = 48;
constexpr int kMegaHiddenSlots = 8;
constexpr int kKvqrB5cRg16 = 536;
constexpr int kKvqrSinkRows = 24;
constexpr int kKvqrTotalRows = kKvqrB5cRg16 * 16 + kKvqrSinkRows; // 8600
constexpr int kKvqrCtas = kKvqrB5cRg16 + (kKvqrSinkRows / b5c::kSinkRowsPerCta); // 542
constexpr int kWoRg8Ctas = kMegaD / 8; // 288
constexpr size_t kMegaDynSmemBytes = trellis::kLowMDynSmemBytes; // 32,768 B union SMEM

// ---------------------------------------------------------------------------
// 1. Static Model/Visit Descriptors & Per-Step Runtime Arguments
// ---------------------------------------------------------------------------
struct VisitDescB1 {
  uint8_t is_local;           // 1 = local SWA, 0 = global TQ
  uint8_t has_msg;            // 1 = loop core pass 1/2 (messages != None)
  uint8_t attn_n_stack;       // 0..4
  uint8_t attn_blk_idx[4];    // indices into h_slots[0..7]
  uint8_t attn_partial_idx;   // index into h_slots[0..7]
  uint8_t msg_prev_idx[2];    // indices into h_slots[0..7] (valid when has_msg)
  uint8_t mlp_is_boundary;    // 1 if layer_id % 6 == 0
  uint8_t mlp_n_stack;        // 1..4
  uint8_t mlp_blk_idx[4];     // indices into h_slots[0..7]
  uint8_t out_partial_idx;    // destination slot into h_slots[0..7]
  uint8_t pin_b5c_l2;         // 1 if core layer 6..10 (L2::evict_last on kvqr & wo_ud)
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

  // Attention weights & per-visit caches:
  const void *k_sconv_w;      // [1024, 4] (local) or [4, 1024] (global)
  const void *v_sconv_w;
  int64_t kv_sw0, kv_sw1;
  uint16_t *k_sconv_cache;
  uint16_t *v_sconv_cache;
  int64_t kv_sc0, kv_sc1;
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

  // wo_ud (b5c RG8) + attn_sconv4:
  const uint32_t *wo_words;
  const uint32_t *wo_scales;
  const void *attn_sconv_w;
  int64_t attn_sw0, attn_sw1;
  uint16_t *attn_sconv_cache;
  int64_t attn_sc0, attn_sc1;

  // Router + Trellis MoE + mlp_sconv4:
  const uint16_t *gate_w;     // [128, 2304] BF16
  const float *gate_bias;     // [128] FP32 (nullable)
  float route_scale;
  float gate_cap;
  float up_cap;
  const trellis::TrellisExpertMeta *gu_metas;
  const trellis::TrellisExpertMeta *dn_metas;
  const void *mlp_sconv_w;
  int64_t mlp_sw0, mlp_sw1;
  uint16_t *mlp_sconv_cache;
  int64_t mlp_sc0, mlp_sc1;
};

struct DecodeB1ModelDesc {
  const uint16_t *embed_w;      // [padded_vocab, 2304] BF16
  const uint16_t *embed_norm_w; // [2304] BF16
  float embed_norm_eps;
  const float *final_out_q;     // [2304] FP32
  const uint16_t *final_norm_w; // [2304] BF16
  float final_norm_eps;
  uint8_t final_n_stack;        // 0..4
  uint8_t final_blk_idx[4];
  uint8_t final_partial_idx;
  uint8_t _pad[2];

  const trellis::TrellisH4Tables *h4_tables;
  const float *tbl2_f32;
  const float *tbl3_f32;
  const float *tbl4_f32;
  const float *tbl5_f32;

  int32_t *loc_to_pk;
  uint32_t *pk_bitmap;
  uint32_t *pk_hint;
  int pk_cap;

  float softmax_scale;
  float qk_threshold;
  float rel_threshold;
  float clip_eps;
  float v_norm_eps;
  float attn_res_eps;
  float sconv_scale;            // 5^(-0.5)
  float tau_floor_rcp;          // 1.0f / 8192.0f
  float tau_alpha;              // 0.1f
  int window_size;              // 1023
  int num_visits;               // 48

  VisitDescB1 visits[kMegaVisits];
};

static_assert(sizeof(DecodeB1ModelDesc) <= 60000,
              "DecodeB1ModelDesc must fit inside 64 KiB SM120 __constant__ memory");

#ifdef __CUDACC__
__constant__ DecodeB1ModelDesc c_mega_model;
#endif

struct DecodeB1RuntimeArgs {
  // Per-step dynamic SGLang input/cache metadata pointers (passed by value in c[0x0], 0 GPRs!):
  const void *input_ids;          // [1] int32 or int64
  const int64_t *positions;       // [1]
  const int32_t *seq_lens;        // [1]
  const int32_t *swa_page_table;  // [1, swa_page_table_stride]
  const void *swa_write_locs;     // [1] int32 or int64
  const int32_t *tq_req_to_token; // [max_reqs, tq_req_stride]
  const int32_t *tq_req_idx;      // [1]
  const int64_t *tq_out_cache_loc;// [1]
  const int64_t *sconv_indices;   // [1]
  const uint8_t *sconv_mask;      // [1]
  const uint8_t *track_mask;      // [1] or nullptr
  const int64_t *track_indices;   // [1] or nullptr
  // Preallocated L2-coherent scratch buffers on GPU:
  uint16_t *h_slots;              // [8, 2304] BF16
  uint16_t *x_qkv;                // [3, 2304] BF16
  uint16_t *projected;            // [8608] BF16
  uint16_t *attn_out;             // [3072] BF16
  uint16_t *attention;            // [2304] BF16
  uint16_t *mlp_in;               // [2304] BF16
  float *topk_weights;            // [8] FP32
  int32_t *topk_ids;              // [8] int32
  uint16_t *moe_act;              // [8, 1152] BF16
  float *moe_dn_part;             // [72 * 8 * 32] FP32
  uint32_t *moe_dn_cnt;           // [72] uint32 (zeroed, self-reset)
  uint32_t *moe_slot_bar;         // [16] uint32 (zeroed, self-reset)
  float *attn_part_o;             // [64 * 24 * 128] FP32
  float *attn_part_m;             // [64 * 24] FP32
  float *attn_part_l;             // [64 * 24] FP32
  uint32_t *attn_split_cnt;       // [8] uint32 (zeroed, self-reset)
  float *ctrl_mix_f32;            // [3, 2304] FP32
  float *ctrl_msg_f32;            // [4, 2304] FP32
  float *ctrl_merged_f32;         // [3, 2304] FP32
  float *ctrl_sq_part;            // [768] FP32
  float *gate_logits;             // [128] FP32
  uint32_t *grid_bar;             // [4] uint32: [0]=cnt,[1]=sense,[2]=gate_cnt,[3]=unused
  uint16_t *out_hidden;           // [1, 2304] BF16
  // Compact scalar metadata (packed to minimize SMEM footprint):
  int swa_page_table_stride;
  int swa_page_size;
  int tq_req_stride;
  uint8_t input_ids_is_i32;
  uint8_t swa_write_locs_is_i32;
  uint8_t swa_splits;             // 8 * swa_splits <= grid_ctas
  uint8_t tq_splits;              // 8 * tq_splits <= grid_ctas
};

// ---------------------------------------------------------------------------
// 2. Device Math, Barrier, Norm/Controller & Fixed-B=1 b5c Helpers (192 thr)
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

__device__ __forceinline__ float mega_rsqrt(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float mega_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float mega_warp_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  return __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
}

__device__ __forceinline__ float mega_block_sum6(float v, float s_w[kMegaWarps], int warp, int lane) {
  v = mega_warp_sum(v);
  if (lane == 0) s_w[warp] = v;
  __syncthreads();
  if (warp == 0) {
    const float tot = mega_warp_sum((lane < kMegaWarps) ? s_w[lane] : 0.0f);
    if (lane == 0) s_w[0] = tot;
  }
  __syncthreads();
  const float res = s_w[0];
  __syncthreads();
  return res;
}

// Sense-reversing GPU-scope barrier using SMEM sense (`s_sense`) so zero GPRs stay live across phases!
__device__ __forceinline__ void mega_grid_barrier_smem(
    uint32_t *__restrict__ grid_bar,
    uint32_t *s_sense)
{
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t next_sense = (*s_sense) ^ 1u;
    *s_sense = next_sense;
    fence_acq_rel_gpu();
    const uint32_t prev = atom_acq_rel_add_u32(grid_bar + 0, 1u);
    if (prev == uint32_t(gridDim.x - 1u)) {
      st_global_rel_u32(grid_bar + 0, 0u);
      fence_acq_rel_gpu();
      st_global_rel_u32(grid_bar + 1, next_sense);
    } else {
      while (ld_global_acq_u32(grid_bar + 1) != next_sense) {}
    }
  }
  __syncthreads();
}

// 0-instruction compiler barrier on a pointer to prevent LICM hoisting across megakernel phases.
template <typename T>
__device__ __forceinline__ const T *mega_no_licm(const T *p) {
  asm volatile("" : "+l"(p));
  return p;
}

// 192-thread (12 elems/thr exact) L2-coherent AttnRes mix across `n_stack` blocks (0..4) +
// `partial` (+ optional `addend`). Matches SGLang `norm_ctrl_sm120.cuh` bit-for-bit.
__device__ __forceinline__ void mega_attn_res_mix_192(
    const uint16_t *__restrict__ h_slots,
    const uint8_t blk_idx[4],
    int n_stack,
    const uint16_t *__restrict__ partial,
    const uint16_t *__restrict__ addend,
    const float *__restrict__ query,
    float eps,
    float (&mix)[kMegaElems],
    float s_red[kMegaWarps][10],
    float s_weights[6],
    int tid, int warp, int lane)
{
  if (n_stack == 0) {
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const int d = tid + i * kMegaThreads;
      float x = bf16_to_f32(ld_global_cg_u16(partial + d));
      if (addend != nullptr) x = __fadd_rn(x, bf16_to_f32(ld_global_cg_u16(addend + d)));
      mix[i] = x;
    }
    return;
  }

  const int n_src = n_stack + 1;
  float qv[kMegaElems];
  #pragma unroll
  for (int i = 0; i < kMegaElems; ++i) qv[i] = __ldg(query + tid + i * kMegaThreads);

  #pragma unroll 1
  for (int n = 0; n < n_stack; ++n) {
    const uint16_t *src = h_slots + size_t(blk_idx[n]) * kMegaD;
    float sq = 0.0f, dp = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const float x = bf16_to_f32(ld_global_cg_u16(src + tid + i * kMegaThreads));
      sq += x * x;
      dp += qv[i] * x;
    }
    const float vs = mega_warp_sum(sq);
    const float vd = mega_warp_sum(dp);
    if (lane == 0) {
      s_red[warp][n] = vs;
      s_red[warp][n_src + n] = vd;
    }
  }
  {
    float sq = 0.0f, dp = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const int d = tid + i * kMegaThreads;
      float x = bf16_to_f32(ld_global_cg_u16(partial + d));
      if (addend != nullptr) x = __fadd_rn(x, bf16_to_f32(ld_global_cg_u16(addend + d)));
      sq += x * x;
      dp += qv[i] * x;
    }
    const float vs = mega_warp_sum(sq);
    const float vd = mega_warp_sum(dp);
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
      const float vs = mega_warp_sum((lane < kMegaWarps) ? s_red[lane][n] : 0.0f);
      const float ir = mega_rsqrt(__fadd_rn(__fmul_rn(vs, kMegaInvD), eps));
      const float vd = mega_warp_sum((lane < kMegaWarps) ? s_red[lane][n_src + n] : 0.0f);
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
      for (int n = 0; n < n_src; ++n) {
        const float ex = expf(s_red[0][n] - max_l);
        s_weights[n] = ex * s_weights[n];
        sum_e += ex;
      }
      s_weights[n_src] = mega_rcp(sum_e);
    }
  }
  __syncthreads();

  const float wl = s_weights[n_stack];
  #pragma unroll
  for (int i = 0; i < kMegaElems; ++i) {
    const int d = tid + i * kMegaThreads;
    float x = bf16_to_f32(ld_global_cg_u16(partial + d));
    if (addend != nullptr) x = __fadd_rn(x, bf16_to_f32(ld_global_cg_u16(addend + d)));
    mix[i] = wl * x;
  }
  #pragma unroll 1
  for (int n = 0; n < n_stack; ++n) {
    const uint16_t *src = h_slots + size_t(blk_idx[n]) * kMegaD;
    const float wn = s_weights[n];
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      mix[i] += wn * bf16_to_f32(ld_global_cg_u16(src + tid + i * kMegaThreads));
    }
  }
  const float inv_sum = s_weights[n_src];
  #pragma unroll
  for (int i = 0; i < kMegaElems; ++i) mix[i] *= inv_sum;
  __syncthreads();
}

// 192-thread L2-coherent 2-block cross-pass message mix (`prev0`, `prev1`, `cross_q`).
__device__ __forceinline__ void mega_cross_msg_192(
    const uint16_t *__restrict__ prev0,
    const uint16_t *__restrict__ prev1,
    const float *__restrict__ cross_q,
    float eps,
    float (&msg)[kMegaElems],
    float s_red[kMegaWarps][10],
    float s_w[6],
    int tid, int warp, int lane)
{
  float sq0 = 0.0f, sq1 = 0.0f, a = 0.0f, b = 0.0f;
  #pragma unroll
  for (int i = 0; i < kMegaElems; ++i) {
    const int d = tid + i * kMegaThreads;
    const float qv = __ldg(cross_q + d);
    const float v0 = bf16_to_f32(ld_global_cg_u16(prev0 + d));
    const float v1 = bf16_to_f32(ld_global_cg_u16(prev1 + d));
    sq0 += v0 * v0;
    sq1 += v1 * v1;
    a += qv * v0;
    b += qv * v1;
  }
  sq0 = mega_warp_sum(sq0);
  sq1 = mega_warp_sum(sq1);
  a = mega_warp_sum(a);
  b = mega_warp_sum(b);
  if (lane == 0) {
    s_red[warp][0] = sq0; s_red[warp][1] = sq1;
    s_red[warp][2] = a;   s_red[warp][3] = b;
  }
  __syncthreads();
  if (warp == 0) {
    const float v0 = mega_warp_sum((lane < kMegaWarps) ? s_red[lane][0] : 0.0f);
    const float v1 = mega_warp_sum((lane < kMegaWarps) ? s_red[lane][1] : 0.0f);
    const float inv0 = mega_rsqrt(__fadd_rn(__fmul_rn(v0, kMegaInvD), eps));
    const float inv1 = mega_rsqrt(__fadd_rn(__fmul_rn(v1, kMegaInvD), eps));
    const float l0 = mega_warp_sum((lane < kMegaWarps) ? s_red[lane][2] : 0.0f) * inv0;
    const float l1 = mega_warp_sum((lane < kMegaWarps) ? s_red[lane][3] : 0.0f) * inv1;
    if (lane == 0) {
      const float ml = fmaxf(l0, l1);
      const float e0 = expf(l0 - ml);
      const float e1 = expf(l1 - ml);
      s_w[0] = e0 * inv0;
      s_w[1] = e1 * inv1;
      s_w[2] = mega_rcp(e0 + e1);
    }
  }
  __syncthreads();
  const float w0 = s_w[0], w1 = s_w[1], inv_s = s_w[2];
  #pragma unroll
  for (int i = 0; i < kMegaElems; ++i) {
    const int d = tid + i * kMegaThreads;
    const float v0 = bf16_to_f32(ld_global_cg_u16(prev0 + d));
    const float v1 = bf16_to_f32(ld_global_cg_u16(prev1 + d));
    msg[i] = (w0 * v0 + w1 * v1) * inv_s;
  }
  __syncthreads();
}

// 192-thread SMEM-x dot with global BF16 row of length `N_VECS * 8` (N_VECS = 144 or 288).
template <int N_VECS>
__device__ __forceinline__ float mega_dot_smem_gmem_192(
    const uint16_t *__restrict__ s_x,
    const uint16_t *__restrict__ w_row,
    float s_w[kMegaWarps],
    int tid, int warp, int lane)
{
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
  if constexpr (N_VECS == 288) {
    acc_v4(x4[tid], ld_w_v4<false>(reinterpret_cast<const uint32_t *>(w4 + tid)));
    if (tid < 96) {
      acc_v4(x4[192 + tid], ld_w_v4<false>(reinterpret_cast<const uint32_t *>(w4 + 192 + tid)));
    }
  } else {
    if (tid < N_VECS) {
      acc_v4(x4[tid], ld_w_v4<false>(reinterpret_cast<const uint32_t *>(w4 + tid)));
    }
  }
  return mega_block_sum6(acc, s_w, warp, lane);
}

// Exact Inkling-2 `_logsigmoid_renorm8` top-8 selection (coherent `.cg` writes to out_weights/ids).
__device__ __forceinline__ void mega_finish_topk8_warp0(
    const float *__restrict__ gate_logits,
    const float *__restrict__ gate_bias,
    float route_scale,
    float *__restrict__ out_weights,
    int32_t *__restrict__ out_ids,
    int lane)
{
  float raw[4], scr[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = lane + j * 32;
    const float l = ld_global_cg_f32(gate_logits + e);
    const float sig = mega_rcp(1.0f + expf(-l));
    raw[j] = sig;
    scr[j] = (gate_bias != nullptr) ? (sig + __ldg(gate_bias + e)) : sig;
  }

  float sel_w[kMegaTopK];
  int32_t sel_e[kMegaTopK];
  float w_sum = 0.0f;

  #pragma unroll
  for (int k = 0; k < kMegaTopK; ++k) {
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
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lane + j * 32 == my_e) scr[j] = -INFINITY;
    }
  }

  if (lane == 0) {
    const float inv_s = (w_sum > 0.0f) ? __fmul_rn(route_scale, mega_rcp(w_sum)) : 0.0f;
    #pragma unroll
    for (int k = 0; k < kMegaTopK; ++k) {
      st_global_cg_f32(out_weights + k, sel_w[k] * inv_s);
      st_global_cg_i32(out_ids + k, sel_e[k]);
    }
  }
}

// Fixed B=1 b5c RG16 HMMA step reading X directly from SMEM `s_x[2304]` (0 global X loads!).
__device__ __forceinline__ void mega_b5c_hmma_1chunk_smem_b1(
    uint4 a0, uint4 a1,
    uint32_t sc_lane_pair, int c_sub,
    const uint16_t *__restrict__ s_x,
    int cc,
    float4 &acc,
    int lane)
{
  const int grp = lane >> 2;
  const int tg = lane & 3;
  const uint32_t sc_u = __shfl_sync(0xFFFFFFFFu, sc_lane_pair, (grp << 2) | c_sub);
  const float2 sc = f16x2_to_f32x2(sc_u);
  const int col = cc * 32 + 2 * tg;
  uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
  if (grp == 0) {
    const uint16_t *xr = s_x + col;
    b00 = *reinterpret_cast<const uint32_t *>(xr + 0);
    b01 = *reinterpret_cast<const uint32_t *>(xr + 8);
    b10 = *reinterpret_cast<const uint32_t *>(xr + 16);
    b11 = *reinterpret_cast<const uint32_t *>(xr + 24);
  }
  float4 t = {0.0f, 0.0f, 0.0f, 0.0f};
  b5c::mma_bf16_m16n8k16(t, a0, b00, b01);
  b5c::mma_bf16_m16n8k16(t, a1, b10, b11);
  acc.x = fmaf(t.x, sc.x, acc.x);
  acc.z = fmaf(t.z, sc.y, acc.z);
}

template <bool L2_LAST>
__device__ __forceinline__ void mega_b5c_kvqr_b1_body(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ sink_w,
    const uint16_t *__restrict__ s_x,
    uint16_t *__restrict__ out_projected,
    float s_red[kMegaWarps][16],
    int rg, int tid, int warp, int lane)
{
  constexpr int kCols = kMegaD;          // 2304
  constexpr int kChunks = kCols / 32;    // 72
  constexpr int kCc4 = kChunks / 4;      // 18 (18 / 6 warps = 3 exact!)
  if (rg < kKvqrB5cRg16) {
    const uint32_t *w_rg = words + size_t(rg) * kCc4 * b5c::kB5cWordsPerBlock;
    const uint32_t *s_rg = scales + size_t(rg) * kCc4 * b5c::kB5cScalesPerBlock;
    int c4 = warp;
    uint4 w01 = ld_w_v4<L2_LAST>(w_rg + size_t(c4) * b5c::kB5cWordsPerBlock + lane * 4);
    uint4 w23 = ld_w_v4<L2_LAST>(w_rg + size_t(c4) * b5c::kB5cWordsPerBlock + 128 + lane * 4);
    uint2 w4p = ld_w_v2<L2_LAST>(w_rg + size_t(c4) * b5c::kB5cWordsPerBlock + 256 + lane * 2);
    uint32_t sc_p = ld_w_u32<L2_LAST>(s_rg + size_t(c4) * b5c::kB5cScalesPerBlock + lane);
    float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (; c4 < kCc4; c4 += kMegaWarps) {
      const int nc4 = c4 + kMegaWarps;
      uint4 nw01 = {}, nw23 = {};
      uint2 nw4p = {};
      uint32_t nsc_p = 0u;
      if (nc4 < kCc4) {
        const uint32_t *nwb = w_rg + size_t(nc4) * b5c::kB5cWordsPerBlock;
        nw01 = ld_w_v4<L2_LAST>(nwb + lane * 4);
        nw23 = ld_w_v4<L2_LAST>(nwb + 128 + lane * 4);
        nw4p = ld_w_v2<L2_LAST>(nwb + 256 + lane * 2);
        nsc_p = ld_w_u32<L2_LAST>(s_rg + size_t(nc4) * b5c::kB5cScalesPerBlock + lane);
      }
      uint4 a0, a1;
      b5c::unpack_dual_chunk0(w01.x, w01.y, w01.z, a0, a1);
      mega_b5c_hmma_1chunk_smem_b1(a0, a1, sc_p, 0, s_x, c4 * 4 + 0, acc, lane);
      b5c::unpack_dual_chunk1(w01.z, w01.w, w4p.x, a0, a1);
      mega_b5c_hmma_1chunk_smem_b1(a0, a1, sc_p, 1, s_x, c4 * 4 + 1, acc, lane);
      b5c::unpack_dual_chunk0(w23.x, w23.y, w23.z, a0, a1);
      mega_b5c_hmma_1chunk_smem_b1(a0, a1, sc_p, 2, s_x, c4 * 4 + 2, acc, lane);
      b5c::unpack_dual_chunk1(w23.z, w23.w, w4p.y, a0, a1);
      mega_b5c_hmma_1chunk_smem_b1(a0, a1, sc_p, 3, s_x, c4 * 4 + 3, acc, lane);
      w01 = nw01; w23 = nw23; w4p = nw4p; sc_p = nsc_p;
    }

    const int grp = lane >> 2;
    const int tg = lane & 3;
    if (tg == 0) {
      s_red[warp][grp]     = acc.x;
      s_red[warp][grp + 8] = acc.z;
    }
    __syncthreads();
    if (tid < 16) {
      float s = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]))
              + (s_red[4][tid] + s_red[5][tid]);
      st_global_cg_u16(out_projected + rg * 16 + tid, f32_to_bf16(s));
    }
  } else {
    // Coalesced LDG.128 BF16 sink path: 4 rows/CTA -> 6 CTAs for 24 sink rows!
    const int s_base = (rg - kKvqrB5cRg16) * b5c::kSinkRowsPerCta;
    const uint4 *x4 = reinterpret_cast<const uint4 *>(s_x);
    float sum[b5c::kSinkRowsPerCta] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int vi = tid; vi < 288; vi += kMegaThreads) {
      const uint4 xv = x4[vi];
      const float2 x0 = bf16x2_to_f32x2(xv.x), x1 = bf16x2_to_f32x2(xv.y);
      const float2 x2 = bf16x2_to_f32x2(xv.z), x3 = bf16x2_to_f32x2(xv.w);
      #pragma unroll
      for (int r = 0; r < b5c::kSinkRowsPerCta; ++r) {
        const uint4 wv = ld_w_v4<L2_LAST>(
            reinterpret_cast<const uint4 *>(sink_w + size_t(s_base + r) * kCols) + vi);
        const float2 w0 = bf16x2_to_f32x2(wv.x), w1 = bf16x2_to_f32x2(wv.y);
        const float2 w2 = bf16x2_to_f32x2(wv.z), w3 = bf16x2_to_f32x2(wv.w);
        sum[r] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, sum[r]));
        sum[r] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, sum[r]));
        sum[r] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, sum[r]));
        sum[r] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, sum[r]));
      }
    }
    #pragma unroll
    for (int r = 0; r < b5c::kSinkRowsPerCta; ++r) {
      const float ws = mega_warp_sum(sum[r]);
      if (lane == 0) s_red[warp][r] = ws;
    }
    __syncthreads();
    if (tid < b5c::kSinkRowsPerCta) {
      const float tot = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]))
                      + (s_red[4][tid] + s_red[5][tid]);
      st_global_cg_u16(out_projected + kKvqrB5cRg16 * 16 + s_base + tid, f32_to_bf16(tot));
    }
  }
}

// Fixed B=1 b5c RG8 wo_ud + static attn_sconv4 reading X from SMEM `s_x[3072]`.
template <bool L2_LAST>
__device__ __forceinline__ void mega_b5c_wo_sconv_b1_body(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ s_x,
    const Sconv4DecodeArgs &sconv,
    uint16_t *__restrict__ out_attention,
    float s_red[kMegaWarps][8],
    int rg, int tid, int warp, int lane)
{
  constexpr int kCols = 3072;
  constexpr int kCc4 = (kCols / 32) / 4; // 24 (24 / 6 warps = 4 exact!)
  const int grp = lane >> 2;
  const int tg = lane & 3;
  const uint32_t *w_rg = words + size_t(rg) * kCc4 * b5c::kB5cRg8WordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * kCc4 * b5c::kB5cRg8ScalesPerBlock;

  int c4 = warp;
  uint4 w0123 = ld_w_v4<L2_LAST>(w_rg + size_t(c4) * b5c::kB5cRg8WordsPerBlock + lane * 4);
  uint32_t w4 = ld_w_u32<L2_LAST>(w_rg + size_t(c4) * b5c::kB5cRg8WordsPerBlock + 128 + lane);
  uint4 sc4 = ld_w_v4<L2_LAST>(s_rg + size_t(c4) * b5c::kB5cRg8ScalesPerBlock + tg * 4);
  float2 acc = {0.0f, 0.0f};

  auto run_1chunk = [&](uint4 b_q, uint32_t sc_u, int cc) {
    const float2 sc = f16x2_to_f32x2(sc_u);
    uint4 a0 = {0u, 0u, 0u, 0u}, a1 = {0u, 0u, 0u, 0u};
    if (grp == 0) {
      const uint16_t *xr = s_x + cc * 32 + 2 * tg;
      a0.x = *reinterpret_cast<const uint32_t *>(xr + 0);
      a0.z = *reinterpret_cast<const uint32_t *>(xr + 8);
      a1.x = *reinterpret_cast<const uint32_t *>(xr + 16);
      a1.z = *reinterpret_cast<const uint32_t *>(xr + 24);
    }
    float4 t = {0.0f, 0.0f, 0.0f, 0.0f};
    b5c::mma_bf16_m16n8k16(t, a0, b_q.x, b_q.y);
    b5c::mma_bf16_m16n8k16(t, a1, b_q.z, b_q.w);
    acc.x = fmaf(t.x, sc.x, acc.x);
    acc.y = fmaf(t.y, sc.y, acc.y);
  };

  #pragma unroll 1
  for (; c4 < kCc4; c4 += kMegaWarps) {
    const int nc4 = c4 + kMegaWarps;
    uint4 nw0123 = {};
    uint32_t nw4 = 0u;
    uint4 nsc4 = {};
    if (nc4 < kCc4) {
      const uint32_t *nwb = w_rg + size_t(nc4) * b5c::kB5cRg8WordsPerBlock;
      nw0123 = ld_w_v4<L2_LAST>(nwb + lane * 4);
      nw4 = ld_w_u32<L2_LAST>(nwb + 128 + lane);
      nsc4 = ld_w_v4<L2_LAST>(s_rg + size_t(nc4) * b5c::kB5cRg8ScalesPerBlock + tg * 4);
    }
    uint4 b0, b1;
    b5c::unpack_dual_chunk0(w0123.x, w0123.y, w0123.z, b0, b1);
    run_1chunk(b0, sc4.x, c4 * 4 + 0);
    run_1chunk(b1, sc4.y, c4 * 4 + 1);
    b5c::unpack_dual_chunk1(w0123.z, w0123.w, w4, b0, b1);
    run_1chunk(b0, sc4.z, c4 * 4 + 2);
    run_1chunk(b1, sc4.w, c4 * 4 + 3);
    w0123 = nw0123; w4 = nw4; sc4 = nsc4;
  }

  if (grp == 0) {
    s_red[warp][2 * tg + 0] = acc.x;
    s_red[warp][2 * tg + 1] = acc.y;
  }
  __syncthreads();
  if (tid < 8) {
    const float s = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]))
                  + (s_red[4][tid] + s_red[5][tid]);
    const int gr = rg * 8 + tid;
    const float conv_v = apply_static_sconv4_decode(sconv, 0, gr, f32_to_bf16(s));
    st_global_cg_u16(out_attention + gr, f32_to_bf16(conv_v));
  }
}

// ---------------------------------------------------------------------------
// 3. Shared Per-Visit Attention-to-Router Phase Sequence (Used by V2-Mega & V2-Split2!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mega_run_embed_prologue(
    const DecodeB1RuntimeArgs &args,
    float s_w[kMegaWarps],
    int bid, int tid, int warp, int lane)
{
  if (bid != 0) return;
  const int64_t tok_id = args.input_ids_is_i32
      ? int64_t(static_cast<const int32_t *>(args.input_ids)[0])
      : static_cast<const int64_t *>(args.input_ids)[0];
  const uint16_t *erow = c_mega_model.embed_w + size_t(tok_id) * kMegaD;
  float x[kMegaElems];
  float sq = 0.0f;
  #pragma unroll
  for (int i = 0; i < kMegaElems; ++i) {
    const float v = bf16_to_f32(__ldg(erow + tid + i * kMegaThreads));
    x[i] = v;
    sq = __fadd_rn(sq, __fmul_rn(v, v));
  }
  const float tot = mega_block_sum6(sq, s_w, warp, lane);
  const float rstd = mega_rsqrt(__fadd_rn(__fmul_rn(tot, kMegaInvD), c_mega_model.embed_norm_eps));
  uint16_t *dst = args.h_slots; // slot 0
  #pragma unroll
  for (int i = 0; i < kMegaElems; ++i) {
    const int d = tid + i * kMegaThreads;
    const float w = bf16_to_f32(__ldg(c_mega_model.embed_norm_w + d));
    st_global_cg_u16(dst + d, f32_to_bf16(__fmul_rn(__fmul_rn(x[i], rstd), w)));
  }
}

__device__ __forceinline__ void mega_run_final_norm_epilogue(
    const DecodeB1RuntimeArgs &args,
    float s_red[kMegaWarps][10],
    float s_w[6],
    int bid, int tid, int warp, int lane)
{
  if (bid != 0) return;
  float mix[kMegaElems];
  mega_attn_res_mix_192(
      args.h_slots, c_mega_model.final_blk_idx, int(c_mega_model.final_n_stack),
      args.h_slots + size_t(c_mega_model.final_partial_idx) * kMegaD,
      nullptr, c_mega_model.final_out_q, c_mega_model.attn_res_eps, mix, s_red, s_w, tid, warp, lane);
  float sq = 0.0f;
  #pragma unroll
  for (int i = 0; i < kMegaElems; ++i) sq = __fadd_rn(sq, __fmul_rn(mix[i], mix[i]));
  const float tot = mega_block_sum6(sq, s_w, warp, lane);
  const float rstd = mega_rsqrt(__fadd_rn(__fmul_rn(tot, kMegaInvD), c_mega_model.final_norm_eps));
  #pragma unroll
  for (int i = 0; i < kMegaElems; ++i) {
    const int d = tid + i * kMegaThreads;
    const float w = bf16_to_f32(__ldg(c_mega_model.final_norm_w + d));
    args.out_hidden[d] = f32_to_bf16(__fmul_rn(__fmul_rn(mix[i], rstd), w));
  }
}

// ---------------------------------------------------------------------------
// 3. Shared Loop-Variant Anchors & 12-State Machine Engine (V2-Mega)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int mega_case_tid(int dep) {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t) : "r"(dep));
  return t;
}
__device__ __forceinline__ int mega_case_bid(int dep) {
  int b;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b) : "r"(dep));
  return b;
}
__device__ __forceinline__ int mega_case_gridn(int dep) {
  int g;
  asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(g) : "r"(dep));
  return g;
}

enum MegaPhase : int {
  kPhEmbed     = 0,
  kPhA1Down    = 1,
  kPhA1Up      = 2,
  kPhA2Kvqr    = 3,
  kPhCSwa      = 4,
  kPhCTq       = 5,
  kPhDWo       = 6,
  kPhE1Down    = 7,
  kPhE1Up      = 8,
  kPhE2Router  = 9,
  kPhFMoE      = 10,
  kPhFinalNorm = 11,
  kPhDone      = 12,
};

__device__ __forceinline__ int mega_visit_entry_phase(int v) {
  return c_mega_model.visits[v].has_msg ? kPhA1Down : kPhA2Kvqr;
}

// Reusable phase building blocks (used by BOTH V2-Mega and V2-Split2!).
__device__ __forceinline__ void mega_phase_a1_down(
    const DecodeB1RuntimeArgs &args,
    const VisitDescB1 &vd,
    uint8_t *s_dyn,
    int bid, int tid, int warp, int lane)
{
  if (bid >= 384) return;
  struct LoopSmem {
    uint16_t s_cat[2 * kMegaD]; // 9,216 B
    float s_h[kMegaRank];       //   256 B
    float s_red[kMegaWarps][10];//   240 B
    float s_w[6];               //    24 B
  };
  auto &ls = *reinterpret_cast<LoopSmem *>(s_dyn);
  const int s = bid >> 7;        // 0..2
  const int r = (bid >> 1) & 63; // 0..63
  const int kh = bid & 1;        // 0=mix half, 1=msg half
  const int q_idx = vd.is_local ? 0 : s;
  const uint16_t *part_p = args.h_slots + size_t(vd.attn_partial_idx) * kMegaD;

  float mix_v[kMegaElems];
  mega_attn_res_mix_192(
      args.h_slots, vd.attn_blk_idx, int(vd.attn_n_stack), part_p, nullptr,
      vd.attn_q + size_t(q_idx) * kMegaD, c_mega_model.attn_res_eps,
      mix_v, ls.s_red, ls.s_w, tid, warp, lane);
  {
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) sq = __fadd_rn(sq, __fmul_rn(mix_v[i], mix_v[i]));
    const float tot = mega_block_sum6(sq, ls.s_w, warp, lane);
    const float rstd = mega_rsqrt(__fadd_rn(__fmul_rn(tot, kMegaInvD), c_mega_model.attn_res_eps));
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const int d = tid + i * kMegaThreads;
      ls.s_cat[d] = f32_to_bf16(__fmul_rn(mix_v[i], rstd));
      if (r == 0 && kh == 0) st_global_cg_f32(args.ctrl_mix_f32 + size_t(s) * kMegaD + d, mix_v[i]);
    }
  }

  const uint16_t *prev0 = args.h_slots + size_t(vd.msg_prev_idx[0]) * kMegaD;
  const uint16_t *prev1 = args.h_slots + size_t(vd.msg_prev_idx[1]) * kMegaD;
  float msg_v[kMegaElems];
  mega_cross_msg_192(
      prev0, prev1, vd.cross_q + size_t(s) * kMegaD, c_mega_model.attn_res_eps,
      msg_v, ls.s_red, ls.s_w, tid, warp, lane);
  {
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) sq = __fadd_rn(sq, __fmul_rn(msg_v[i], msg_v[i]));
    const float tot = mega_block_sum6(sq, ls.s_w, warp, lane);
    const float rstd = mega_rsqrt(__fadd_rn(__fmul_rn(tot, kMegaInvD), c_mega_model.attn_res_eps));
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const int d = tid + i * kMegaThreads;
      ls.s_cat[kMegaD + d] = f32_to_bf16(__fmul_rn(msg_v[i], rstd));
      if (r == 0 && kh == 0) st_global_cg_f32(args.ctrl_msg_f32 + size_t(s) * kMegaD + d, msg_v[i]);
    }
  }
  if (bid == 1) {
    float mlp_m[kMegaElems];
    mega_cross_msg_192(
        prev0, prev1, vd.cross_q + size_t(3) * kMegaD, c_mega_model.attn_res_eps,
        mlp_m, ls.s_red, ls.s_w, tid, warp, lane);
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      st_global_cg_f32(args.ctrl_msg_f32 + size_t(3) * kMegaD + tid + i * kMegaThreads, mlp_m[i]);
    }
  }
  __syncthreads();

  const uint16_t *w_row = vd.ctrl_down + (size_t(s) * kMegaRank + r) * (2 * kMegaD) + kh * kMegaD;
  const float part_dot = mega_dot_smem_gmem_192<288>(ls.s_cat + kh * kMegaD, w_row, ls.s_w, tid, warp, lane);
  if (tid == 0) st_global_cg_f32(args.ctrl_sq_part + bid, part_dot);
}

__device__ __forceinline__ void mega_phase_a1_up(
    const DecodeB1RuntimeArgs &args,
    const VisitDescB1 &vd,
    uint8_t *s_dyn,
    int bid, int tid, int warp, int lane)
{
  if (bid >= 384) return;
  struct UpSmem {
    float s_h[kMegaRank];
    float s_w[6];
  };
  auto &us = *reinterpret_cast<UpSmem *>(s_dyn);
  const int s = bid >> 7;
  const int ct = bid & 127;
  if (tid < kMegaRank) {
    const float h0 = ld_global_cg_f32(args.ctrl_sq_part + s * 128 + tid * 2 + 0);
    const float h1 = ld_global_cg_f32(args.ctrl_sq_part + s * 128 + tid * 2 + 1);
    us.s_h[tid] = bf16_to_f32(f32_to_bf16(__fadd_rn(h0, h1)));
  }
  __syncthreads();

  const float hv0 = us.s_h[lane * 2 + 0];
  const float hv1 = us.s_h[lane * 2 + 1];
  const uint32_t *wf_s = reinterpret_cast<const uint32_t *>(vd.ctrl_forget + size_t(s) * kMegaD * kMegaRank);
  const uint32_t *wg_s = reinterpret_cast<const uint32_t *>(vd.ctrl_gain + size_t(s) * kMegaD * kMegaRank);
  const int col_base = ct * 18;
  float sq_w = 0.0f;
  #pragma unroll
  for (int step = 0; step < 3; ++step) {
    const int col = col_base + warp + step * kMegaWarps;
    const float2 wf = bf16x2_to_f32x2(ld_w_u32<false>(wf_s + size_t(col) * 32 + lane));
    const float2 wg = bf16x2_to_f32x2(ld_w_u32<false>(wg_s + size_t(col) * 32 + lane));
    const float f_v = mega_warp_sum(fmaf(wf.x, hv0, wf.y * hv1));
    const float g_v = mega_warp_sum(fmaf(wg.x, hv0, wg.y * hv1));
    if (lane == 0) {
      const float in_v = ld_global_cg_f32(args.ctrl_mix_f32 + size_t(s) * kMegaD + col);
      const float mg_v = ld_global_cg_f32(args.ctrl_msg_f32 + size_t(s) * kMegaD + col);
      const float mv = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(f_v)), in_v),
                                 __fmul_rn(tanhf(g_v), mg_v));
      st_global_cg_f32(args.ctrl_merged_f32 + size_t(s) * kMegaD + col, mv);
      sq_w = __fadd_rn(sq_w, __fmul_rn(mv, mv));
    }
  }
  if (lane == 0) us.s_w[warp] = sq_w;
  __syncthreads();
  if (warp == 0) {
    const float sq_cta = mega_warp_sum((lane < kMegaWarps) ? us.s_w[lane] : 0.0f);
    if (lane == 0) st_global_cg_f32(args.ctrl_sq_part + 384 + bid, sq_cta);
  }
}

__device__ __forceinline__ void mega_phase_a2_kvqr(
    const DecodeB1RuntimeArgs &args,
    const VisitDescB1 &vd,
    uint8_t *s_dyn,
    int bid, int tid, int warp, int lane)
{
  if (bid >= kKvqrCtas) return;
  struct KvqrSmem {
    uint16_t s_x[kMegaD];        // 4,608 B
    float s_red[kMegaWarps][16]; //   384 B
    float s_mix[kMegaWarps][10]; //   240 B
    float s_w[6];                //    24 B
  };
  auto &ks = *reinterpret_cast<KvqrSmem *>(s_dyn);

  const bool multi_src = (vd.has_msg != 0) || (vd.is_local == 0);
  const int stream_s = multi_src ? ((bid < 64) ? 1 : (bid < 128) ? 2 : 0) : 0;
  const uint16_t *nw_s = vd.attn_norm_w + size_t(vd.is_local ? 0 : stream_s) * kMegaD;
  const bool save_global_kv = (!vd.is_local) && (bid == 0 || bid == 64);
  uint16_t *x_dst = args.x_qkv + size_t(stream_s) * kMegaD;

  if (vd.has_msg) {
    if (warp == 0) {
      float v = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) v = __fadd_rn(v, ld_global_cg_f32(args.ctrl_sq_part + 384 + stream_s * 128 + lane + j * 32));
      const float tot = mega_warp_sum(v);
      if (lane == 0) ks.s_w[0] = mega_rsqrt(__fadd_rn(__fmul_rn(tot, kMegaInvD), vd.attn_norm_eps));
    }
    __syncthreads();
    const float rstd = ks.s_w[0];
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const int d = tid + i * kMegaThreads;
      const float mv = ld_global_cg_f32(args.ctrl_merged_f32 + size_t(stream_s) * kMegaD + d);
      const uint16_t y = f32_to_bf16(__fmul_rn(__fmul_rn(mv, rstd), bf16_to_f32(__ldg(nw_s + d))));
      ks.s_x[d] = y;
      if (save_global_kv) st_global_cg_u16(x_dst + d, y);
    }
  } else {
    const uint16_t *part_p = args.h_slots + size_t(vd.attn_partial_idx) * kMegaD;
    const float *q_ptr = (vd.attn_q != nullptr) ? (vd.attn_q + size_t(stream_s) * kMegaD) : nullptr;
    float mix[kMegaElems];
    mega_attn_res_mix_192(
        args.h_slots, vd.attn_blk_idx, int(vd.attn_n_stack), part_p, nullptr,
        q_ptr, c_mega_model.attn_res_eps, mix, ks.s_mix, ks.s_w, tid, warp, lane);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) sq = __fadd_rn(sq, __fmul_rn(mix[i], mix[i]));
    const float tot = mega_block_sum6(sq, ks.s_w, warp, lane);
    const float rstd = mega_rsqrt(__fadd_rn(__fmul_rn(tot, kMegaInvD), vd.attn_norm_eps));
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const int d = tid + i * kMegaThreads;
      const uint16_t y = f32_to_bf16(__fmul_rn(__fmul_rn(mix[i], rstd), bf16_to_f32(__ldg(nw_s + d))));
      ks.s_x[d] = y;
      if (save_global_kv) st_global_cg_u16(x_dst + d, y);
    }
  }
  __syncthreads();

  if (vd.pin_b5c_l2) {
    mega_b5c_kvqr_b1_body<true>(
        vd.kvqr_words, vd.kvqr_scales, vd.kvqr_sink_w,
        ks.s_x, args.projected, ks.s_red, bid, tid, warp, lane);
  } else {
    mega_b5c_kvqr_b1_body<false>(
        vd.kvqr_words, vd.kvqr_scales, vd.kvqr_sink_w,
        ks.s_x, args.projected, ks.s_red, bid, tid, warp, lane);
  }
}

__device__ __forceinline__ void mega_fill_swa_args(
    swa::SwaDecodeArgs &sa,
    const DecodeB1RuntimeArgs &args,
    const VisitDescB1 &vd,
    int swa_sp)
{
  sa.projected = args.projected;
  sa.proj_stride = kKvqrTotalRows;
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
  sa.track_mask = args.track_mask;
  sa.track_indices = args.track_indices;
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
  sa.softmax_scale = c_mega_model.softmax_scale;
  sa.qk_threshold = c_mega_model.qk_threshold;
  sa.rel_threshold = c_mega_model.rel_threshold;
  sa.clip_eps = c_mega_model.clip_eps;
  sa.norm_eps = c_mega_model.v_norm_eps;
  sa.window_size = c_mega_model.window_size;
  sa.part_o = args.attn_part_o;
  sa.part_m = args.attn_part_m;
  sa.part_l = args.attn_part_l;
  sa.split_cnt = args.attn_split_cnt;
  sa.out_bf16 = args.attn_out;
  sa.B = 1;
  sa.num_splits = swa_sp;
}

__device__ __forceinline__ void mega_fill_tq_args(
    tq_fused::TqDecodeFusedArgs &ta,
    const DecodeB1RuntimeArgs &args,
    const VisitDescB1 &vd,
    int tq_sp)
{
  ta.projected = args.projected;
  ta.proj_stride = kKvqrTotalRows;
  ta.src_k = args.x_qkv + 1 * kMegaD;
  ta.src_v = args.x_qkv + 2 * kMegaD;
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
  ta.track_mask = args.track_mask;
  ta.track_indices = args.track_indices;
  ta.q_scale = vd.q_scale;
  ta.r_scale = vd.r_scale;
  ta.scale_is_f32 = int(vd.qr_scale_f32);
  ta.rel_proj_T = vd.rel_proj_T;
  ta.signs = vd.tq_signs;
  ta.tq_words = vd.tq_words;
  ta.tq_scales = vd.tq_scales;
  ta.loc_to_pk = c_mega_model.loc_to_pk;
  ta.pk_bitmap = c_mega_model.pk_bitmap;
  ta.pk_hint = c_mega_model.pk_hint;
  ta.pk_k_rot = vd.pk_k_rot;
  ta.pk_v_rot = vd.pk_v_rot;
  ta.pk_cap = c_mega_model.pk_cap;
  ta.manage_pk = int(vd.manage_pk);
  ta.req_to_token = args.tq_req_to_token;
  ta.req_stride = args.tq_req_stride;
  ta.req_idx = args.tq_req_idx;
  ta.positions = args.positions;
  ta.seq_lens = args.seq_lens;
  ta.out_cache_loc = args.tq_out_cache_loc;
  ta.softmax_scale = c_mega_model.softmax_scale;
  ta.qk_threshold = c_mega_model.qk_threshold;
  ta.rel_threshold = c_mega_model.rel_threshold;
  ta.clip_eps = c_mega_model.clip_eps;
  ta.norm_eps = c_mega_model.v_norm_eps;
  ta.tau_floor_rcp = c_mega_model.tau_floor_rcp;
  ta.tau_alpha = c_mega_model.tau_alpha;
  ta.part_o = args.attn_part_o;
  ta.part_m = args.attn_part_m;
  ta.part_l = args.attn_part_l;
  ta.split_cnt = args.attn_split_cnt;
  ta.out_bf16 = args.attn_out;
  ta.B = 1;
  ta.num_splits = tq_sp;
}

__device__ __forceinline__ void mega_phase_d_wo(
    const DecodeB1RuntimeArgs &args,
    const VisitDescB1 &vd,
    uint8_t *s_dyn,
    int bid, int tid, int warp, int lane)
{
  if (bid >= kWoRg8Ctas) return;
  struct WoSmem {
    uint16_t s_x[3072];         // 6,144 B
    float s_red[kMegaWarps][8]; //   192 B
  };
  auto &ws = *reinterpret_cast<WoSmem *>(s_dyn);
  uint4 *dst4 = reinterpret_cast<uint4 *>(ws.s_x);
  const uint4 *src4 = reinterpret_cast<const uint4 *>(args.attn_out);
  dst4[tid] = ld_global_cg_v4(src4 + tid);
  dst4[tid + kMegaThreads] = ld_global_cg_v4(src4 + tid + kMegaThreads);
  __syncthreads();

  Sconv4DecodeArgs sc{};
  sc.weight_bf16 = vd.attn_sconv_w_f32 ? nullptr : static_cast<const uint16_t *>(vd.attn_sconv_w);
  sc.weight_f32  = vd.attn_sconv_w_f32 ? static_cast<const float *>(vd.attn_sconv_w) : nullptr;
  sc.sw0 = vd.attn_sw0; sc.sw1 = vd.attn_sw1;
  sc.cache_bf16 = vd.attn_sconv_cache;
  sc.sc0 = vd.attn_sc0; sc.sc1 = vd.attn_sc1;
  sc.indices = args.sconv_indices;
  sc.mask = args.sconv_mask;
  sc.track_mask = args.track_mask;
  sc.track_indices = args.track_indices;
  sc.scale = c_mega_model.sconv_scale;

  if (vd.pin_b5c_l2) {
    mega_b5c_wo_sconv_b1_body<true>(
        vd.wo_words, vd.wo_scales, ws.s_x, sc, args.attention, ws.s_red, bid, tid, warp, lane);
  } else {
    mega_b5c_wo_sconv_b1_body<false>(
        vd.wo_words, vd.wo_scales, ws.s_x, sc, args.attention, ws.s_red, bid, tid, warp, lane);
  }
}

__device__ __forceinline__ void mega_phase_e1_down(
    const DecodeB1RuntimeArgs &args,
    const VisitDescB1 &vd,
    uint8_t *s_dyn,
    int bid, int tid, int warp, int lane)
{
  if (bid >= 256) return;
  struct MlpDownSmem {
    uint16_t s_cat[2 * kMegaD]; // 9,216 B
    float s_red[kMegaWarps][10];//   240 B
    float s_w[6];               //    24 B
  };
  auto &ms = *reinterpret_cast<MlpDownSmem *>(s_dyn);
  const uint16_t *mlp_partial = vd.mlp_is_boundary
      ? args.attention
      : (args.h_slots + size_t(vd.attn_partial_idx) * kMegaD);
  const uint16_t *mlp_addend = vd.mlp_is_boundary ? nullptr : args.attention;
  const uint16_t *w_down_mlp = vd.ctrl_down + size_t(3) * kMegaRank * (2 * kMegaD);
  const float *mlp_msg_p = args.ctrl_msg_f32 + size_t(3) * kMegaD;

  const int r_row = bid >> 2;
  const int q = bid & 3;
  float mix_v[kMegaElems];
  mega_attn_res_mix_192(
      args.h_slots, vd.mlp_blk_idx, int(vd.mlp_n_stack), mlp_partial, mlp_addend,
      vd.mlp_q, c_mega_model.attn_res_eps, mix_v, ms.s_red, ms.s_w, tid, warp, lane);
  {
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) sq = __fadd_rn(sq, __fmul_rn(mix_v[i], mix_v[i]));
    const float tot = mega_block_sum6(sq, ms.s_w, warp, lane);
    const float rstd = mega_rsqrt(__fadd_rn(__fmul_rn(tot, kMegaInvD), c_mega_model.attn_res_eps));
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const int d = tid + i * kMegaThreads;
      ms.s_cat[d] = f32_to_bf16(__fmul_rn(mix_v[i], rstd));
      if (bid == 0) st_global_cg_f32(args.ctrl_mix_f32 + d, mix_v[i]);
    }
  }
  {
    float msg_v[kMegaElems];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const float mv = ld_global_cg_f32(mlp_msg_p + tid + i * kMegaThreads);
      msg_v[i] = mv;
      sq = __fadd_rn(sq, __fmul_rn(mv, mv));
    }
    const float tot = mega_block_sum6(sq, ms.s_w, warp, lane);
    const float rstd = mega_rsqrt(__fadd_rn(__fmul_rn(tot, kMegaInvD), c_mega_model.attn_res_eps));
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      ms.s_cat[kMegaD + tid + i * kMegaThreads] = f32_to_bf16(__fmul_rn(msg_v[i], rstd));
    }
  }
  __syncthreads();

  const float part_dot = mega_dot_smem_gmem_192<144>(
      ms.s_cat + q * 1152, w_down_mlp + size_t(r_row) * (2 * kMegaD) + q * 1152,
      ms.s_w, tid, warp, lane);
  if (tid == 0) st_global_cg_f32(args.ctrl_sq_part + bid, part_dot);
}

__device__ __forceinline__ void mega_phase_e1_up(
    const DecodeB1RuntimeArgs &args,
    const VisitDescB1 &vd,
    uint8_t *s_dyn,
    int bid, int tid, int warp, int lane)
{
  if (bid >= 256) return;
  struct MlpUpSmem {
    float s_h[kMegaRank];
    float s_w[6];
  };
  auto &us = *reinterpret_cast<MlpUpSmem *>(s_dyn);
  if (tid < kMegaRank) {
    const float h0 = ld_global_cg_f32(args.ctrl_sq_part + tid * 4 + 0);
    const float h1 = ld_global_cg_f32(args.ctrl_sq_part + tid * 4 + 1);
    const float h2 = ld_global_cg_f32(args.ctrl_sq_part + tid * 4 + 2);
    const float h3 = ld_global_cg_f32(args.ctrl_sq_part + tid * 4 + 3);
    us.s_h[tid] = bf16_to_f32(f32_to_bf16(__fadd_rn(__fadd_rn(h0, h1), __fadd_rn(h2, h3))));
  }
  __syncthreads();

  const float hv0 = us.s_h[lane * 2 + 0];
  const float hv1 = us.s_h[lane * 2 + 1];
  const uint32_t *wf_p = reinterpret_cast<const uint32_t *>(vd.ctrl_forget + size_t(3) * kMegaD * kMegaRank);
  const uint32_t *wg_p = reinterpret_cast<const uint32_t *>(vd.ctrl_gain + size_t(3) * kMegaD * kMegaRank);
  const float *mlp_msg_p = args.ctrl_msg_f32 + size_t(3) * kMegaD;
  const int col_base = bid * 9;
  float sq_w = 0.0f;
  #pragma unroll 1
  for (int c = warp; c < 9; c += kMegaWarps) {
    const int col = col_base + c;
    const float2 wf = bf16x2_to_f32x2(ld_w_u32<false>(wf_p + size_t(col) * 32 + lane));
    const float2 wg = bf16x2_to_f32x2(ld_w_u32<false>(wg_p + size_t(col) * 32 + lane));
    const float f_v = mega_warp_sum(fmaf(wf.x, hv0, wf.y * hv1));
    const float g_v = mega_warp_sum(fmaf(wg.x, hv0, wg.y * hv1));
    if (lane == 0) {
      const float in_v = ld_global_cg_f32(args.ctrl_mix_f32 + col);
      const float mg_v = ld_global_cg_f32(mlp_msg_p + col);
      const float mv = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(f_v)), in_v),
                                 __fmul_rn(tanhf(g_v), mg_v));
      st_global_cg_f32(args.ctrl_merged_f32 + col, mv);
      sq_w = __fadd_rn(sq_w, __fmul_rn(mv, mv));
    }
  }
  if (lane == 0) us.s_w[warp] = sq_w;
  __syncthreads();
  if (warp == 0) {
    const float sq_cta = mega_warp_sum((lane < kMegaWarps) ? us.s_w[lane] : 0.0f);
    if (lane == 0) st_global_cg_f32(args.ctrl_sq_part + 256 + bid, sq_cta);
  }
}

__device__ __forceinline__ void mega_phase_e2_router(
    const DecodeB1RuntimeArgs &args,
    const VisitDescB1 &vd,
    uint8_t *s_dyn,
    int bid, int tid, int warp, int lane)
{
  if (bid >= kMegaExperts) return;
  struct RouterSmem {
    uint16_t s_x[kMegaD];         // 4,608 B
    float s_red[kMegaWarps][10];  //   240 B
    float s_w[6];                 //    24 B
    uint32_t s_is_last;           //     4 B
  };
  auto &rs = *reinterpret_cast<RouterSmem *>(s_dyn);

  if (vd.has_msg) {
    if (warp == 0) {
      float sv = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sv = __fadd_rn(sv, ld_global_cg_f32(args.ctrl_sq_part + 256 + lane + j * 32));
      const float tot = mega_warp_sum(sv);
      if (lane == 0) rs.s_w[0] = mega_rsqrt(__fadd_rn(__fmul_rn(tot, kMegaInvD), vd.mlp_norm_eps));
    }
    __syncthreads();
    const float rstd = rs.s_w[0];
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const int d = tid + i * kMegaThreads;
      const float mv = ld_global_cg_f32(args.ctrl_merged_f32 + d);
      const uint16_t y = f32_to_bf16(__fmul_rn(__fmul_rn(mv, rstd), bf16_to_f32(__ldg(vd.mlp_norm_w + d))));
      rs.s_x[d] = y;
      if (bid == 0) st_global_cg_u16(args.mlp_in + d, y);
    }
  } else {
    const uint16_t *mlp_partial = vd.mlp_is_boundary
        ? args.attention
        : (args.h_slots + size_t(vd.attn_partial_idx) * kMegaD);
    const uint16_t *mlp_addend = vd.mlp_is_boundary ? nullptr : args.attention;
    float mix[kMegaElems];
    mega_attn_res_mix_192(
        args.h_slots, vd.mlp_blk_idx, int(vd.mlp_n_stack), mlp_partial, mlp_addend,
        vd.mlp_q, c_mega_model.attn_res_eps, mix, rs.s_red, rs.s_w, tid, warp, lane);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) sq = __fadd_rn(sq, __fmul_rn(mix[i], mix[i]));
    const float tot = mega_block_sum6(sq, rs.s_w, warp, lane);
    const float rstd = mega_rsqrt(__fadd_rn(__fmul_rn(tot, kMegaInvD), vd.mlp_norm_eps));
    #pragma unroll
    for (int i = 0; i < kMegaElems; ++i) {
      const int d = tid + i * kMegaThreads;
      const uint16_t y = f32_to_bf16(__fmul_rn(__fmul_rn(mix[i], rstd), bf16_to_f32(__ldg(vd.mlp_norm_w + d))));
      rs.s_x[d] = y;
      if (bid == 0) st_global_cg_u16(args.mlp_in + d, y);
    }
  }
  __syncthreads();

  const float logit = mega_dot_smem_gmem_192<288>(
      rs.s_x, vd.gate_w + size_t(bid) * kMegaD, rs.s_w, tid, warp, lane);
  if (tid == 0) {
    st_global_cg_f32(args.gate_logits + bid, logit);
    fence_acq_rel_gpu();
    const uint32_t prev = atom_acq_rel_add_u32(args.grid_bar + 2, 1u);
    if (prev == uint32_t(kMegaExperts - 1)) {
      st_global_rel_u32(args.grid_bar + 2, 0u);
      rs.s_is_last = 1u;
    } else {
      rs.s_is_last = 0u;
    }
  }
  __syncthreads();
  if (rs.s_is_last && warp == 0) {
    fence_acq_rel_gpu();
    mega_finish_topk8_warp0(
        args.gate_logits, vd.gate_bias, vd.route_scale,
        args.topk_weights, args.topk_ids, lane);
  }
}

#endif // __CUDA_ARCH__ >= 750

// ---------------------------------------------------------------------------
// 4A. V2-Mega: 1-Launch Persistent Full 48-Visit Decode Megakernel (2 Launches/Tok Total!)
// ---------------------------------------------------------------------------
template <bool B3_SCALAR, bool EXACT_F32>
__global__ __launch_bounds__(kMegaThreads, 3) void inkling2_b1_decode_megakernel(
    const DecodeB1RuntimeArgs args)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[]; // 32,768 B union SMEM
  __shared__ float s_moe_red[trellis::kLowMWarps - 1][32]; // 640 B
  __shared__ int s_moe_plan[3];                            //  12 B
  __shared__ int s_v;                                      //   4 B
  __shared__ int s_phase;                                  //   4 B
  __shared__ uint32_t s_sense;                             //   4 B
  // Total static + dyn SMEM = 32,768 + 664 = 33,432 B <= 33,792 B -> 3 CTAs/SM!

  if (threadIdx.x == 0) {
    s_sense = ld_global_acq_u32(args.grid_bar + 1);
    s_v = 0;
    s_phase = kPhEmbed;
  }
  __syncthreads();

  #pragma unroll 1
  for (;;) {
    const int ph = s_phase;
    if (ph == kPhDone) break;
    int next_ph = kPhDone;
    int next_v = s_v;

    switch (ph) {
      case kPhEmbed: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        mega_run_embed_prologue(args, reinterpret_cast<float *>(s_dyn), bid, tid, tid >> 5, tid & 31);
        next_v = 0;
        next_ph = mega_visit_entry_phase(0);
        break;
      }
      case kPhA1Down: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        mega_phase_a1_down(args, c_mega_model.visits[next_v], s_dyn, bid, tid, tid >> 5, tid & 31);
        next_ph = kPhA1Up;
        break;
      }
      case kPhA1Up: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        mega_phase_a1_up(args, c_mega_model.visits[next_v], s_dyn, bid, tid, tid >> 5, tid & 31);
        next_ph = kPhA2Kvqr;
        break;
      }
      case kPhA2Kvqr: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        const VisitDescB1 &vd = c_mega_model.visits[next_v];
        mega_phase_a2_kvqr(args, vd, s_dyn, bid, tid, tid >> 5, tid & 31);
        next_ph = vd.is_local ? kPhCSwa : kPhCTq;
        break;
      }
      case kPhCSwa: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        const int swa_sp = int(args.swa_splits);
        if (bid < swa::kSwaHkv * swa_sp) {
          auto &sa = *reinterpret_cast<swa::SwaDecodeArgs *>(s_dyn + 14336);
          if (tid == 0) mega_fill_swa_args(sa, args, c_mega_model.visits[next_v], swa_sp);
          __syncthreads();
          const int bh = bid / swa_sp;
          swa::swa_decode_fused_gqa3_phase<kMegaWarps, false, true>(sa, bh, bid - bh * swa_sp, tid, s_dyn);
        }
        next_ph = kPhDWo;
        break;
      }
      case kPhCTq: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        const int tq_sp = int(args.tq_splits);
        if (bid < tq_fused::kTqHkv * tq_sp) {
          auto &ta = *reinterpret_cast<tq_fused::TqDecodeFusedArgs *>(s_dyn + 14336);
          if (tid == 0) mega_fill_tq_args(ta, args, c_mega_model.visits[next_v], tq_sp);
          __syncthreads();
          const int bh = bid / tq_sp;
          tq_fused::tq_decode_fused_gqa3_phase<kMegaWarps, false>(ta, bh, bid - bh * tq_sp, tid, s_dyn);
        }
        next_ph = kPhDWo;
        break;
      }
      case kPhDWo: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        const VisitDescB1 &vd = c_mega_model.visits[next_v];
        mega_phase_d_wo(args, vd, s_dyn, bid, tid, tid >> 5, tid & 31);
        next_ph = vd.has_msg ? kPhE1Down : kPhE2Router;
        break;
      }
      case kPhE1Down: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        mega_phase_e1_down(args, c_mega_model.visits[next_v], s_dyn, bid, tid, tid >> 5, tid & 31);
        next_ph = kPhE1Up;
        break;
      }
      case kPhE1Up: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        mega_phase_e1_up(args, c_mega_model.visits[next_v], s_dyn, bid, tid, tid >> 5, tid & 31);
        next_ph = kPhE2Router;
        break;
      }
      case kPhE2Router: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        mega_phase_e2_router(args, c_mega_model.visits[next_v], s_dyn, bid, tid, tid >> 5, tid & 31);
        next_ph = kPhFMoE;
        break;
      }
      case kPhFMoE: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph), grid_n = mega_case_gridn(ph);
        const int cur_v = next_v;
        const VisitDescB1 &vd = c_mega_model.visits[cur_v];
        auto finish_dn = [&](float val, int slot, int rg, int lane) {
          const VisitDescB1 &vdf = c_mega_model.visits[s_v];
          Sconv4DecodeArgs msc{};
          msc.weight_bf16 = vdf.mlp_sconv_w_f32 ? nullptr : static_cast<const uint16_t *>(vdf.mlp_sconv_w);
          msc.weight_f32  = vdf.mlp_sconv_w_f32 ? static_cast<const float *>(vdf.mlp_sconv_w) : nullptr;
          msc.sw0 = vdf.mlp_sw0; msc.sw1 = vdf.mlp_sw1;
          msc.cache_bf16 = vdf.mlp_sconv_cache;
          msc.sc0 = vdf.mlp_sc0; msc.sc1 = vdf.mlp_sc1;
          msc.indices = args.sconv_indices;
          msc.mask = args.sconv_mask;
          msc.track_mask = args.track_mask;
          msc.track_indices = args.track_indices;
          msc.scale = c_mega_model.sconv_scale;
          const uint16_t *part_p = vdf.mlp_is_boundary
              ? nullptr
              : (args.h_slots + size_t(vdf.attn_partial_idx) * kMegaD);
          uint16_t *out_p = args.h_slots + size_t(vdf.out_partial_idx) * kMegaD;
          trellis::dn_finish_slot_fused_sconv4<true>(
              val, slot, rg, lane, args.moe_dn_part, args.moe_dn_cnt,
              msc, args.attention, part_p, out_p);
        };
        trellis::trellis_moe_b1_fused_gu_dn_phase<B3_SCALAR, EXACT_F32, false, true>(
            vd.gu_metas, vd.dn_metas, args.topk_ids, args.topk_weights, args.mlp_in,
            c_mega_model.h4_tables, c_mega_model.tbl2_f32, c_mega_model.tbl3_f32,
            c_mega_model.tbl4_f32, c_mega_model.tbl5_f32,
            args.moe_act, args.moe_slot_bar, finish_dn, vd.gate_cap, vd.up_cap,
            s_dyn, s_moe_red, s_moe_plan, bid, grid_n, tid);
        next_v = cur_v + 1;
        next_ph = (next_v < c_mega_model.num_visits) ? mega_visit_entry_phase(next_v) : kPhFinalNorm;
        break;
      }
      case kPhFinalNorm: {
        const int bid = mega_case_bid(ph), tid = mega_case_tid(ph);
        struct FinalSmem { float s_red[kMegaWarps][10]; float s_w[6]; };
        auto &fs = *reinterpret_cast<FinalSmem *>(s_dyn);
        mega_run_final_norm_epilogue(args, fs.s_red, fs.s_w, bid, tid, tid >> 5, tid & 31);
        next_ph = kPhDone;
        break;
      }
      default:
        next_ph = kPhDone;
        break;
    }

    if (next_ph == kPhDone) break;
    __syncthreads();
    if (threadIdx.x == 0) {
      s_v = next_v;
      s_phase = next_ph;
    }
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
  }
#endif
}

// ---------------------------------------------------------------------------
// 4B. V2-Split2: Zero-Spill Straight-Line Local & Global Visit Kernels (98 Launches/Tok!)
// ---------------------------------------------------------------------------
// Splits 40 local visits (88 regs, 0 spills) and 8 global TQ visits (96 regs, 0 spills,
// `TqDecodeFusedArgs` directly in c[0x0]) from Trellis MoE (33.4 KiB, 90-94 regs, 0 spills).
// 100% ours: ZERO SGLang compute modules, PDL-pipelined CUDA Graph ready!
__global__ __launch_bounds__(kMegaThreads, 3) void inkling2_b1_local_visit_attn_to_router_kernel(
    const DecodeB1RuntimeArgs args,
    int visit_idx,
    int run_embed_prologue)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[]; // 12,288 B dyn SMEM
  __shared__ swa::SwaDecodeArgs s_sa;
  __shared__ uint32_t s_sense;

  pdl_wait();
  const int bid = int(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (tid == 0) s_sense = ld_global_acq_u32(args.grid_bar + 1);
  __syncthreads();

  if (run_embed_prologue) {
    mega_run_embed_prologue(args, reinterpret_cast<float *>(s_dyn), bid, tid, warp, lane);
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
  }

  const VisitDescB1 &vd = c_mega_model.visits[visit_idx];
  if (vd.has_msg) {
    mega_phase_a1_down(args, vd, s_dyn, bid, tid, warp, lane);
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
    mega_phase_a1_up(args, vd, s_dyn, bid, tid, warp, lane);
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
  }
  mega_phase_a2_kvqr(args, vd, s_dyn, bid, tid, warp, lane);
  mega_grid_barrier_smem(args.grid_bar, &s_sense);

  {
    const int swa_sp = int(args.swa_splits);
    if (bid < swa::kSwaHkv * swa_sp) {
      if (tid == 0) mega_fill_swa_args(s_sa, args, vd, swa_sp);
      __syncthreads();
      const int bh = bid / swa_sp;
      swa::swa_decode_fused_gqa3_phase<kMegaWarps, false, true>(s_sa, bh, bid - bh * swa_sp, tid, s_dyn);
    }
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
  }

  mega_phase_d_wo(args, vd, s_dyn, bid, tid, warp, lane);
  mega_grid_barrier_smem(args.grid_bar, &s_sense);

  if (vd.has_msg) {
    mega_phase_e1_down(args, vd, s_dyn, bid, tid, warp, lane);
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
    mega_phase_e1_up(args, vd, s_dyn, bid, tid, warp, lane);
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
  }
  mega_phase_e2_router(args, vd, s_dyn, bid, tid, warp, lane);
  pdl_launch_dependents();
#endif
}

__global__ __launch_bounds__(kMegaThreads, 3) void inkling2_b1_global_visit_attn_to_router_kernel(
    const DecodeB1RuntimeArgs args,
    const tq_fused::TqDecodeFusedArgs ta,
    int visit_idx,
    int run_embed_prologue)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[]; // 16,384 B dyn SMEM
  __shared__ uint32_t s_sense;

  pdl_wait();
  const int bid = int(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (tid == 0) s_sense = ld_global_acq_u32(args.grid_bar + 1);
  __syncthreads();

  if (run_embed_prologue) {
    mega_run_embed_prologue(args, reinterpret_cast<float *>(s_dyn), bid, tid, warp, lane);
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
  }

  const VisitDescB1 &vd = c_mega_model.visits[visit_idx];
  if (vd.has_msg) {
    mega_phase_a1_down(args, vd, s_dyn, bid, tid, warp, lane);
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
    mega_phase_a1_up(args, vd, s_dyn, bid, tid, warp, lane);
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
  }
  mega_phase_a2_kvqr(args, vd, s_dyn, bid, tid, warp, lane);
  mega_grid_barrier_smem(args.grid_bar, &s_sense);

  {
    const int tq_sp = ta.num_splits;
    if (bid < tq_fused::kTqHkv * tq_sp) {
      const int bh = bid / tq_sp;
      tq_fused::tq_decode_fused_gqa3_phase<kMegaWarps, false>(ta, bh, bid - bh * tq_sp, tid, s_dyn);
    }
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
  }

  mega_phase_d_wo(args, vd, s_dyn, bid, tid, warp, lane);
  mega_grid_barrier_smem(args.grid_bar, &s_sense);

  if (vd.has_msg) {
    mega_phase_e1_down(args, vd, s_dyn, bid, tid, warp, lane);
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
    mega_phase_e1_up(args, vd, s_dyn, bid, tid, warp, lane);
    mega_grid_barrier_smem(args.grid_bar, &s_sense);
  }
  mega_phase_e2_router(args, vd, s_dyn, bid, tid, warp, lane);
  pdl_launch_dependents();
#endif
}

__global__ __launch_bounds__(kMegaThreads, 4) void inkling2_b1_final_norm_kernel(
    const DecodeB1RuntimeArgs args)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ float s_red[kMegaWarps][10];
  __shared__ float s_w[6];
  pdl_wait();
  mega_run_final_norm_epilogue(args, s_red, s_w, int(blockIdx.x), threadIdx.x, threadIdx.x >> 5, threadIdx.x & 31);
  pdl_launch_dependents();
#endif
}

} // namespace mega
} // namespace sglang_trellis
