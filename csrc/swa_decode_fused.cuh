// SPDX-License-Identifier: FSL-1.1-ALv2
// Copyright 2026 Synoros
//
// 1-Launch Fused GROUP=3 Sliding-Window (SWA) Decode Attention for Inkling-2 on SM120.
// Collapses all 4 SGLang sliding-visit launches per layer:
//   (1) attention_prologue (static W=4 k/v_sconv + K/Q/R L2-clip + V RMSNorm + rel_logits_proj)
//   (2) kv_layers.store (BF16 K/V cache scatter)
//   (3) rel_bias_partials (Triton split-K SWA attention)
//   (4) combine_gate_sink (Triton split combine + gate + sink)
// into ONE single SM120 CUDA kernel launch (-120 launches/token across 40 sliding visits!).
//
// Key speedups:
// - Reads raw `projected [B, proj_stride]` directly from `b5c_hmma_kvqr_3src` (0 DRAM round-trips
//   for `q`, `k`, `v`, or the 49 KB `[24, 1024]` `rel_bias` matrix).
// - GROUP=3 (1 CTA owns all 3 Q-heads of 1 KV head): reads BF16 KV cache ONCE instead of 3x,
//   and guarantees ONLY split `num_splits - 1` updates `k/v_sconv_cache` and writes `kv_cache[loc]`
//   with zero cross-CTA races.
// - On-the-fly relative bias from pre-transposed `rel_proj_T [1024, 16]` BF16 (1 coalesced 32 B
//   L1 load per key position) and self-resetting last-CTA coherent combine + gate + sink.

#pragma once

#include "trellis_common.cuh"

namespace sglang_trellis {
namespace swa {

constexpr int kSwaThreads = 128; // 4 warps
constexpr int kSwaWarps = 4;
constexpr int kSwaHkv = 8;
constexpr int kSwaGroup = 3;
constexpr int kSwaHq = 24;
constexpr int kSwaD = 128;
constexpr int kSwaDRel = 16;
constexpr int kSwaRelExtent = 1024;
constexpr int kSwaW = 4;
constexpr float kSwaConvScale = 0.4472135901451111f; // (4 + 1)^(-0.5) in FP32
constexpr float kSwaLog2E = 1.4426950408889634f;

// Offsets inside projected [B, proj_stride] from b5c_hmma_kvqr_3src:
// [k(1024), v(1024), q(3072), r(384), gate(3072), sinks(24)].
constexpr int kOffK = 0;
constexpr int kOffV = 1024;
constexpr int kOffQ = 2048;
constexpr int kOffR = 5120;
constexpr int kOffGate = 5504;
constexpr int kOffSinks = 8576;

struct SwaDecodeArgs {
  const uint16_t *projected;     // [B, proj_stride] BF16
  int proj_stride;

  // Static W=4 K/V sconv weights & caches (matches SGLang prologue.cuh bit-for-bit).
  const void *k_sconv_w;         // [1024, 4] BF16 or FP32
  const void *v_sconv_w;         // [1024, 4] BF16 or FP32
  int64_t sw0;                   // stride(0) of sconv weight (typically 4)
  int64_t sw1;                   // stride(1) of sconv weight (typically 1)
  int w_is_f32;

  uint16_t *k_sconv_cache;       // [pool, 3, 1024] BF16
  uint16_t *v_sconv_cache;       // [pool, 3, 1024] BF16
  int64_t sc0;                   // stride(0)
  int64_t sc1;                   // stride(1)
  const int64_t *sconv_indices;  // [B]
  const uint8_t *sconv_mask;     // [B]
  const uint8_t *track_mask;     // [B] or nullptr
  const int64_t *track_indices;  // [B] or nullptr

  // Q/R L2-clip scales + pre-transposed rel_proj_T [1024, 16] BF16.
  const void *q_scale;           // [3072] BF16 or FP32
  const void *r_scale;           // [384] BF16 or FP32
  int scale_is_f32;
  const uint16_t *rel_proj_T;    // [1024, 16] BF16 (contiguous)

  // Paged BF16 SWA KV cache ([num_pages, page_size, 8, 128], contiguous).
  uint16_t *k_cache;
  uint16_t *v_cache;
  int page_size;
  const int32_t *page_table;     // [B, page_table_stride]
  int page_table_stride;
  const int32_t *seq_lens;       // [B]
  const void *write_locs;        // [B] int64 or int32 physical SWA slot index
  int write_locs_is_i32;

  // Attention constants.
  float softmax_scale;
  float qk_threshold;
  float rel_threshold;
  float clip_eps;
  float norm_eps;
  int window_size;               // config.sliding_window_size - 1 (1023)

  // Split-K coherent scratch & output.
  float *part_o;                 // [B * num_splits * 24 * 128]
  float *part_m;                 // [B * num_splits * 24]
  float *part_l;                 // [B * num_splits * 24]
  uint32_t *split_cnt;           // [B * 8] zero-initialized, self-resetting
  uint16_t *out_bf16;            // [B, 3072]
  int B;
  int num_splits;
};

__device__ __forceinline__ float swa_bf_round(float x) {
  return bf16_to_f32(f32_to_bf16(x));
}

__device__ __forceinline__ float swa_rsqrt_approx(float x) {
#if defined(__CUDA_ARCH__)
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return 1.0f / sqrtf(x);
#endif
}

__device__ __forceinline__ float swa_clip_coeff(float total, float threshold, float eps) {
  const float norm = (total > 0.0f) ? __fmul_rn(total, swa_rsqrt_approx(total)) : 0.0f;
  const float coeff = threshold / __fadd_rn(eps, norm);
  return (coeff >= 1.0f) ? 1.0f : coeff;
}

__device__ __forceinline__ float swa_read_w(const void *base, int64_t idx, int is_f32) {
  if (is_f32) return __ldg(static_cast<const float *>(base) + idx);
  return bf16_to_f32(__ldg(static_cast<const uint16_t *>(base) + idx));
}

__device__ __forceinline__ float swa_warp_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  return __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
}

__device__ __forceinline__ float swa_sigmoid_approx(float x) {
#if defined(__CUDA_ARCH__)
  float ex, rcp;
  asm("ex2.approx.f32 %0, %1;" : "=f"(ex) : "f"(-x * kSwaLog2E));
  asm("rcp.approx.f32 %0, %1;" : "=f"(rcp) : "f"(ex + 1.0f));
  return rcp;
#else
  return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float swa_exp2_ftz(float x) {
#if defined(__CUDA_ARCH__)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

template <bool COHERENT_IO = false>
__device__ __forceinline__ uint16_t swa_ld_u16(const uint16_t *p) {
  if constexpr (COHERENT_IO) return ld_global_cg_u16(p);
  return *p;
}

template <bool COHERENT_IO = false>
__device__ __forceinline__ void swa_st_u16(uint16_t *p, uint16_t v) {
  if constexpr (COHERENT_IO) st_global_cg_u16(p, v);
  else *p = v;
}

template <bool COHERENT_IO = false>
__device__ __forceinline__ void swa_load_bf16_x4(const uint16_t *p, float &v0, float &v1, float &v2, float &v3) {
  const uint2 raw = COHERENT_IO
      ? ld_global_cg_v2(reinterpret_cast<const uint2 *>(p))
      : *reinterpret_cast<const uint2 *>(p);
  const float2 f0 = bf16x2_to_f32x2(raw.x);
  const float2 f1 = bf16x2_to_f32x2(raw.y);
  v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
}

__device__ __forceinline__ void swa_load_bf16_x4_stream(const uint16_t *p, float &v0, float &v1, float &v2, float &v3) {
  // Normal L2-cached read-only load (no L2::evict_first!) so SWA windows stay L2-hot across tokens!
  const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(p));
  const float2 f0 = bf16x2_to_f32x2(raw.x);
  const float2 f1 = bf16x2_to_f32x2(raw.y);
  v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
}

template <int WARPS>
struct alignas(16) SwaFusedSmem {
  float s_q[kSwaGroup][kSwaD];          // 1,536 B
  float s_r[kSwaGroup][kSwaDRel];       //   192 B
  uint16_t s_knew[kSwaD];               //   256 B
  uint16_t s_vnew[kSwaD];               //   256 B
  union {
    float s_red_o[kSwaGroup][WARPS][kSwaD]; // 6,144 B (4w) / 9,216 B (6w) -> 1-barrier Stage 4!
    struct {
      float pm[kSwaGroup][64];              //   768 B: Stage 5 parallel split max cache
      float pl[kSwaGroup][64];              //   768 B: Stage 5 parallel split denom cache
      float pcorr[kSwaGroup][64];           //   768 B: Stage 5 precomputed exp2(m - m_max)
    } st5;
  };
  float s_red_m[WARPS][kSwaGroup];      //    48 B (4w) /    72 B (6w)
  float s_red_l[WARPS][kSwaGroup];      //    48 B (4w) /    72 B (6w)
  float s_kv_norm[4];                   //    16 B
  uint32_t s_is_last;                   //     4 B
};
static_assert(sizeof(SwaFusedSmem<6>) <= 12288, "SwaFusedSmem<6> must fit in 12 KiB");

template <int WARPS, bool USE_PDL, bool COHERENT_IO = false>
__device__ __forceinline__ void swa_decode_fused_gqa3_phase(
    const SwaDecodeArgs &a,
    int bh,
    int sp,
    int tid,
    void *smem_raw)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  auto &sm = *reinterpret_cast<SwaFusedSmem<WARPS> *>(smem_raw);
  const int b = bh / kSwaHkv;
  const int kvh = bh - b * kSwaHkv;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_splits = a.num_splits;
  const bool is_last_split = (sp == num_splits - 1);

  // Pre-PDL metadata + split bounds so empty splits exit immediately without touching Q/R/sconv!
  const int seq_len = a.seq_lens[b];
  const int q_pos = seq_len - 1;
  const int first = (q_pos > a.window_size) ? (q_pos - a.window_size) : 0;
  const int hist_len = (seq_len > 0) ? (q_pos - first) : 0;
  const int tok_lo = first + (hist_len * sp) / num_splits;
  const int tok_hi = first + (hist_len * (sp + 1)) / num_splits;
  const bool empty_split = (seq_len > 0) && (tok_lo >= tok_hi) && !is_last_split;

  float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
  if (!empty_split && warp < kSwaGroup) {
    const int qh = kvh * kSwaGroup + warp;
    const int base_q = qh * kSwaD + lane * 4;
    qs0 = swa_read_w(a.q_scale, base_q + 0, a.scale_is_f32);
    qs1 = swa_read_w(a.q_scale, base_q + 1, a.scale_is_f32);
    qs2 = swa_read_w(a.q_scale, base_q + 2, a.scale_is_f32);
    qs3 = swa_read_w(a.q_scale, base_q + 3, a.scale_is_f32);
  }

  // Pre-PDL static K/V sconv weights & cache prefix (only on sp == num_splits - 1, tid < 128!).
  float kw[kSwaW], vw[kSwaW];
  float k_pre[kSwaW - 1], v_pre[kSwaW - 1];
  int64_t sconv_slot = 0;
  bool has_cache = false;
  if (is_last_split && tid < kSwaD) {
    const int ch = kvh * kSwaD + tid;
    sconv_slot = a.sconv_indices[b];
    has_cache = (a.sconv_mask[b] != 0) && (sconv_slot > 0);
    #pragma unroll
    for (int tap = 0; tap < kSwaW; ++tap) {
      kw[tap] = swa_bf_round(swa_read_w(a.k_sconv_w, int64_t(ch) * a.sw0 + int64_t(tap) * a.sw1, a.w_is_f32));
      vw[tap] = swa_bf_round(swa_read_w(a.v_sconv_w, int64_t(ch) * a.sw0 + int64_t(tap) * a.sw1, a.w_is_f32));
    }
    #pragma unroll
    for (int lag = 1; lag < kSwaW; ++lag) {
      const int64_t off = sconv_slot * a.sc0 + int64_t(kSwaW - 1 - lag) * a.sc1 + ch;
      k_pre[lag - 1] = has_cache ? bf16_to_f32(a.k_sconv_cache[off]) : 0.0f;
      v_pre[lag - 1] = has_cache ? bf16_to_f32(a.v_sconv_cache[off]) : 0.0f;
    }
  }

  if constexpr (USE_PDL) pdl_wait();

  if (seq_len <= 0) {
    if (is_last_split && tid < kSwaD) {
      #pragma unroll
      for (int g = 0; g < kSwaGroup; ++g) {
        const int qh = kvh * kSwaGroup + g;
        swa_st_u16<COHERENT_IO>(a.out_bf16 + size_t(b) * (kSwaHq * kSwaD) + qh * kSwaD + tid, 0u);
      }
    }
    if constexpr (USE_PDL) pdl_launch_dependents();
    return;
  }

  const uint16_t *proj_row = a.projected + size_t(b) * a.proj_stride;

  if (!empty_split) {
    // Stage 1: In-register Q L2-clip (warps 0..2) and R L2-clip (warp 3).
  if (warp < kSwaGroup) {
    const int qh = kvh * kSwaGroup + warp;
    float q0, q1, q2, q3;
    swa_load_bf16_x4<COHERENT_IO>(proj_row + kOffQ + qh * kSwaD + lane * 4, q0, q1, q2, q3);
    q0 = __fmul_rn(q0, qs0);
    q1 = __fmul_rn(q1, qs1);
    q2 = __fmul_rn(q2, qs2);
    q3 = __fmul_rn(q3, qs3);
    const float sq = __fmaf_rn(q0, q0, __fmaf_rn(q1, q1, __fmaf_rn(q2, q2, __fmul_rn(q3, q3))));
    const float c = swa_clip_coeff(swa_warp_sum(sq), a.qk_threshold, a.clip_eps);
    sm.s_q[warp][lane * 4 + 0] = swa_bf_round(__fmul_rn(q0, c));
    sm.s_q[warp][lane * 4 + 1] = swa_bf_round(__fmul_rn(q1, c));
    sm.s_q[warp][lane * 4 + 2] = swa_bf_round(__fmul_rn(q2, c));
    sm.s_q[warp][lane * 4 + 3] = swa_bf_round(__fmul_rn(q3, c));
  } else if (warp == kSwaGroup) {
    // Warp 3 computes R L2-clip for all 3 Q-heads (16 dims each; lanes 0..15 do 1 head at a time).
    #pragma unroll
    for (int g = 0; g < kSwaGroup; ++g) {
      const int qh = kvh * kSwaGroup + g;
      float rv = 0.0f;
      if (lane < kSwaDRel) {
        const float r_raw = bf16_to_f32(swa_ld_u16<COHERENT_IO>(proj_row + kOffR + qh * kSwaDRel + lane));
        const float rs = swa_read_w(a.r_scale, qh * kSwaDRel + lane, a.scale_is_f32);
        rv = __fmul_rn(r_raw, rs);
      }
      float sq = __fmul_rn(rv, rv);
      sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 8));
      sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 4));
      sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 2));
      sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 1));
      const float c = swa_clip_coeff(sq, a.rel_threshold, a.clip_eps);
      if (lane < kSwaDRel) sm.s_r[g][lane] = swa_bf_round(__fmul_rn(rv, c));
    }
  }

  // Stage 2 (ONLY sp == num_splits - 1): K/V static sconv4 + K L2-clip + V RMSNorm + KV store!
  if (is_last_split) {
    float k_conv = 0.0f, v_conv = 0.0f;
    if (tid < kSwaD) {
      const int ch = kvh * kSwaD + tid;
      const float k_cur = bf16_to_f32(swa_ld_u16<COHERENT_IO>(proj_row + kOffK + ch));
      const float v_cur = bf16_to_f32(swa_ld_u16<COHERENT_IO>(proj_row + kOffV + ch));

      float k_acc = __fmul_rn(k_pre[2], kw[0]);
      k_acc = __fmaf_rn(k_pre[1], kw[1], k_acc);
      k_acc = __fmaf_rn(k_pre[0], kw[2], k_acc);
      k_acc = __fmaf_rn(k_cur, kw[3], k_acc);
      k_conv = swa_bf_round(__fmul_rn(__fadd_rn(k_acc, k_cur), kSwaConvScale));

      float v_acc = __fmul_rn(v_pre[2], vw[0]);
      v_acc = __fmaf_rn(v_pre[1], vw[1], v_acc);
      v_acc = __fmaf_rn(v_pre[0], vw[2], v_acc);
      v_acc = __fmaf_rn(v_cur, vw[3], v_acc);
      v_conv = swa_bf_round(__fmul_rn(__fadd_rn(v_acc, v_cur), kSwaConvScale));

      if (has_cache) {
        const bool track = (a.track_mask != nullptr) && (a.track_mask[b] != 0);
        const int64_t dest = track ? a.track_indices[b] : 0;
        const uint16_t k0 = f32_to_bf16(k_pre[1]), k1 = f32_to_bf16(k_pre[0]), k2 = f32_to_bf16(k_cur);
        const uint16_t v0 = f32_to_bf16(v_pre[1]), v1 = f32_to_bf16(v_pre[0]), v2 = f32_to_bf16(v_cur);
        a.k_sconv_cache[sconv_slot * a.sc0 + 0 * a.sc1 + ch] = k0;
        a.k_sconv_cache[sconv_slot * a.sc0 + 1 * a.sc1 + ch] = k1;
        a.k_sconv_cache[sconv_slot * a.sc0 + 2 * a.sc1 + ch] = k2;
        a.v_sconv_cache[sconv_slot * a.sc0 + 0 * a.sc1 + ch] = v0;
        a.v_sconv_cache[sconv_slot * a.sc0 + 1 * a.sc1 + ch] = v1;
        a.v_sconv_cache[sconv_slot * a.sc0 + 2 * a.sc1 + ch] = v2;
        if (track) {
          a.k_sconv_cache[dest * a.sc0 + 0 * a.sc1 + ch] = k0;
          a.k_sconv_cache[dest * a.sc0 + 1 * a.sc1 + ch] = k1;
          a.k_sconv_cache[dest * a.sc0 + 2 * a.sc1 + ch] = k2;
          a.v_sconv_cache[dest * a.sc0 + 0 * a.sc1 + ch] = v0;
          a.v_sconv_cache[dest * a.sc0 + 1 * a.sc1 + ch] = v1;
          a.v_sconv_cache[dest * a.sc0 + 2 * a.sc1 + ch] = v2;
        }
      }
    }

    // Reduce K L2 norm across warps 0..3.
    if (warp < 4) {
      const float k_wsq = swa_warp_sum(__fmul_rn(k_conv, k_conv));
      if (lane == 0) sm.s_kv_norm[warp] = k_wsq;
    }
    __syncthreads();
    uint16_t k_out = 0u;
    if (tid < kSwaD) {
      const float k_tot = (sm.s_kv_norm[0] + sm.s_kv_norm[1]) + (sm.s_kv_norm[2] + sm.s_kv_norm[3]);
      const float k_c = swa_clip_coeff(k_tot, a.qk_threshold, a.clip_eps);
      k_out = f32_to_bf16(__fmul_rn(k_conv, k_c));
      sm.s_knew[tid] = k_out;
    }
    __syncthreads();

    // Reduce V RMSNorm across warps 0..3.
    if (warp < 4) {
      const float v_wsq = swa_warp_sum(__fmul_rn(v_conv, v_conv));
      if (lane == 0) sm.s_kv_norm[warp] = v_wsq;
    }
    __syncthreads();
    if (tid < kSwaD) {
      const float v_tot = (sm.s_kv_norm[0] + sm.s_kv_norm[1]) + (sm.s_kv_norm[2] + sm.s_kv_norm[3]);
      const float v_c = swa_rsqrt_approx(__fmaf_rn(v_tot, 0.0078125f, a.norm_eps));
      const uint16_t v_out = f32_to_bf16(__fmul_rn(v_conv, v_c));
      sm.s_vnew[tid] = v_out;

      // Scatter K/V directly into the SWA KV cache slot (eliminates kv_layers.store launch!).
      const int64_t wloc = a.write_locs_is_i32
          ? int64_t(static_cast<const int32_t *>(a.write_locs)[b])
          : static_cast<const int64_t *>(a.write_locs)[b];
      if (wloc >= 0) {
        const size_t kv_off = (size_t(wloc) * kSwaHkv + kvh) * kSwaD + tid;
        a.k_cache[kv_off] = k_out;
        a.v_cache[kv_off] = v_out;
      }
    }
  }
  __syncthreads();

  // Load our 3 Q-heads' 4 dims per lane into registers (12 regs).
  float q_r[kSwaGroup][4];
  #pragma unroll
  for (int g = 0; g < kSwaGroup; ++g) {
    q_r[g][0] = sm.s_q[g][lane * 4 + 0];
    q_r[g][1] = sm.s_q[g][lane * 4 + 1];
    q_r[g][2] = sm.s_q[g][lane * 4 + 2];
    q_r[g][3] = sm.s_q[g][lane * 4 + 3];
  }

  // Stage 3: GROUP=3 Split-K Sliding-Window Attention over [first, q_pos) (+ q_pos on last split).
  const int32_t *pt_row = a.page_table + size_t(b) * a.page_table_stride;

  float m_w[kSwaGroup] = {-INFINITY, -INFINITY, -INFINITY};
  float l_w[kSwaGroup] = {0.0f, 0.0f, 0.0f};
  float o_w[kSwaGroup][4];
  #pragma unroll
  for (int g = 0; g < kSwaGroup; ++g) o_w[g][0] = o_w[g][1] = o_w[g][2] = o_w[g][3] = 0.0f;

  auto attend_one_kv = [&](int pos, float k0, float k1, float k2, float k3,
                           float v0, float v1, float v2, float v3) {
    const int dist = q_pos - pos;
    float rb[kSwaGroup] = {0.0f, 0.0f, 0.0f};
    if (unsigned(dist) < unsigned(kSwaRelExtent)) {
      const float rp = (lane < kSwaDRel)
          ? bf16_to_f32(__ldg(a.rel_proj_T + size_t(dist) * kSwaDRel + lane))
          : 0.0f;
      #pragma unroll
      for (int g = 0; g < kSwaGroup; ++g) {
        float acc_r = (lane < kSwaDRel) ? __fmul_rn(sm.s_r[g][lane], rp) : 0.0f;
        acc_r = __fadd_rn(acc_r, __shfl_xor_sync(0xFFFFFFFFu, acc_r, 8));
        acc_r = __fadd_rn(acc_r, __shfl_xor_sync(0xFFFFFFFFu, acc_r, 4));
        acc_r = __fadd_rn(acc_r, __shfl_xor_sync(0xFFFFFFFFu, acc_r, 2));
        acc_r = __fadd_rn(acc_r, __shfl_xor_sync(0xFFFFFFFFu, acc_r, 1));
        rb[g] = swa_bf_round(__shfl_sync(0xFFFFFFFFu, acc_r, 0));
      }
    }

    #pragma unroll
    for (int g = 0; g < kSwaGroup; ++g) {
      float dot = __fmaf_rn(q_r[g][0], k0,
                  __fmaf_rn(q_r[g][1], k1,
                  __fmaf_rn(q_r[g][2], k2, __fmul_rn(q_r[g][3], k3))));
      const float score = __fmaf_rn(swa_warp_sum(dot), a.softmax_scale, rb[g]);
      const float m_old = m_w[g];
      const float m_new = fmaxf(m_old, score);
      const float alpha = (m_old == -INFINITY) ? 0.0f : swa_exp2_ftz((m_old - m_new) * kSwaLog2E);
      const float p = swa_exp2_ftz((score - m_new) * kSwaLog2E);
      l_w[g] = __fmaf_rn(l_w[g], alpha, p);
      o_w[g][0] = __fmaf_rn(o_w[g][0], alpha, __fmul_rn(p, v0));
      o_w[g][1] = __fmaf_rn(o_w[g][1], alpha, __fmul_rn(p, v1));
      o_w[g][2] = __fmaf_rn(o_w[g][2], alpha, __fmul_rn(p, v2));
      o_w[g][3] = __fmaf_rn(o_w[g][3], alpha, __fmul_rn(p, v3));
      m_w[g] = m_new;
    }
  };

  auto load_hist_slot = [&](int pos) -> size_t {
    if (a.page_size == 1) return size_t(__ldg(pt_row + pos));
    const int p_idx = pos / a.page_size;
    const int page = __ldg(pt_row + p_idx);
    return size_t(page) * a.page_size + size_t(pos - p_idx * a.page_size);
  };

  const int half_id = lane >> 4;
  const int r_dim = lane & 15;
  int pos = tok_lo + warp;

  if (pos + WARPS < tok_hi) {
    // 2-stage software-pipelined paired-token loop (hides KV load latency behind softmax + V-FMAs!).
    size_t kv_base0 = (load_hist_slot(pos) * kSwaHkv + kvh) * kSwaD + lane * 4;
    size_t kv_base1 = (load_hist_slot(pos + WARPS) * kSwaHkv + kvh) * kSwaD + lane * 4;
    uint2 kr0 = __ldg(reinterpret_cast<const uint2 *>(a.k_cache + kv_base0));
    uint2 kr1 = __ldg(reinterpret_cast<const uint2 *>(a.k_cache + kv_base1));
    uint2 vr0 = __ldg(reinterpret_cast<const uint2 *>(a.v_cache + kv_base0));
    uint2 vr1 = __ldg(reinterpret_cast<const uint2 *>(a.v_cache + kv_base1));

    #pragma unroll 1
    for (; pos + WARPS < tok_hi; pos += 2 * WARPS) {
      const int pos0 = pos;
      const int pos1 = pos + WARPS;
      const int npos = pos + 2 * WARPS;
      const bool has_next = (npos + WARPS < tok_hi);
      uint2 nkr0{}, nkr1{}, nvr0{}, nvr1{};
      if (has_next) {
        const size_t nbase0 = (load_hist_slot(npos) * kSwaHkv + kvh) * kSwaD + lane * 4;
        const size_t nbase1 = (load_hist_slot(npos + WARPS) * kSwaHkv + kvh) * kSwaD + lane * 4;
        nkr0 = __ldg(reinterpret_cast<const uint2 *>(a.k_cache + nbase0));
        nkr1 = __ldg(reinterpret_cast<const uint2 *>(a.k_cache + nbase1));
        nvr0 = __ldg(reinterpret_cast<const uint2 *>(a.v_cache + nbase0));
        nvr1 = __ldg(reinterpret_cast<const uint2 *>(a.v_cache + nbase1));
      }

      const float2 k0a = bf16x2_to_f32x2(kr0.x), k0b = bf16x2_to_f32x2(kr0.y);
      const float2 k1a = bf16x2_to_f32x2(kr1.x), k1b = bf16x2_to_f32x2(kr1.y);
      const float2 v0a = bf16x2_to_f32x2(vr0.x), v0b = bf16x2_to_f32x2(vr0.y);
      const float2 v1a = bf16x2_to_f32x2(vr1.x), v1b = bf16x2_to_f32x2(vr1.y);

      const int my_dist = q_pos - ((half_id == 0) ? pos0 : pos1);
      const float my_rp = (unsigned(my_dist) < unsigned(kSwaRelExtent))
          ? bf16_to_f32(__ldg(a.rel_proj_T + size_t(my_dist) * kSwaDRel + r_dim))
          : 0.0f;

      #pragma unroll
      for (int g = 0; g < kSwaGroup; ++g) {
        float acc_r = __fmul_rn(sm.s_r[g][r_dim], my_rp);
        acc_r = __fadd_rn(acc_r, __shfl_xor_sync(0xFFFFFFFFu, acc_r, 8));
        acc_r = __fadd_rn(acc_r, __shfl_xor_sync(0xFFFFFFFFu, acc_r, 4));
        acc_r = __fadd_rn(acc_r, __shfl_xor_sync(0xFFFFFFFFu, acc_r, 2));
        acc_r = __fadd_rn(acc_r, __shfl_xor_sync(0xFFFFFFFFu, acc_r, 1));
        const float my_rb = swa_bf_round(acc_r);

        const float d0 = __fmaf_rn(q_r[g][0], k0a.x,
                         __fmaf_rn(q_r[g][1], k0a.y,
                         __fmaf_rn(q_r[g][2], k0b.x, __fmul_rn(q_r[g][3], k0b.y))));
        const float d1 = __fmaf_rn(q_r[g][0], k1a.x,
                         __fmaf_rn(q_r[g][1], k1a.y,
                         __fmaf_rn(q_r[g][2], k1b.x, __fmul_rn(q_r[g][3], k1b.y))));
        const float keep = (half_id == 0) ? d0 : d1;
        const float send = (half_id == 0) ? d1 : d0;
        float hsum = __fadd_rn(keep, __shfl_xor_sync(0xFFFFFFFFu, send, 16));
        hsum = __fadd_rn(hsum, __shfl_xor_sync(0xFFFFFFFFu, hsum, 8));
        hsum = __fadd_rn(hsum, __shfl_xor_sync(0xFFFFFFFFu, hsum, 4));
        hsum = __fadd_rn(hsum, __shfl_xor_sync(0xFFFFFFFFu, hsum, 2));
        hsum = __fadd_rn(hsum, __shfl_xor_sync(0xFFFFFFFFu, hsum, 1));
        const float my_sc = __fmaf_rn(hsum, a.softmax_scale, my_rb);
        const float oth_sc = __shfl_xor_sync(0xFFFFFFFFu, my_sc, 16);
        const float sc0 = (half_id == 0) ? my_sc : oth_sc;
        const float sc1 = (half_id == 0) ? oth_sc : my_sc;

        const float m_old = m_w[g];
        const float m_new = fmaxf(m_old, fmaxf(sc0, sc1));
        const float alpha = (m_old == -INFINITY) ? 0.0f : swa_exp2_ftz((m_old - m_new) * kSwaLog2E);
        const float p0 = swa_exp2_ftz((sc0 - m_new) * kSwaLog2E);
        const float p1 = swa_exp2_ftz((sc1 - m_new) * kSwaLog2E);
        l_w[g] = __fmaf_rn(l_w[g], alpha, __fadd_rn(p0, p1));
        o_w[g][0] = __fmaf_rn(p1, v1a.x, __fmaf_rn(o_w[g][0], alpha, __fmul_rn(p0, v0a.x)));
        o_w[g][1] = __fmaf_rn(p1, v1a.y, __fmaf_rn(o_w[g][1], alpha, __fmul_rn(p0, v0a.y)));
        o_w[g][2] = __fmaf_rn(p1, v1b.x, __fmaf_rn(o_w[g][2], alpha, __fmul_rn(p0, v0b.x)));
        o_w[g][3] = __fmaf_rn(p1, v1b.y, __fmaf_rn(o_w[g][3], alpha, __fmul_rn(p0, v0b.y)));
        m_w[g] = m_new;
      }
      kr0 = nkr0; kr1 = nkr1; vr0 = nvr0; vr1 = nvr1;
    }
  }
  if (pos < tok_hi) {
    const size_t kv_base = (load_hist_slot(pos) * kSwaHkv + kvh) * kSwaD + lane * 4;
    float k0, k1, k2, k3, v0, v1, v2, v3;
    swa_load_bf16_x4_stream(a.k_cache + kv_base, k0, k1, k2, k3);
    swa_load_bf16_x4_stream(a.v_cache + kv_base, v0, v1, v2, v3);
    attend_one_kv(pos, k0, k1, k2, k3, v0, v1, v2, v3);
  }

  // Current token (pos == q_pos) handled ONLY by warp 0 of sp == num_splits - 1 from SMEM!
  if (is_last_split && warp == 0) {
    float k0, k1, k2, k3, v0, v1, v2, v3;
    swa_load_bf16_x4(sm.s_knew + lane * 4, k0, k1, k2, k3);
    swa_load_bf16_x4(sm.s_vnew + lane * 4, v0, v1, v2, v3);
    attend_one_kv(q_pos, k0, k1, k2, k3, v0, v1, v2, v3);
  }

  // Stage 4: Single-barrier warp reduction in SMEM -> vectorized float4 partial store (or direct output)!
  #pragma unroll
  for (int g = 0; g < kSwaGroup; ++g) {
    if (lane == 0) {
      sm.s_red_m[warp][g] = m_w[g];
      sm.s_red_l[warp][g] = l_w[g];
    }
    reinterpret_cast<float4 *>(sm.s_red_o[g][warp])[lane] =
        make_float4(o_w[g][0], o_w[g][1], o_w[g][2], o_w[g][3]);
  }
  __syncthreads();

  if (warp < kSwaGroup) {
    const int g = warp;
    const int qh = kvh * kSwaGroup + g;
    float m_sp = sm.s_red_m[0][g];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) m_sp = fmaxf(m_sp, sm.s_red_m[w][g]);
    float l_sp = 0.0f;
    float4 o_sp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (m_sp > -INFINITY) {
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        const float mw = sm.s_red_m[w][g];
        if (mw > -INFINITY) {
          const float corr = swa_exp2_ftz((mw - m_sp) * kSwaLog2E);
          l_sp = __fmaf_rn(corr, sm.s_red_l[w][g], l_sp);
          const float4 ow = reinterpret_cast<const float4 *>(sm.s_red_o[g][w])[lane];
          o_sp.x = __fmaf_rn(corr, ow.x, o_sp.x);
          o_sp.y = __fmaf_rn(corr, ow.y, o_sp.y);
          o_sp.z = __fmaf_rn(corr, ow.z, o_sp.z);
          o_sp.w = __fmaf_rn(corr, ow.w, o_sp.w);
        }
      }
    }
    if (num_splits == 1) {
      const float inv_l = (m_sp > -INFINITY && l_sp > 0.0f) ? __fdividef(1.0f, l_sp) : 0.0f;
      const float lse = (m_sp > -INFINITY) ? (m_sp + logf(l_sp)) : -INFINITY;
      const float sink_v = bf16_to_f32(swa_ld_u16<COHERENT_IO>(proj_row + kOffSinks + qh));
      const float s_scale = inv_l * swa_sigmoid_approx(lse - sink_v);
      float g0, g1, g2, g3;
      swa_load_bf16_x4<COHERENT_IO>(proj_row + kOffGate + qh * kSwaD + lane * 4, g0, g1, g2, g3);
      uint16_t *dst = a.out_bf16 + size_t(b) * (kSwaHq * kSwaD) + qh * kSwaD + lane * 4;
      swa_st_u16<COHERENT_IO>(dst + 0, f32_to_bf16(o_sp.x * s_scale * swa_sigmoid_approx(g0)));
      swa_st_u16<COHERENT_IO>(dst + 1, f32_to_bf16(o_sp.y * s_scale * swa_sigmoid_approx(g1)));
      swa_st_u16<COHERENT_IO>(dst + 2, f32_to_bf16(o_sp.z * s_scale * swa_sigmoid_approx(g2)));
      swa_st_u16<COHERENT_IO>(dst + 3, f32_to_bf16(o_sp.w * s_scale * swa_sigmoid_approx(g3)));
    } else {
      const size_t stat = (size_t(sp) * a.B + b) * kSwaHq + qh;
      st_global_cg_f32x4(a.part_o + stat * kSwaD + lane * 4, o_sp);
      if (lane == 0) {
        st_global_cg_f32(a.part_m + stat, m_sp);
        st_global_cg_f32(a.part_l + stat, l_sp);
      }
    }
  }
  } else {
    // Empty split fast exit: write -INF / 0.0 for all 3 Q-heads without touching Q/R/sconv!
    if (tid < kSwaGroup) {
      const int qh = kvh * kSwaGroup + tid;
      const size_t stat = (size_t(sp) * a.B + b) * kSwaHq + qh;
      st_global_cg_f32(a.part_m + stat, -INFINITY);
      st_global_cg_f32(a.part_l + stat, 0.0f);
    }
  }

  if (num_splits == 1) {
    if constexpr (USE_PDL) pdl_launch_dependents();
    return;
  }

  // Stage 5: Last-CTA warp-per-Q-head vectorized float4 split-K combine + gate + sink!
  __syncthreads();
  if (tid == 0) {
    fence_acq_rel_gpu();
    const uint32_t prev = atom_acq_rel_add_u32(a.split_cnt + bh, 1u);
    if (prev == uint32_t(num_splits - 1)) {
      st_global_rel_u32(a.split_cnt + bh, 0u);
      sm.s_is_last = 1u;
    } else {
      sm.s_is_last = 0u;
    }
  }
  __syncthreads();
  if (!sm.s_is_last) {
    if constexpr (USE_PDL) pdl_launch_dependents();
    return;
  }
  fence_acq_rel_gpu();

  // Warps 0, 1, 2 each own 1 Q-head in parallel (32 lanes x float4 = 128 head dims!).
  if (warp < kSwaGroup) {
    const int g = warp;
    const int qh = kvh * kSwaGroup + g;
    // Load split stats lane-parallel (up to 64 splits in 2 parallel batches -> zero serial scan!).
    float m_lo = -INFINITY, m_hi = -INFINITY;
    float l_lo = 0.0f, l_hi = 0.0f;
    if (lane < num_splits) {
      const size_t st0 = (size_t(lane) * a.B + b) * kSwaHq + qh;
      m_lo = ld_global_cg_f32(a.part_m + st0);
      l_lo = ld_global_cg_f32(a.part_l + st0);
    }
    if (lane + 32 < num_splits) {
      const size_t st1 = (size_t(lane + 32) * a.B + b) * kSwaHq + qh;
      m_hi = ld_global_cg_f32(a.part_m + st1);
      l_hi = ld_global_cg_f32(a.part_l + st1);
    }
    float m_max = fmaxf(m_lo, m_hi);
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, 16));
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, 8));
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, 4));
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, 2));
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, 1));

    const float c_lo = (m_lo > -INFINITY && m_max > -INFINITY) ? swa_exp2_ftz((m_lo - m_max) * kSwaLog2E) : 0.0f;
    const float c_hi = (m_hi > -INFINITY && m_max > -INFINITY) ? swa_exp2_ftz((m_hi - m_max) * kSwaLog2E) : 0.0f;
    if (lane < num_splits) sm.st5.pcorr[g][lane] = c_lo;
    if (lane + 32 < num_splits) sm.st5.pcorr[g][lane + 32] = c_hi;
    const float l_tot = swa_warp_sum(__fmaf_rn(c_lo, l_lo, __fmul_rn(c_hi, l_hi)));
    __syncwarp();

    float4 o_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (m_max > -INFINITY) {
      #pragma unroll 1
      for (int s = 0; s < num_splits; ++s) {
        const float corr = sm.st5.pcorr[g][s];
        if (corr > 0.0f) {
          const size_t stat = (size_t(s) * a.B + b) * kSwaHq + qh;
          const float4 ov = ld_global_cg_f32x4(a.part_o + stat * kSwaD + lane * 4);
          o_tot.x = __fmaf_rn(corr, ov.x, o_tot.x);
          o_tot.y = __fmaf_rn(corr, ov.y, o_tot.y);
          o_tot.z = __fmaf_rn(corr, ov.z, o_tot.z);
          o_tot.w = __fmaf_rn(corr, ov.w, o_tot.w);
        }
      }
    }
    const float inv_l = (m_max > -INFINITY && l_tot > 0.0f) ? __fdividef(1.0f, l_tot) : 0.0f;
    const float lse = (m_max > -INFINITY) ? (m_max + logf(l_tot)) : -INFINITY;
    const float sink_v = bf16_to_f32(swa_ld_u16<COHERENT_IO>(proj_row + kOffSinks + qh));
    const float s_scale = inv_l * swa_sigmoid_approx(lse - sink_v);
    float g0, g1, g2, g3;
    swa_load_bf16_x4<COHERENT_IO>(proj_row + kOffGate + qh * kSwaD + lane * 4, g0, g1, g2, g3);
    uint16_t *dst = a.out_bf16 + size_t(b) * (kSwaHq * kSwaD) + qh * kSwaD + lane * 4;
    swa_st_u16<COHERENT_IO>(dst + 0, f32_to_bf16(o_tot.x * s_scale * swa_sigmoid_approx(g0)));
    swa_st_u16<COHERENT_IO>(dst + 1, f32_to_bf16(o_tot.y * s_scale * swa_sigmoid_approx(g1)));
    swa_st_u16<COHERENT_IO>(dst + 2, f32_to_bf16(o_tot.z * s_scale * swa_sigmoid_approx(g2)));
    swa_st_u16<COHERENT_IO>(dst + 3, f32_to_bf16(o_tot.w * s_scale * swa_sigmoid_approx(g3)));
  }
  if constexpr (USE_PDL) pdl_launch_dependents();
#endif
}

__global__ __launch_bounds__(kSwaThreads, 6) void swa_decode_fused_gqa3_kernel(SwaDecodeArgs a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ SwaFusedSmem<kSwaWarps> sm;
  swa_decode_fused_gqa3_phase<kSwaWarps, true>(a, int(blockIdx.x), int(blockIdx.y), threadIdx.x, &sm);
#endif
}

} // namespace swa
} // namespace sglang_trellis
