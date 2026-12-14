// SPDX-License-Identifier: FSL-1.1-ALv2
// Copyright 2026 Synoros
//
// 1-Launch BF16 Tensor-Core (`mma.m16n8k16`) GROUP=3 Sliding-Window (SWA) TARGET_VERIFY
// Attention (`bs=1, V <= 8`) on SM80+/SM120.
//
// Replaces the scalar shuffle-dot loop (~1 us/KV-tok -> 2.9–7.0 ms across 40 visits) with
// warp-level BF16 HMMA (`Q[8,128] @ K^T[128,16]` + `P[8,16] @ V[16,128]`):
//   - Grid: (8 kv_heads, max_splits), Block: 128 threads (4 warps).
//   - Dynamic on-device `eff_splits` from `seq_lens[0]` (100% CUDA-Graph safe):
//     `eff_splits = 1` for `hist_count <= 32` (zero `part_o` / fence / Stage-4 combine!).
//   - Warps 0, 1, 2 each own one Q-head `g in {0,1,2}` across ALL `V <= 8` tokens simultaneously
//     inside a single `m16n8k16` tile (row = `lane >> 2` = token `0..7`, `t = lane & 3` = 2 cols).
//   - `tile_n = 16` KV tokens/tile: 100% K=16 utilization on `P @ V`, zero warp-shuffles on
//     `Q @ K^T` and `R @ rel_proj_T`, only 2-step 4-lane shuffles for online softmax!
//   - Two KV buffers let the second paged gather overlap the first attention tile.

#pragma once

#include "swa_decode_fused.cuh"

namespace sglang_trellis {
namespace swa {

constexpr int kVerifyMaxV = 8;
constexpr int kVerifyKvTile = 16;
constexpr int kVerifyDPad = 136; // 128 + 8 BF16 padding -> 68 uint32 stride = zero bank conflicts!
constexpr int kVerifyRelWin = kVerifyMaxV + kVerifyKvTile - 1; // 23 unique relative distances per tile

struct SwaVerifyArgs {
  // Raw projected [V, proj_stride] BF16 from b5c_hmma_kvqr_3src.
  const uint16_t *projected;
  int proj_stride;

  // Static W=4 K/V sconv weights, caches & verify intermediate windows.
  const void *k_sconv_w;         // [1024, 4] BF16 or FP32
  const void *v_sconv_w;         // [1024, 4] BF16 or FP32
  int64_t sw0;
  int64_t sw1;
  int w_is_f32;

  const uint16_t *k_sconv_cache; // [pool, 3, 1024] BF16 (read-only during verify!)
  const uint16_t *v_sconv_cache; // [pool, 3, 1024] BF16
  int64_t sc0;
  int64_t sc1;
  const int64_t *sconv_indices;  // [1] safe_idx for seq 0
  const uint8_t *sconv_mask;     // [1] cache_mask for seq 0

  uint16_t *k_window;            // [num_win_rows, max_V, 3, 1024] BF16 (nullable)
  uint16_t *v_window;            // [num_win_rows, max_V, 3, 1024] BF16 (nullable)
  int64_t k_swb, k_swt, k_sww;
  int64_t v_swb, v_swt, v_sww;
  const int32_t *window_rows;    // [1] optional window row index (nullable -> row 0)

  // Q/R L2-clip scales + pre-transposed rel_proj_T [1024, 16] BF16.
  const void *q_scale;           // [3072] BF16 or FP32
  const void *r_scale;           // [384] BF16 or FP32
  int scale_is_f32;
  const uint16_t *rel_proj_T;    // [1024, 16] BF16

  // Paged BF16 SWA KV cache ([num_pages, page_size, 8, 128], contiguous).
  uint16_t *k_cache;
  uint16_t *v_cache;
  int page_size;
  const int32_t *page_table;     // [1, page_table_stride]
  int page_table_stride;
  const int32_t *seq_lens;       // [1] total seq_len INCLUDING the V verify tokens
  const void *write_locs;        // [V] int64 or int32 physical SWA slots
  int write_locs_is_i32;

  // Attention constants.
  float softmax_scale;
  float qk_threshold;
  float rel_threshold;
  float clip_eps;
  float norm_eps;
  int window_size;               // config.sliding_window_size - 1 (1023)

  // Split-K coherent scratch & output.
  float *part_o;                 // [num_splits * V * 24 * 128]
  float *part_m;                 // [V, 24, active_splits]
  float *part_l;                 // [V, 24, active_splits]
  uint32_t *split_cnt;           // [8] zero-initialized, self-resetting
  uint16_t *out_bf16;            // [V, 3072]
  int V;                         // 1..8 verify tokens for bs=1
  int num_splits;                // 1..64; scratch and split_cnt may be null for 1
};

struct alignas(16) SwaVerifySmem {
  // Always-live new verify KV (Stage 1 -> Stage 3 tail): 4,352 B.
  uint16_t s_knew[kVerifyMaxV][kVerifyDPad]; // 2,176 B
  uint16_t s_vnew[kVerifyMaxV][kVerifyDPad]; // 2,176 B

  union {
    // Stage 1 only:
    struct {
      float k_coeff[kVerifyMaxV], v_inv[kVerifyMaxV];
    } s1;

    // Stage 2 + Stage 3:
    struct {
      uint16_t s_q[kSwaGroup][kVerifyMaxV][kVerifyDPad]; // 6,528 B
      uint16_t s_r[kSwaGroup][kVerifyMaxV][kSwaDRel];    //   768 B
      uint16_t s_ktile[2][kVerifyKvTile][kVerifyDPad];
      uint16_t s_vtile[2][kVerifyKvTile][kVerifyDPad];
      uint16_t s_rel[2][24][kSwaDRel];
      uint16_t zero[8]; // LDSM source for causal/partial tiles
      uint16_t bias[kSwaGroup][kVerifyMaxV][24];
    } attn;
  } u;

  uint32_t s_is_last;
};
static_assert(sizeof(SwaVerifySmem) <= 32 * 1024, "SwaVerifySmem must fit inside 32 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

// Each half warp moves one 128-channel KV row. On Ampere and later these
// copies can stay outstanding across the Q/R clip or the preceding HMMA tile.
__device__ __forceinline__ void verify_copy16(void *dst, const uint16_t *src) {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
#else
  *static_cast<uint4 *>(dst) = __ldg(reinterpret_cast<const uint4 *>(src));
#endif
}

__device__ __forceinline__ void verify_stage_tile(const SwaVerifyArgs &a, SwaVerifySmem &sm,
    int buf, int base, int n, int dist_base, int kvh) {
  const int tid = threadIdx.x;
  const int col = (tid & 15) * 8;
  auto &attn = sm.u.attn;
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int k = (tid >> 4) + 8 * i;
    if (k < n) {
      const int pos = base + k;
      const int pg = a.page_size == 1 ? pos : pos / a.page_size;
      const size_t slot = size_t(__ldg(a.page_table + pg)) * a.page_size + (pos - pg * a.page_size);
      const size_t off = (slot * kSwaHkv + kvh) * kSwaD + col;
      verify_copy16(attn.s_ktile[buf][k] + col, a.k_cache + off);
      verify_copy16(attn.s_vtile[buf][k] + col, a.v_cache + off);
    }
  }
  if (tid < 48) {
    const int dist = dist_base - (kVerifyKvTile - 1) + tid / 2;
    uint16_t *dst = attn.s_rel[buf][tid / 2] + (tid & 1) * 8;
    if (unsigned(dist) < unsigned(kSwaRelExtent)) {
      verify_copy16(dst, a.rel_proj_T + dist * kSwaDRel + (tid & 1) * 8);
    } else {
      *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
    }
  }
  cp_async_commit_portable();
}

// One row address per lane. Matrices 0/1 hold the two column halves
// of keys 0:8; 2/3 do the same for keys 8:16.
__device__ __forceinline__ uint4 verify_load_k(const uint16_t *src) {
  uint4 k;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(k.x), "=r"(k.y), "=r"(k.z), "=r"(k.w)
               : "r"(uint32_t(__cvta_generic_to_shared(src))) : "memory");
  return k;
}

__device__ __forceinline__ uint2 verify_load_q(const uint16_t *src) {
  uint2 q;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(q.x), "=r"(q.y)
               : "r"(uint32_t(__cvta_generic_to_shared(src))) : "memory");
  return q;
}

// Four 8x8 matrices: keys 0:8 and 8:16, then the same for columns 8:16.
// Transpose packs consecutive key pairs into the two words of each MMA B operand.
__device__ __forceinline__ uint4 verify_load_v(const uint16_t *src) {
  uint4 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(uint32_t(__cvta_generic_to_shared(src))) : "memory");
  return v;
}

template <int Width>
__device__ __forceinline__ float verify_lane_sum(float v) {
  #pragma unroll
  for (int x = Width / 2; x; x >>= 1)
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, x));
  return v;
}

template <int Width>
__device__ __forceinline__ float verify_kv_sq(const uint16_t *x, int lane) {
  constexpr int vec = 64 / Width;
  float acc = 0.0f;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    #pragma unroll
    for (int j = 0; j < vec; ++j) {
      const float v = bf16_to_f32(x[half * 64 + (lane % Width) * vec + j]);
      acc = __fmaf_rn(v, v, acc);
    }
  }
  return verify_lane_sum<Width>(acc);
}

template <int D>
__device__ __forceinline__ void verify_clip(const uint16_t *x, const void *scale,
    int is_f32, int off, float threshold, float eps, uint16_t *out) {
  constexpr int chunks = D == kSwaD ? 2 : 1;
  const int col = (threadIdx.x & 7) * 8;
  float values[chunks][8];
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < chunks; ++i) {
    if (col < D) {
      #pragma unroll
      for (int j = 0; j < 8; j += 4) {
        const int idx = off + i * 64 + col + j;
        float *v = values[i] + j;
        swa_load_bf16_x4(x + idx, v[0], v[1], v[2], v[3]);
        if (is_f32) {
          const float4 s = __ldg(reinterpret_cast<const float4 *>(static_cast<const float *>(scale) + idx));
          v[0] *= s.x; v[1] *= s.y; v[2] *= s.z; v[3] *= s.w;
        } else {
          float s0, s1, s2, s3;
          swa_load_bf16_x4(static_cast<const uint16_t *>(scale) + idx, s0, s1, s2, s3);
          v[0] *= s0; v[1] *= s1; v[2] *= s2; v[3] *= s3;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) acc = __fmaf_rn(v[k], v[k], acc);
      }
    }
  }
  const float coeff = swa_clip_coeff(verify_lane_sum<8>(acc), threshold, eps);
  if (out && col < D) {
    #pragma unroll
    for (int i = 0; i < chunks; ++i) {
      #pragma unroll
      for (int j = 0; j < 8; j += 2)
        *reinterpret_cast<uint32_t *>(out + i * 64 + col + j) =
            pack_bf16x2_f32(values[i][j] * coeff, values[i][j + 1] * coeff);
    }
  }
}

// Top-8-rows BF16 m16n8k16 MMA (`A[0..7, 0..15] @ B^T[0..7, 0..15]`).
__device__ __forceinline__ void swa_mma_m8n8k16(
    float &d0, float &d1, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  float z = 0.0f, w = 0.0f;
  mma_m16n8k16_bf16_portable(d0, d1, z, w, a0, 0u, a2, 0u, b0, b1);
}

// 4-lane max/sum reduction within each token group `g = lane >> 2` (masks 1, 2).
__device__ __forceinline__ float swa_grp4_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

__device__ __forceinline__ float swa_grp4_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

__device__ __forceinline__ void verify_output_x4(const SwaVerifyArgs &a, int t, int qh,
    int lane, float4 o_tot, float m_max, float l_tot, uint2 gate, uint16_t sink) {
  const float inv_l = (m_max > -INFINITY && l_tot > 0.0f) ? __fdividef(1.0f, l_tot) : 0.0f;
  const float lse = (m_max > -INFINITY) ? (m_max + logf(l_tot)) : -INFINITY;
  const float s_scale = inv_l * swa_sigmoid_approx(lse - bf16_to_f32(sink));
  const float2 g01 = bf16x2_to_f32x2(gate.x), g23 = bf16x2_to_f32x2(gate.y);
  uint16_t *dst = a.out_bf16 + size_t(t) * (kSwaHq * kSwaD) + qh * kSwaD + lane * 4;
  reinterpret_cast<uint2 *>(dst)[0] = make_uint2(
      pack_bf16x2_f32(o_tot.x * s_scale * swa_sigmoid_approx(g01.x),
                      o_tot.y * s_scale * swa_sigmoid_approx(g01.y)),
      pack_bf16x2_f32(o_tot.z * s_scale * swa_sigmoid_approx(g23.x),
                      o_tot.w * s_scale * swa_sigmoid_approx(g23.y)));
}

#endif // __CUDA_ARCH__ >= 750

__global__ __launch_bounds__(kSwaThreads, 3) void swa_verify_fused_gqa3_kernel(SwaVerifyArgs a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ SwaVerifySmem sm;
  const int kvh = int(blockIdx.x);
  const int sp = int(blockIdx.y); // split 0 owns the new tokens
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int V = a.V;
  const int max_splits = a.num_splits;

  const int seq_len = a.seq_lens[0];
  if (seq_len <= 0) {
    pdl_wait();
    if (sp == 0) {
      for (int t = 0; t < V; ++t)
        for (int g = 0; g < kSwaGroup; ++g)
          a.out_bf16[(t * kSwaHq + kvh * kSwaGroup + g) * kSwaD + tid] = 0;
    }
    pdl_launch_dependents();
    return;
  }
  const int prefix_len = max(0, seq_len - V);
  const int win_lo = max(0, prefix_len - a.window_size);
  const int hist_count = max(0, prefix_len - win_lo);

  // With more than two history tiles, overlap the serial sconv tail with
  // independent history CTAs. Keep tiny prefixes on the no-combine path.
  const int tiles = (hist_count + kVerifyKvTile - 1) / kVerifyKvTile;
  const int num_splits = tiles <= 2 ? 1 : min(max_splits, 1 + (tiles + 1) / 2);
  if (sp >= num_splits) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const bool owns_tail = (sp == 0);
  // Split whole tiles, not tokens. The single-CTA path includes both prefix and tail.
  const int parts = max(1, num_splits - 1);
  const int tok_lo = owns_tail ? win_lo : win_lo + (tiles * (sp - 1) / parts) * kVerifyKvTile;
  const int tok_hi = num_splits == 1 ? prefix_len : min(prefix_len, win_lo + (tiles * sp / parts) * kVerifyKvTile);

  // -------------------------------------------------------------------------
  // Stage 1 (`owns_tail` ONLY): Static W=4 k/v_sconv + verify window save
  // + K L2-clip / V RMSNorm + SWA KV cache scatter -> `sm.s_knew` / `sm.s_vnew`.
  // -------------------------------------------------------------------------
  if (owns_tail) {
    const int ch = kvh * kSwaD + tid;
    const int64_t sconv_slot = a.sconv_indices[0];
    const bool in_pool = (a.sconv_mask[0] != 0);
    const bool has_cache = in_pool && (sconv_slot > 0);
    const int64_t win_row = (a.window_rows != nullptr) ? int64_t(a.window_rows[0]) : 0;

    float kw[4], vw[4];
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      kw[tap] = swa_bf_round(swa_read_w(a.k_sconv_w, int64_t(ch) * a.sw0 + int64_t(tap) * a.sw1, a.w_is_f32));
      vw[tap] = swa_bf_round(swa_read_w(a.v_sconv_w, int64_t(ch) * a.sw0 + int64_t(tap) * a.sw1, a.w_is_f32));
    }
    uint16_t kc_raw0 = 0u, kc_raw1 = 0u, kc_raw2 = 0u;
    uint16_t vc_raw0 = 0u, vc_raw1 = 0u, vc_raw2 = 0u;
    if (in_pool) {
      kc_raw0 = a.k_sconv_cache[sconv_slot * a.sc0 + 0 * a.sc1 + ch];
      kc_raw1 = a.k_sconv_cache[sconv_slot * a.sc0 + 1 * a.sc1 + ch];
      kc_raw2 = a.k_sconv_cache[sconv_slot * a.sc0 + 2 * a.sc1 + ch];
      vc_raw0 = a.v_sconv_cache[sconv_slot * a.sc0 + 0 * a.sc1 + ch];
      vc_raw1 = a.v_sconv_cache[sconv_slot * a.sc0 + 1 * a.sc1 + ch];
      vc_raw2 = a.v_sconv_cache[sconv_slot * a.sc0 + 2 * a.sc1 + ch];
    }
    float kc0 = has_cache ? bf16_to_f32(kc_raw0) : 0.0f;
    float kc1 = has_cache ? bf16_to_f32(kc_raw1) : 0.0f;
    float kc2 = has_cache ? bf16_to_f32(kc_raw2) : 0.0f;
    float vc0 = has_cache ? bf16_to_f32(vc_raw0) : 0.0f;
    float vc1 = has_cache ? bf16_to_f32(vc_raw1) : 0.0f;
    float vc2 = has_cache ? bf16_to_f32(vc_raw2) : 0.0f;

    // Resolve every scatter address while the projection is running. Keep all
    // eight loads independent; neither the tap recurrence nor stores need to
    // serialize global reads. Never touch a padded row when V < 8.
    int64_t loc[kVerifyMaxV];
    #pragma unroll
    for (int t = 0; t < kVerifyMaxV; ++t) {
      loc[t] = -1;
      if (t < V) loc[t] = a.write_locs_is_i32
          ? int64_t(static_cast<const int32_t *>(a.write_locs)[t])
          : static_cast<const int64_t *>(a.write_locs)[t];
    }
    // WO can prefetch its weights now; it still waits for our entire grid
    // before using out_bf16. History CTAs signal at the equivalent point.
    pdl_wait();
    pdl_launch_dependents();
    uint16_t kin[kVerifyMaxV], vin[kVerifyMaxV];
    #pragma unroll
    for (int t = 0; t < kVerifyMaxV; ++t) {
      if (t < V) {
        const uint16_t *proj_t = a.projected + size_t(t) * a.proj_stride;
        kin[t] = __ldg(proj_t + kOffK + ch);
        vin[t] = __ldg(proj_t + kOffV + ch);
      }
    }
    #pragma unroll
    for (int t = 0; t < kVerifyMaxV; ++t) {
      if (t >= V) break;
      const uint16_t k_in_u16 = kin[t], v_in_u16 = vin[t];
      const float k_in = bf16_to_f32(k_in_u16);
      const float v_in = bf16_to_f32(v_in_u16);

      if (in_pool) {
        if (a.k_window != nullptr) {
          uint16_t *kw_dst = a.k_window + win_row * a.k_swb + int64_t(t) * a.k_swt + ch;
          kw_dst[0 * a.k_sww] = kc_raw1;
          kw_dst[1 * a.k_sww] = kc_raw2;
          kw_dst[2 * a.k_sww] = k_in_u16;
        }
        if (a.v_window != nullptr) {
          uint16_t *vw_dst = a.v_window + win_row * a.v_swb + int64_t(t) * a.v_swt + ch;
          vw_dst[0 * a.v_sww] = vc_raw1;
          vw_dst[1 * a.v_sww] = vc_raw2;
          vw_dst[2 * a.v_sww] = v_in_u16;
        }
      }

      float k_acc = __fmaf_rn(kc0, kw[0], 0.0f);
      k_acc = __fmaf_rn(kc1, kw[1], k_acc);
      k_acc = __fmaf_rn(kc2, kw[2], k_acc);
      k_acc = __fmaf_rn(k_in, kw[3], k_acc);
      float v_acc = __fmaf_rn(vc0, vw[0], 0.0f);
      v_acc = __fmaf_rn(vc1, vw[1], v_acc);
      v_acc = __fmaf_rn(vc2, vw[2], v_acc);
      v_acc = __fmaf_rn(v_in, vw[3], v_acc);
      const float k_conv = swa_bf_round(__fmul_rn(__fadd_rn(k_acc, k_in), kSwaConvScale));
      const float v_conv = swa_bf_round(__fmul_rn(__fadd_rn(v_acc, v_in), kSwaConvScale));

      kc_raw1 = kc_raw2; kc_raw2 = k_in_u16;
      vc_raw1 = vc_raw2; vc_raw2 = v_in_u16;
      kc0 = kc1; kc1 = kc2; kc2 = k_in;
      vc0 = vc1; vc1 = vc2; vc2 = v_in;

      sm.s_knew[t][tid] = f32_to_bf16(k_conv);
      sm.s_vnew[t][tid] = f32_to_bf16(v_conv);
    }
    // Normalize all V rows together, preserving the prologue's exact 8/16-lane
    // accumulation trees. No warp exits early in the shuffle reductions.
    __syncthreads();
    if (warp < 2) {
      const int t = tid / 8;
      const float sq = verify_kv_sq<8>(sm.s_knew[min(t, V - 1)], lane);
      if (!(lane & 7) && t < V) sm.u.s1.k_coeff[t] = swa_clip_coeff(sq, a.qk_threshold, a.clip_eps);
    }
    const int vt = tid / 16;
    const float vsq = verify_kv_sq<16>(sm.s_vnew[min(vt, V - 1)], lane);
    if (!(lane & 15) && vt < V)
      sm.u.s1.v_inv[vt] = swa_rsqrt_approx(__fmaf_rn(vsq, 1.0f / kSwaD, a.norm_eps));
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < kVerifyMaxV; ++t) {
      if (t >= V) break;
      const uint16_t k_fin = f32_to_bf16(__fmul_rn(bf16_to_f32(sm.s_knew[t][tid]), sm.u.s1.k_coeff[t]));
      const uint16_t v_fin = f32_to_bf16(__fmul_rn(bf16_to_f32(sm.s_vnew[t][tid]), sm.u.s1.v_inv[t]));
      sm.s_knew[t][tid] = k_fin;
      sm.s_vnew[t][tid] = v_fin;

      const int64_t wloc = loc[t];
      if (wloc >= 0) {
        const size_t kv_off = (size_t(wloc) * kSwaHkv + kvh) * kSwaD + tid;
        a.k_cache[kv_off] = k_fin;
        a.v_cache[kv_off] = v_fin;
      }
    }
    __syncthreads(); // done with u.s1 before writing u.attn
    verify_stage_tile(a, sm, 0, tok_lo, min(kVerifyKvTile, tok_hi - tok_lo),
                      tok_lo < tok_hi ? prefix_len - tok_lo : 0, kvh);
  } else {
    // History ends at prefix_len, exclusive. No read touches this visit's KV writes.
    verify_stage_tile(a, sm, 0, tok_lo, min(kVerifyKvTile, tok_hi - tok_lo), prefix_len - tok_lo, kvh);
    pdl_wait();
    pdl_launch_dependents();
  }
  if (tid == 0) *reinterpret_cast<uint4 *>(sm.u.attn.zero) = make_uint4(0, 0, 0, 0);

  {
    // -----------------------------------------------------------------------
    // Stage 2: Cooperative Q & R L2-clip -> `sm.u.attn.s_q[g][t][0..127]`, `s_r[g][t][0..15]`.
    // -----------------------------------------------------------------------
    const int n_pairs = V * kSwaGroup;
    for (int first = warp * 4; first < n_pairs; first += kSwaThreads / 8) {
      const int p = first + (lane >> 3);
      const int pair = min(p, n_pairs - 1);
      const int t = pair / kSwaGroup;
      const int g = pair - t * kSwaGroup;
      const int qh = kvh * kSwaGroup + g;
      const uint16_t *proj_t = a.projected + size_t(t) * a.proj_stride;
      verify_clip<kSwaD>(proj_t + kOffQ, a.q_scale, a.scale_is_f32, qh * kSwaD,
                         a.qk_threshold, a.clip_eps, p < n_pairs ? sm.u.attn.s_q[g][t] : nullptr);
      verify_clip<kSwaDRel>(proj_t + kOffR, a.r_scale, a.scale_is_f32, qh * kSwaDRel,
                            a.rel_threshold, a.clip_eps, p < n_pairs ? sm.u.attn.s_r[g][t] : nullptr);
    }

    // -----------------------------------------------------------------------
    // Stage 3: BF16 Tensor-Core (`m16n8k16`) Attention across ALL V <= 8 tokens!
    // Warps 0, 1, 2 each own Q-head `g = warp` across ALL `V <= 8` tokens in one pass!
    // Lane `(row = lane >> 2, tg = lane & 3)` holds token `row` (`0..7`) & output cols
    // `n_blk * 8 + 2*tg, n_blk * 8 + 2*tg + 1` for `n_blk = 0..15` (32 FP32 regs!).
    // -----------------------------------------------------------------------
    const int row = lane >> 2; // 0..7 (query token index)
    const int tg = lane & 3;   // 0..3 (pair of columns inside each 8-col MMA block)
    const bool row_ok = (row < V);

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float o0[16], o1[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { o0[i] = 0.0f; o1[i] = 0.0f; }

    int buf = 0;
    #pragma unroll 1
    for (int base = tok_lo; ; base += kVerifyKvTile) {
      const bool tail = (base >= tok_hi);
      const int tile_n = tail ? V : min(kVerifyKvTile, tok_hi - base);
      const bool final_tile = tail || (!owns_tail && (base + tile_n == tok_hi));
      const int dist_base = tail ? 0 : (prefix_len - base);

      cp_async_wait_portable<0>();
      // This also protects the preceding tile's readers before we reuse its buffer.
      __syncthreads();
      if (!final_tile) {
        const int next = base + kVerifyKvTile;
        verify_stage_tile(a, sm, buf ^ 1, next, max(0, min(kVerifyKvTile, tok_hi - next)),
                          next < tok_hi ? prefix_len - next : 0, kvh);
      }

      if (warp < kSwaGroup) {
        const uint16_t (*k_src)[kVerifyDPad] = tail ? sm.s_knew : sm.u.attn.s_ktile[buf];
        const uint16_t (*v_src)[kVerifyDPad] = tail ? sm.s_vnew : sm.u.attn.s_vtile[buf];

        // 1. Q[8,128] @ K_lo[0..7, 128]^T via 8 x m16n8k16 (zero shuffles!).
        float s0_lo = 0.0f, s1_lo = 0.0f;
        float s0_hi = 0.0f, s1_hi = 0.0f;
        // ldmatrix receives row addresses, not the destination MMA lane's
        // indices. On SM75 duplicate the Q addresses in the upper half warp.
        const int qr = lane & 7;
        const int kr = qr + ((lane >> 4) * 8);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int col = ks * 16 + (lane & 8);
          const uint2 q = verify_load_q(qr < V ? sm.u.attn.s_q[warp][qr] + col : sm.u.attn.zero);
          const uint4 k = verify_load_k(kr < tile_n ? k_src[kr] + col : sm.u.attn.zero);
          swa_mma_m8n8k16(s0_lo, s1_lo, q.x, q.y, k.x, k.y);
          if (tile_n > 8) swa_mma_m8n8k16(s0_hi, s1_hi, q.x, q.y, k.z, k.w);
        }

        // Three R[8,16] @ rel[8,16]^T MMAs cover the 23 distances for all
        // queries. Round once, like the BF16 bias stored by the prologue.
        const uint32_t *r = reinterpret_cast<const uint32_t *>(sm.u.attn.s_r[warp][row]);
        uint16_t *bias = sm.u.attn.bias[warp][row];
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
          const uint32_t *rel = reinterpret_cast<const uint32_t *>(sm.u.attn.s_rel[buf][8 * b + row]);
          float x = 0.0f, y = 0.0f;
          swa_mma_m8n8k16(x, y, row_ok ? r[tg] : 0u, row_ok ? r[tg + 4] : 0u, rel[tg], rel[tg + 4]);
          reinterpret_cast<uint32_t *>(bias)[4 * b + tg] = pack_bf16x2_f32(x, y);
        }
        __syncwarp();
        auto finalize_score = [&](float dot, int ki) -> float {
          if (!row_ok || ki >= tile_n) return -INFINITY;
          const int dist = dist_base + row - ki;
          if (dist < 0 || dist > a.window_size) return -INFINITY;
          return __fmaf_rn(dot, a.softmax_scale, bf16_to_f32(bias[kVerifyKvTile - 1 + row - ki]));
        };

        const float sc0_l = finalize_score(s0_lo, 2 * tg);
        const float sc1_l = finalize_score(s1_lo, 2 * tg + 1);
        const float sc0_h = (tile_n > 8) ? finalize_score(s0_hi, 8 + 2 * tg) : -INFINITY;
        const float sc1_h = (tile_n > 8) ? finalize_score(s1_hi, 8 + 2 * tg + 1) : -INFINITY;

        // 3. Online softmax across all 16 keys of token `row` (only 2-step 4-lane shuffle!).
        const float m_tile = swa_grp4_max(fmaxf(fmaxf(sc0_l, sc1_l), fmaxf(sc0_h, sc1_h)));
        const float m_new = fmaxf(m_cur, m_tile);
        const float alpha = (m_cur > -INFINITY && m_new > -INFINITY)
            ? swa_exp2_ftz((m_cur - m_new) * kSwaLog2E) : 0.0f;
        const float p0_l = (sc0_l > -INFINITY) ? swa_exp2_ftz((sc0_l - m_new) * kSwaLog2E) : 0.0f;
        const float p1_l = (sc1_l > -INFINITY) ? swa_exp2_ftz((sc1_l - m_new) * kSwaLog2E) : 0.0f;
        const float p0_h = (sc0_h > -INFINITY) ? swa_exp2_ftz((sc0_h - m_new) * kSwaLog2E) : 0.0f;
        const float p1_h = (sc1_h > -INFINITY) ? swa_exp2_ftz((sc1_h - m_new) * kSwaLog2E) : 0.0f;
        const float l_tile = swa_grp4_sum(__fadd_rn(__fadd_rn(p0_l, p1_l), __fadd_rn(p0_h, p1_h)));
        l_cur = __fmaf_rn(l_cur, alpha, l_tile);
        m_cur = m_new;

        // 4. Rescale O + accumulate P[8,16] @ V[16,128] via 16 x m16n8k16 (100% K=16 full!).
        const uint32_t pa0 = pack_bf16x2_f32(p0_l, p1_l);
        const uint32_t pa2 = pack_bf16x2_f32(p0_h, p1_h);
        const int key = lane & 15;
        #pragma unroll
        for (int nb = 0; nb < 16; nb += 2) {
          const int col = nb * 8 + (lane >> 4) * 8;
          const uint4 v = verify_load_v(key < tile_n ? v_src[key] + col : sm.u.attn.zero);
          o0[nb] *= alpha; o1[nb] *= alpha;
          o0[nb + 1] *= alpha; o1[nb + 1] *= alpha;
          swa_mma_m8n8k16(o0[nb], o1[nb], pa0, pa2, v.x, v.y);
          swa_mma_m8n8k16(o0[nb + 1], o1[nb + 1], pa0, pa2, v.z, v.w);
        }
      }

      if (final_tile) break;
      buf ^= 1;
    }

    // Publish results: direct output if `num_splits == 1`, else coherent `part_o/part_m/part_l`.
    if (warp < kSwaGroup && row_ok) {
      const int qh = kvh * kSwaGroup + warp;
      if (num_splits == 1) {
        const uint16_t *proj_t = a.projected + size_t(row) * a.proj_stride;
        const float inv_l = (m_cur > -INFINITY && l_cur > 0.0f) ? __fdividef(1.0f, l_cur) : 0.0f;
        const float lse = (m_cur > -INFINITY) ? (m_cur + logf(l_cur)) : -INFINITY;
        const float sink_v = bf16_to_f32(__ldg(proj_t + kOffSinks + qh));
        const float s_scale = inv_l * swa_sigmoid_approx(lse - sink_v);
        const uint16_t *gate_row = proj_t + kOffGate + qh * kSwaD;
        uint16_t *dst_row = a.out_bf16 + (size_t(row) * kSwaHq + qh) * kSwaD;
        #pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int d = nb * 8 + 2 * tg;
          const float2 gv = bf16x2_to_f32x2(__ldg(reinterpret_cast<const uint32_t *>(gate_row + d)));
          const uint32_t out2 = pack_bf16x2_f32(
              o0[nb] * s_scale * swa_sigmoid_approx(gv.x),
              o1[nb] * s_scale * swa_sigmoid_approx(gv.y));
          *reinterpret_cast<uint32_t *>(dst_row + d) = out2;
        }
      } else {
        // Stats are contiguous across splits for the reducer; O keeps the
        // split-major layout so all lanes publish adjacent channel pairs.
        const int stat = (row * kSwaHq + qh) * num_splits + sp;
        float *po = a.part_o + ((sp * V + row) * kSwaHq + qh) * kSwaD;
        #pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int d = nb * 8 + 2 * tg;
          asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};"
                       :: "l"(po + d), "f"(o0[nb]), "f"(o1[nb]) : "memory");
        }
        if (tg == 0) {
          st_global_cg_f32(a.part_m + stat, m_cur);
          st_global_cg_f32(a.part_l + stat, l_cur);
        }
      }
    }
  }

  if (num_splits == 1) return;

  // -------------------------------------------------------------------------
  // Stage 4: Last-CTA coherent split combine (`num_splits >= 2`).
  // -------------------------------------------------------------------------
  __syncthreads();
  if (tid == 0) {
    // The CTA barriers carry the leader's GPU-scope release/acquire to its peers.
    const uint32_t prev = atom_acq_rel_add_u32(a.split_cnt + kvh, 1u);
    if (prev == uint32_t(num_splits - 1)) {
      st_global_rel_u32(a.split_cnt + kvh, 0u);
      sm.s_is_last = 1u;
    } else {
      sm.s_is_last = 0u;
    }
  }
  __syncthreads();
  if (!sm.s_is_last) return;

  for (int p = warp; p < V * kSwaGroup; p += kSwaWarps) {
    const int t = p / kSwaGroup;
    const int qh = kvh * kSwaGroup + p % kSwaGroup;
    const uint16_t *proj = a.projected + size_t(t) * a.proj_stride;
    const uint2 gate = __ldg(reinterpret_cast<const uint2 *>(proj + kOffGate + qh * kSwaD + lane * 4));
    const uint16_t sink = __ldg(proj + kOffSinks + qh);
    const int stat = (t * kSwaHq + qh) * num_splits;
    float m_lo = -INFINITY, m_hi = -INFINITY;
    float l_lo = 0.0f, l_hi = 0.0f;
    if (lane < num_splits) {
      const int st0 = stat + lane;
      m_lo = ld_global_cg_f32(a.part_m + st0);
      l_lo = ld_global_cg_f32(a.part_l + st0);
    }
    if (lane + 32 < num_splits) {
      const int st1 = stat + lane + 32;
      m_hi = ld_global_cg_f32(a.part_m + st1);
      l_hi = ld_global_cg_f32(a.part_l + st1);
    }
    // One burst covers the default ceil(188/8) splits. Let loads overlap
    // the reductions, then consume in the exact original split order.
    constexpr int kBurst = 24;
    const int stride = V * kSwaHq * kSwaD;
    const float *base = a.part_o + (t * kSwaHq + qh) * kSwaD + lane * 4;
    float4 ov[kBurst];
    #pragma unroll
    for (int j = 0; j < kBurst; ++j)
      if (j < num_splits) ov[j] = ld_global_cg_f32x4(base + j * stride);
    float m_max = fmaxf(m_lo, m_hi);
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, 16));
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, 8));
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, 4));
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, 2));
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, 1));

    const float c_lo = (m_lo > -INFINITY && m_max > -INFINITY) ? swa_exp2_ftz((m_lo - m_max) * kSwaLog2E) : 0.0f;
    const float c_hi = (m_hi > -INFINITY && m_max > -INFINITY) ? swa_exp2_ftz((m_hi - m_max) * kSwaLog2E) : 0.0f;
    const float l_tot = swa_warp_sum(__fmaf_rn(c_lo, l_lo, __fmul_rn(c_hi, l_hi)));
    float4 o_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto accumulate = [&](float corr, float4 o) {
      o_tot.x = __fmaf_rn(corr, o.x, o_tot.x);
      o_tot.y = __fmaf_rn(corr, o.y, o_tot.y);
      o_tot.z = __fmaf_rn(corr, o.z, o_tot.z);
      o_tot.w = __fmaf_rn(corr, o.w, o_tot.w);
    };
    #pragma unroll
    for (int j = 0; j < kBurst; ++j) {
      if (j < num_splits) accumulate(__shfl_sync(0xffffffffu, c_lo, j), ov[j]);
    }
    #pragma unroll 1
    for (int j = kBurst; j < num_splits; ++j) {
      const float corr = __shfl_sync(0xffffffffu, j < 32 ? c_lo : c_hi, j & 31);
      accumulate(corr, ld_global_cg_f32x4(base + j * stride));
    }
    verify_output_x4(a, t, qh, lane, o_tot, m_max, l_tot, gate, sink);
  }
#endif
}

} // namespace swa
} // namespace sglang_trellis
