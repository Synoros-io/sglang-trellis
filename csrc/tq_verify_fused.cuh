// SPDX-License-Identifier: FSL-1.1-ALv2
// Copyright 2026 Synoros
//
// 1-Launch BF16 Tensor-Core (`mma.m16n8k16`) GROUP=3 TurboQuant Global TARGET_VERIFY
// Attention (`bs=1, V <= 8`) on SM80+/SM120.
//
// Collapses all global-visit verify attention ops per layer into a single launch:
//   (1) dynamic W=4 k/v_sconv (`weight_proj` MMA + `static_w` + verify window save, read-only cache)
//   (2) K L2-clip, V RMSNorm, Q/R L2-clip + per-token `tau` log-scaling
//   (3) RHT + `glob8_k4_v3_pk8` KV store (lock-free `prefix_id` alloc/free for `positions[t] < 8`)
//   (4) 1x TQ KV-read (`tile_n = 16`) -> cooperative dequant into padded BF16 SMEM
//   (5) BF16 Tensor-Core `m16n8k16` attention (`Q[8,128] @ K^T[128,16]` + `R @ rel` + `P @ V`)
//   (6) dynamic on-device `eff_splits` (skips combine for short ctx) + inverse RHT + sink + gate
//
// Total SMEM <= 24 KiB -> 4 CTAs/SM on SM120, STACK:0, LOCAL:0.

#pragma once

#include "trellis_common.cuh"
#include "tq_global_kv.cuh"

namespace sglang_trellis {
namespace tq_verify {

constexpr int kTqVerifyHq = 24;
constexpr int kTqVerifyHkv = 8;
constexpr int kTqVerifyGroup = 3;
constexpr int kTqVerifyD = 128;
constexpr int kTqVerifyDPad = 136; // 128 + 8 BF16 padding -> zero SMEM bank conflicts
constexpr int kTqVerifyDRel = 16;
constexpr int kTqVerifyRelExtent = 1024;
constexpr int kTqVerifyHidden = 2304;
constexpr int kTqVerifyMaxV = 8;
constexpr int kTqVerifyKvTile = 16;
constexpr int kTqVerifyRelWin = kTqVerifyMaxV + kTqVerifyKvTile - 1; // 23
constexpr int kTqVerifyThreads = 128;
constexpr int kTqVerifyWarps = 4;
constexpr float kTqDynSconvScale = 0.3333333432674408f; // 1/3

constexpr int kOffK = 0;
constexpr int kOffV = kTqVerifyHkv * kTqVerifyD;              // 1024
constexpr int kOffQ = 2 * kOffV;                              // 2048
constexpr int kOffR = kOffQ + kTqVerifyHq * kTqVerifyD;       // 5120
constexpr int kOffGate = kOffR + kTqVerifyHq * kTqVerifyDRel; // 5504
constexpr int kOffSinks = kOffGate + kTqVerifyHq * kTqVerifyD;// 8576

struct TqVerifyArgs {
  const uint16_t *projected;      // [V, proj_stride] BF16
  int proj_stride;
  const uint16_t *src_k;          // [V, 2304] BF16
  const uint16_t *src_v;          // [V, 2304] BF16
  const uint16_t *k_wproj;        // [32, 2304] BF16
  const uint16_t *v_wproj;        // [32, 2304] BF16
  const void *k_static_w;         // [4, 1024] BF16 or FP32
  const void *v_static_w;         // [4, 1024] BF16 or FP32
  int64_t sw0, sw1;
  int w_is_f32;
  const uint16_t *k_sconv_cache;  // [pool, 3, 1024] BF16 (read-only during verify!)
  const uint16_t *v_sconv_cache;  // [pool, 3, 1024] BF16
  int64_t sc0, sc1;
  const int64_t *sconv_indices;   // [1]
  const uint8_t *sconv_mask;      // [1]
  uint16_t *k_window;             // [num_win_rows, max_V, 3, 1024] BF16 (nullable)
  uint16_t *v_window;             // [num_win_rows, max_V, 3, 1024] BF16 (nullable)
  int64_t k_swb, k_swt, k_sww;
  int64_t v_swb, v_swt, v_sww;
  const int32_t *window_rows;     // [1] (nullable -> row 0)
  const void *q_scale;            // [24, 128] BF16 or FP32
  const void *r_scale;            // [24, 16] BF16 or FP32
  int scale_is_f32;
  const uint16_t *rel_proj_T;     // [1024, 16] BF16
  const float *signs;             // [128] FP32 RHT signs (+1/-1)
  uint32_t *tq_words;             // [pool_size, 8, 32]
  uint32_t *tq_scales;            // [pool_size, 8]
  int32_t *loc_to_pk;             // [pool_size] (nullable disables pk)
  uint32_t *pk_bitmap;            // [pk_cap / 32]
  uint32_t *pk_hint;              // [1]
  uint16_t *pk_k_rot;             // [pk_cap, 8, 128] BF16
  uint16_t *pk_v_rot;             // [pk_cap, 8, 128] BF16
  int pk_cap;
  int manage_pk;                  // 1 on global visit 0, else 0
  const int32_t *req_to_token;    // [max_reqs, req_stride]
  int req_stride;
  const int32_t *req_idx;         // [1]
  const int64_t *positions;       // [V]
  const int32_t *seq_lens;        // [1] total seq_len INCLUDING the V verify tokens
  const int64_t *out_cache_loc;   // [V]
  float softmax_scale;
  float qk_threshold;
  float rel_threshold;
  float clip_eps;
  float norm_eps;
  float tau_floor_rcp;            // 1.0f / 8192.0f (<= 0 disables log scaling)
  float tau_alpha;                // 0.1f
  float *part_o;                  // [num_splits * V * 24 * 128] FP32 (rotated space!)
  float *part_m;                  // [num_splits * V * 24] FP32 (natural-log space!)
  float *part_l;                  // [num_splits * V * 24] FP32
  uint32_t *split_cnt;            // [8] uint32 (zeroed, self-resetting)
  uint16_t *out_bf16;             // [V, 3072] BF16
  int V;                          // 1..8 verify tokens for bs=1
  int num_splits;                 // 1..64
};

struct alignas(16) TqVerifySmem {
  // Always-live new verify rotated+quantized KV (Stage 1 -> Stage 3 tail): 4,352 B.
  uint16_t s_knew[kTqVerifyMaxV][kTqVerifyDPad]; // 2,176 B
  uint16_t s_vnew[kTqVerifyMaxV][kTqVerifyDPad]; // 2,176 B
  uint32_t s_is_last;
  int32_t s_pk_tmp;
  uint32_t _pad[2];

  union {
    // Stage 1 only (12,008 B):
    struct {
      uint32_t tile[4][5][128 + 8]; // 10,880 B
      float kv[2][kTqVerifyD];      //  1,024 B
      float dyn[2][3][4];           //     96 B
      float coeff[2];               //      8 B
    } s1;

    // Stage 2 + Stage 3 (19,296 B):
    struct {
      uint16_t s_q[kTqVerifyGroup][kTqVerifyMaxV][kTqVerifyDPad]; // 6,528 B
      uint16_t s_r[kTqVerifyGroup][kTqVerifyMaxV][kTqVerifyDRel]; //   768 B
      uint16_t s_ktile[kTqVerifyKvTile][kTqVerifyDPad];           // 4,352 B
      uint16_t s_vtile[kTqVerifyKvTile][kTqVerifyDPad];           // 4,352 B
      uint16_t s_rel[kTqVerifyRelWin][kTqVerifyDRel];             //   736 B
      float2 s_k4[256];                                           // 2,048 B
      float2 s_v3[64];                                            //   512 B
    } attn;

    // Direct 1-split FWHT transpose scratch (12,288 B):
    float s_o_rot[kTqVerifyGroup][kTqVerifyMaxV][kTqVerifyD];

    // Stage 4 multi-split combine scratch (3,072 B):
    struct {
      float s_pcorr[kTqVerifyWarps][64];
      float4 s_trans[kTqVerifyWarps][32];
    } comb;
  } u;
};
static_assert(sizeof(TqVerifySmem) <= 24576, "TqVerifySmem must fit inside 24 KiB for 4 CTAs/SM");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

__device__ __forceinline__ float tqv_bf(float x) {
  return bf16_to_f32(f32_to_bf16(x));
}

__device__ __forceinline__ float tqv_weight(const void *p, int64_t i, int fp32) {
  return fp32 ? __ldg(static_cast<const float *>(p) + i)
              : bf16_to_f32(__ldg(static_cast<const uint16_t *>(p) + i));
}

__device__ __forceinline__ float tqv_rsqrt(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float tqv_clip(float sum, float threshold, float eps) {
  const float norm = sum > 0.f ? __fmul_rn(sum, tqv_rsqrt(sum)) : 0.f;
  const float c = __fdiv_rn(threshold, __fadd_rn(eps, norm));
  return c >= 1.f ? 1.f : c;
}

template <int N>
__device__ __forceinline__ float tqv_lane_sum(float x) {
  #pragma unroll
  for (int i = N / 2; i; i >>= 1)
    x = __fadd_rn(x, __shfl_xor_sync(0xFFFFFFFFu, x, i));
  return x;
}

__device__ __forceinline__ float tqv_grp4_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

__device__ __forceinline__ float tqv_grp4_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

__device__ __forceinline__ void tqv_mma_dup(float &x, float &y, uint32_t a0, uint32_t a1,
                                            uint32_t b0, uint32_t b1) {
  float z = 0.f, w = 0.f;
  mma_m16n8k16_bf16_portable(x, y, z, w, a0, a0, a1, a1, b0, b1);
}

__device__ __forceinline__ void tqv_mma_m8n8k16(
    float &d0, float &d1, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  float z = 0.f, w = 0.f;
  mma_m16n8k16_bf16_portable(d0, d1, z, w, a0, 0u, a2, 0u, b0, b1);
}

__device__ __forceinline__ float tqv_dot16_u32(const uint32_t *r_u32, const uint32_t *rel_u32) {
  float acc = 0.f;
  #pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    const float2 a = bf16x2_to_f32x2(r_u32[i]);
    const float2 b = bf16x2_to_f32x2(rel_u32[i]);
    acc = __fmaf_rn(a.x, b.x, __fmaf_rn(a.y, b.y, acc));
  }
  return tqv_bf(acc);
}

__device__ __forceinline__ void tqv_dynamic_dots(
    const TqVerifyArgs &a, TqVerifySmem &sm, int t, int h, int warp, int lane) {
  const int v = warp >> 1;
  const uint16_t *src = (v ? a.src_v : a.src_k) + size_t(t) * kTqVerifyHidden;
  const uint16_t *weights = (v ? a.v_wproj : a.k_wproj) + size_t(h * 4) * kTqVerifyHidden;
  auto &tile = sm.u.s1.tile[warp];
  #pragma unroll 1
  for (int group = warp & 1; group < 3; group += 2) {
    float x = 0.f, y = 0.f;
    #pragma unroll 1
    for (int base = group * 1024; base < min(kTqVerifyHidden, (group + 1) * 1024); base += 256) {
      const int i = base + lane * 8;
      reinterpret_cast<uint4 *>(tile[0])[lane] = __ldg(reinterpret_cast<const uint4 *>(src + i));
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        reinterpret_cast<uint4 *>(tile[1 + j])[lane] = ld_w_v4(weights + size_t(j) * kTqVerifyHidden + i);
      __syncwarp();
      #pragma unroll 4
      for (int step = 0; step < 16; ++step) {
        const int k = step * 8 + (lane & 3);
        const uint32_t *wt = tile[1 + ((lane >> 2) & 3)];
        tqv_mma_dup(x, y, tile[0][k], tile[0][k + 4], wt[k], wt[k + 4]);
      }
      __syncwarp();
    }
    if (lane < 2) {
      sm.u.s1.dyn[v][group][lane * 2] = x;
      sm.u.s1.dyn[v][group][lane * 2 + 1] = y;
    }
  }
}

template <bool V>
__device__ __forceinline__ float tqv_kv_coeff(const TqVerifyArgs &a, const TqVerifySmem &sm, int lane) {
  constexpr int width = V ? 4 : 8;
  constexpr int lanes = 64 / width;
  float sum = 0.f;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    #pragma unroll
    for (int j = 0; j < width; ++j) {
      const float val = sm.u.s1.kv[V][64 * half + width * (lane % lanes) + j];
      sum = __fmaf_rn(val, val, sum);
    }
  }
  const float total = tqv_lane_sum<lanes>(sum);
  if constexpr (V) return tqv_rsqrt(__fmaf_rn(total, 1.f / 128.f, a.norm_eps));
  return tqv_clip(total, a.qk_threshold, a.clip_eps);
}

__device__ __forceinline__ int tqv_claim_bit(const TqVerifyArgs &a) {
  const int count = a.pk_cap / 32;
  if (count <= 0) return -1;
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

__device__ __forceinline__ int tqv_prefix_id(const TqVerifyArgs &a, int64_t loc, int pos, int h) {
  if (!a.loc_to_pk || loc <= 0) return -1;
  int32_t *slot = a.loc_to_pk + loc;
  if (pos >= tq::kPrefixKeep) {
    if (a.manage_pk && h == 0 && a.pk_bitmap) {
      const int old = atomicExch(slot, -1);
      if (old >= 0 && old < a.pk_cap)
        atomicAnd(a.pk_bitmap + (old >> 5), ~(1u << (old & 31)));
    }
    return -1;
  }
  if (!a.pk_k_rot || !a.pk_v_rot) return -1;
  auto *p = reinterpret_cast<uint32_t *>(slot);
  if (a.manage_pk && a.pk_bitmap && a.pk_hint && a.pk_cap > 0 && atomicCAS(slot, -1, -2) == -1) {
    const int id = tqv_claim_bit(a);
    st_global_rel_u32(p, uint32_t(id));
    return id;
  }
  int id;
  do { id = int(ld_global_acq_u32(p)); } while (id == -2);
  return id;
}

// Store token `t` into `tq_words`/`tq_scales` + `pk_*_rot`, AND keep exact quantized/prefix-kept
// rotated BF16 in `sm.s_knew[t]` / `sm.s_vnew[t]` for direct HMMA causal tail attention!
__device__ __forceinline__ void tqv_store_token(
    const TqVerifyArgs &a, TqVerifySmem &sm, int t, int64_t loc, int h, int lane) {
  const int pk = sm.s_pk_tmp;
  uint32_t codes = 0, scales = 0;
  #pragma unroll
  for (int v = 0; v < 2; ++v) {
    float x[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      x[i] = tqv_bf(__fmul_rn(sm.u.s1.kv[v][lane + i * 32], sm.u.s1.coeff[v]));
    const float sq = warp_sum32(fmaf(x[0], x[0], fmaf(x[1], x[1], fmaf(x[2], x[2], x[3] * x[3]))));
    const __half rh = __float2half(sqrtf(sq * (1.f / 128.f)));
    const float rms = __half2float(rh);
    const float inv = rms > 0.f ? 1.f / rms : 0.f;
    scales |= uint32_t(__half_as_ushort(rh)) << (v * 16);
    #pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= __ldg(a.signs + lane + i * 32);
    tq::fwht128_warp(x[0], x[1], x[2], x[3], lane);
    uint16_t *sm_dst = v ? sm.s_vnew[t] : sm.s_knew[t];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = lane + 32 * i;
      const float u = x[i] * inv;
      const uint32_t code = v ? tq::quantize_lloyd_max<3>(u) : tq::quantize_lloyd_max<4>(u);
      codes |= code << (8 * i + 4 * v);
      if (pk >= 0) {
        const uint16_t val = f32_to_bf16(x[i]);
        (v ? a.pk_v_rot : a.pk_k_rot)[(size_t(pk) * kTqVerifyHkv + h) * kTqVerifyD + d] = val;
        sm_dst[d] = val;
      } else {
        const float deq = (v ? tq::kV3Centers[code] : tq::kK4Centers[code]) * rms;
        sm_dst[d] = f32_to_bf16(deq);
      }
    }
  }
  uint32_t word = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t pair = __shfl_sync(0xFFFFFFFFu, codes, (lane & 7) * 4 + i) >> (8 * (lane >> 3));
    word |= ((pair & 15u) << (4 * i)) | (((pair >> 4) & 7u) << (16 + 3 * i));
  }
  if (loc > 0) {
    const size_t tok_h = size_t(loc) * kTqVerifyHkv + h;
    a.tq_words[tok_h * 32 + lane] = word;
    if (!lane) a.tq_scales[tok_h] = scales;
  }
}

template <bool REL>
__device__ __forceinline__ void tqv_prepare_qr_group(
    const TqVerifyArgs &a, TqVerifySmem &sm,
    int t, int g, int qh, int pos, int lane, bool write_ok) {
  constexpr int dim = REL ? kTqVerifyDRel : kTqVerifyD;
  constexpr int halves = REL ? 1 : 2;
  const int l = lane & 7;
  const bool valid = !REL || (l < 2);
  float tau = 1.f;
  if (a.tau_floor_rcp > 0.f) {
    const float ratio = fmaxf(__fmul_rn(float(pos + 1), a.tau_floor_rcp), 1.f);
    tau = __fadd_rn(1.f, __fmul_rn(a.tau_alpha, logf(ratio)));
  }
  const uint16_t *row = a.projected + size_t(t) * a.proj_stride;
  float v[halves][8];
  float sum = 0.f;
  if (valid) {
    #pragma unroll
    for (int i = 0; i < halves; ++i) {
      const int off = qh * dim + i * 64 + l * 8;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float sc = tqv_weight(REL ? a.r_scale : a.q_scale, off + j, a.scale_is_f32);
        const float x = __fmul_rn(bf16_to_f32(__ldg(row + (REL ? kOffR : kOffQ) + off + j)), sc);
        v[i][j] = x;
        sum = __fmaf_rn(x, x, sum);
      }
    }
  }
  const float c = tqv_clip(tqv_lane_sum<8>(sum), REL ? a.rel_threshold : a.qk_threshold, a.clip_eps);
  if (write_ok && valid) {
    #pragma unroll
    for (int i = 0; i < halves; ++i) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        float x = __fmul_rn(v[i][j], c);
        if (a.tau_floor_rcp > 0.f) x = __fmul_rn(tqv_bf(x), tau);
        if constexpr (REL) sm.u.attn.s_r[g][t][l * 8 + j] = f32_to_bf16(x);
        else sm.u.attn.s_q[g][t][i * 64 + l * 8 + j] = f32_to_bf16(x);
      }
    }
  }
}

__device__ __forceinline__ void tqv_finish_head_from_smem(
    const TqVerifyArgs &a, const float *o_rot_128,
    int t, int qh, int lane, float m_nat, float l_tot, bool single_split) {
  float x[4] = {o_rot_128[lane], o_rot_128[lane + 32], o_rot_128[lane + 64], o_rot_128[lane + 96]};
  const uint16_t *row = a.projected + size_t(t) * a.proj_stride;
  const float sink = bf16_to_f32(__ldg(row + kOffSinks + qh));
  const float m = sink > m_nat ? sink : m_nat;
  const float scale = (l_tot > 0.f && m_nat > -1e37f) ? expf(m_nat - m) : 0.f;
  const float den = l_tot * scale + expf(sink - m);
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    x[i] = single_split ? ((x[i] * scale) / den) : (x[i] * (scale / den));
  tq::fwht128_warp(x[0], x[1], x[2], x[3], lane);

  uint16_t *dst = a.out_bf16 + (size_t(t) * kTqVerifyHq + qh) * kTqVerifyD;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    const float val = x[i] * __ldg(a.signs + d);
    const float gate = 1.f + expf(-bf16_to_f32(__ldg(row + kOffGate + qh * kTqVerifyD + d)));
    dst[d] = f32_to_bf16(single_split ? (val * (1.f / gate)) : (val / gate));
  }
}

#endif // __CUDA_ARCH__ >= 750

__global__ __launch_bounds__(kTqVerifyThreads, 3) void tq_verify_fused_gqa3_kernel(TqVerifyArgs a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ TqVerifySmem sm;
  const int kvh = int(blockIdx.x);
  const int sp = int(blockIdx.y);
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
        for (int g = 0; g < kTqVerifyGroup; ++g)
          a.out_bf16[(size_t(t) * kTqVerifyHq + kvh * kTqVerifyGroup + g) * kTqVerifyD + tid] = 0;
    }
    pdl_launch_dependents();
    return;
  }
  const int prefix_len = max(0, seq_len - V);
  const int num_splits = max(1, min(max_splits, (prefix_len + 127) >> 7));
  if (sp >= num_splits) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const bool is_last_split = (sp == num_splits - 1);

  // -------------------------------------------------------------------------
  // Stage 1 (`is_last_split` ONLY): Dynamic W=4 k/v_sconv + verify window save
  // + K L2-clip / V RMSNorm + RHT + `glob8_k4_v3_pk8` store -> `sm.s_knew`/`s_vnew`.
  // -------------------------------------------------------------------------
  if (is_last_split) {
    const int ch = kvh * kTqVerifyD + tid;
    const int64_t sconv_slot = a.sconv_indices[0];
    const bool in_pool = (a.sconv_mask[0] != 0u);
    const bool has_cache = in_pool && (sconv_slot > 0);
    const int64_t win_row = (a.window_rows != nullptr) ? int64_t(a.window_rows[0]) : 0;

    float ks[4], vs[4];
    #pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
      const int64_t off = int64_t(lag) * a.sw0 + int64_t(ch) * a.sw1;
      ks[lag] = tqv_weight(a.k_static_w, off, a.w_is_f32);
      vs[lag] = tqv_weight(a.v_static_w, off, a.w_is_f32);
    }
    uint16_t kr_old0 = 0u, kr_old1 = 0u, kr_old2 = 0u;
    uint16_t vr_old0 = 0u, vr_old1 = 0u, vr_old2 = 0u;
    if (in_pool) {
      const uint16_t *ksc = a.k_sconv_cache + sconv_slot * a.sc0 + ch;
      const uint16_t *vsc = a.v_sconv_cache + sconv_slot * a.sc0 + ch;
      kr_old0 = ksc[0 * a.sc1];
      kr_old1 = ksc[1 * a.sc1];
      kr_old2 = ksc[2 * a.sc1];
      vr_old0 = vsc[0 * a.sc1];
      vr_old1 = vsc[1 * a.sc1];
      vr_old2 = vsc[2 * a.sc1];
    }
    float kc1 = has_cache ? bf16_to_f32(kr_old2) : 0.f;
    float kc2 = has_cache ? bf16_to_f32(kr_old1) : 0.f;
    float kc3 = has_cache ? bf16_to_f32(kr_old0) : 0.f;
    float vc1 = has_cache ? bf16_to_f32(vr_old2) : 0.f;
    float vc2 = has_cache ? bf16_to_f32(vr_old1) : 0.f;
    float vc3 = has_cache ? bf16_to_f32(vr_old0) : 0.f;

    pdl_wait();

    #pragma unroll 1
    for (int t = 0; t < V; ++t) {
      tqv_dynamic_dots(a, sm, t, kvh, warp, lane);
      __syncthreads();
      if (tid < 8) {
        auto &d = sm.u.s1.dyn[tid >> 2];
        const int j = tid & 3;
        d[0][j] = tqv_bf(__fadd_rn(__fadd_rn(d[0][j], d[1][j]), d[2][j]));
      }
      if (tid == 32) {
        sm.s_pk_tmp = tqv_prefix_id(a, a.out_cache_loc[t], int(a.positions[t]), kvh);
      }
      __syncthreads();

      const uint16_t *proj_t = a.projected + size_t(t) * a.proj_stride;
      const uint16_t k_cur_u16 = __ldg(proj_t + kOffK + ch);
      const uint16_t v_cur_u16 = __ldg(proj_t + kOffV + ch);
      const float k_cur = bf16_to_f32(k_cur_u16);
      const float v_cur = bf16_to_f32(v_cur_u16);

      if (in_pool) {
        if (a.k_window != nullptr) {
          uint16_t *kw = a.k_window + win_row * a.k_swb + int64_t(t) * a.k_swt + ch;
          kw[0 * a.k_sww] = kr_old1;
          kw[1 * a.k_sww] = kr_old2;
          kw[2 * a.k_sww] = k_cur_u16;
        }
        if (a.v_window != nullptr) {
          uint16_t *vw = a.v_window + win_row * a.v_swb + int64_t(t) * a.v_swt + ch;
          vw[0 * a.v_sww] = vr_old1;
          vw[1 * a.v_sww] = vr_old2;
          vw[2 * a.v_sww] = v_cur_u16;
        }
      }

      float k_acc = __fmul_rn(k_cur, __fadd_rn(ks[0], sm.u.s1.dyn[0][0][0]));
      k_acc = __fmaf_rn(kc1, __fadd_rn(ks[1], sm.u.s1.dyn[0][0][1]), k_acc);
      k_acc = __fmaf_rn(kc2, __fadd_rn(ks[2], sm.u.s1.dyn[0][0][2]), k_acc);
      k_acc = __fmaf_rn(kc3, __fadd_rn(ks[3], sm.u.s1.dyn[0][0][3]), k_acc);

      float v_acc = __fmul_rn(v_cur, __fadd_rn(vs[0], sm.u.s1.dyn[1][0][0]));
      v_acc = __fmaf_rn(vc1, __fadd_rn(vs[1], sm.u.s1.dyn[1][0][1]), v_acc);
      v_acc = __fmaf_rn(vc2, __fadd_rn(vs[2], sm.u.s1.dyn[1][0][2]), v_acc);
      v_acc = __fmaf_rn(vc3, __fadd_rn(vs[3], sm.u.s1.dyn[1][0][3]), v_acc);

      sm.u.s1.kv[0][tid] = tqv_bf(__fmul_rn(__fadd_rn(k_acc, k_cur), kTqDynSconvScale));
      sm.u.s1.kv[1][tid] = tqv_bf(__fmul_rn(__fadd_rn(v_acc, v_cur), kTqDynSconvScale));

      kr_old1 = kr_old2; kr_old2 = k_cur_u16;
      vr_old1 = vr_old2; vr_old2 = v_cur_u16;
      kc3 = kc2; kc2 = kc1; kc1 = k_cur;
      vc3 = vc2; vc2 = vc1; vc1 = v_cur;
      __syncthreads();

      if (warp < 2) {
        const float c = warp ? tqv_kv_coeff<true>(a, sm, lane) : tqv_kv_coeff<false>(a, sm, lane);
        if (!lane) sm.u.s1.coeff[warp] = c;
      }
      __syncthreads();

      if (warp == 3) tqv_store_token(a, sm, t, a.out_cache_loc[t], kvh, lane);
      __syncthreads();
    }
  } else {
    pdl_wait();
  }

  const int prefix_tiles = (prefix_len + kTqVerifyKvTile - 1) / kTqVerifyKvTile;
  const int tok_lo = ((prefix_tiles * sp) / num_splits) * kTqVerifyKvTile;
  const int tok_hi = min(prefix_len, ((prefix_tiles * (sp + 1)) / num_splits) * kTqVerifyKvTile);
  const bool empty_split = (tok_lo >= tok_hi) && !is_last_split;

  if (!empty_split) {
    // -----------------------------------------------------------------------
    // Stage 2: Prepare Q & R (L2-clip + tau), apply RHT to Q (unscaled BF16),
    // and load K4/V3 Lloyd-Max LUTs into SMEM.
    // -----------------------------------------------------------------------
    const int n_pairs = V * kTqVerifyGroup;
    for (int first = warp * 4; first < n_pairs; first += kTqVerifyThreads / 8) {
      const int p = first + (lane >> 3);
      const int pair = min(p, n_pairs - 1);
      const int t = pair / kTqVerifyGroup;
      const int g = pair - t * kTqVerifyGroup;
      const int qh = kvh * kTqVerifyGroup + g;
      const int pos = int(a.positions[t]);
      const bool write_ok = (p < n_pairs);
      tqv_prepare_qr_group<false>(a, sm, t, g, qh, pos, lane, write_ok);
      tqv_prepare_qr_group<true>(a, sm, t, g, qh, pos, lane, write_ok);
    }
    for (int i = tid; i < 256; i += kTqVerifyThreads)
      sm.u.attn.s_k4[i] = make_float2(tq::kK4Centers[i & 15], tq::kK4Centers[i >> 4]);
    if (tid < 64)
      sm.u.attn.s_v3[tid] = make_float2(tq::kV3Centers[tid & 7], tq::kV3Centers[tid >> 3]);
    __syncthreads();

    for (int p = warp; p < n_pairs; p += kTqVerifyWarps) {
      const int t = p / kTqVerifyGroup;
      const int g = p - t * kTqVerifyGroup;
      float x[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = lane + 32 * i;
        x[i] = bf16_to_f32(sm.u.attn.s_q[g][t][d]) * __ldg(a.signs + d);
      }
      tq::fwht128_warp(x[0], x[1], x[2], x[3], lane);
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        sm.u.attn.s_q[g][t][lane + 32 * i] = f32_to_bf16(x[i]);
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Stage 3: 1x TQ KV-read -> dequant to BF16 SMEM + BF16 Tensor-Core HMMA!
    // -----------------------------------------------------------------------
    const int32_t *req_row = a.req_to_token + size_t(a.req_idx[0]) * a.req_stride;
    const bool pk_enabled = (a.loc_to_pk != nullptr) && (a.pk_k_rot != nullptr) && (a.pk_v_rot != nullptr);

    const int row = lane >> 2; // 0..7 (query token)
    const int tg = lane & 3;   // 0..3
    const bool row_ok = (row < V);

    float m_cur = -1e38f;
    float l_cur = 0.f;
    float o0[16], o1[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { o0[i] = 0.f; o1[i] = 0.f; }

    #pragma unroll 1
    for (int base = tok_lo; ; base += kTqVerifyKvTile) {
      const bool tail = (base >= tok_hi);
      const int tile_n = tail ? V : min(kTqVerifyKvTile, tok_hi - base);
      const bool final_tile = tail || (!is_last_split && (base + tile_n == tok_hi));
      const int dist_base = tail ? 0 : (prefix_len - base);

      if (!tail) {
        for (int ki = warp; ki < tile_n; ki += kTqVerifyWarps) {
          const int p_idx = base + ki;
          const int loc = __ldg(req_row + p_idx);
          int pk = -1;
          if (pk_enabled && p_idx < tq::kPrefixKeep && loc > 0)
            pk = a.loc_to_pk[loc];
          if (pk >= 0) {
            const size_t off = (size_t(pk) * kTqVerifyHkv + kvh) * kTqVerifyD + lane * 4;
            *reinterpret_cast<uint2 *>(sm.u.attn.s_ktile[ki] + lane * 4) =
                __ldg(reinterpret_cast<const uint2 *>(a.pk_k_rot + off));
            *reinterpret_cast<uint2 *>(sm.u.attn.s_vtile[ki] + lane * 4) =
                __ldg(reinterpret_cast<const uint2 *>(a.pk_v_rot + off));
          } else {
            const size_t idx_h = size_t(loc) * kTqVerifyHkv + kvh;
            const uint32_t word = ld_w_u32(a.tq_words + idx_h * 32 + lane);
            const uint32_t sc_u = ld_w_u32_noprefetch(a.tq_scales + idx_h);
            const float kr = __half2float(__ushort_as_half(uint16_t(sc_u)));
            const float vr = __half2float(__ushort_as_half(uint16_t(sc_u >> 16)));
            const float2 k01 = sm.u.attn.s_k4[word & 255u];
            const float2 k23 = sm.u.attn.s_k4[(word >> 8) & 255u];
            const float2 v01 = sm.u.attn.s_v3[(word >> 16) & 63u];
            const float2 v23 = sm.u.attn.s_v3[(word >> 22) & 63u];
            *reinterpret_cast<uint2 *>(sm.u.attn.s_ktile[ki] + lane * 4) = make_uint2(
                pack_bf16x2_f32(k01.x * kr, k01.y * kr),
                pack_bf16x2_f32(k23.x * kr, k23.y * kr));
            *reinterpret_cast<uint2 *>(sm.u.attn.s_vtile[ki] + lane * 4) = make_uint2(
                pack_bf16x2_f32(v01.x * vr, v01.y * vr),
                pack_bf16x2_f32(v23.x * vr, v23.y * vr));
          }
        }
      }
      const int rel_lo = dist_base - (kTqVerifyKvTile - 1);
      if (tid < kTqVerifyRelWin) {
        const int dist = rel_lo + tid;
        uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
        if (unsigned(dist) < unsigned(kTqVerifyRelExtent)) {
          const uint4 *src = reinterpret_cast<const uint4 *>(a.rel_proj_T + size_t(dist) * kTqVerifyDRel);
          v0 = __ldg(src);
          v1 = __ldg(src + 1);
        }
        reinterpret_cast<uint4 *>(sm.u.attn.s_rel[tid])[0] = v0;
        reinterpret_cast<uint4 *>(sm.u.attn.s_rel[tid])[1] = v1;
      }
      __syncthreads();

      if (warp < kTqVerifyGroup) {
        const uint16_t (*k_src)[kTqVerifyDPad] = tail ? sm.s_knew : sm.u.attn.s_ktile;
        const uint16_t (*v_src)[kTqVerifyDPad] = tail ? sm.s_vnew : sm.u.attn.s_vtile;

        float s0_lo = 0.f, s1_lo = 0.f;
        float s0_hi = 0.f, s1_hi = 0.f;
        const bool k_lo_ok = (row < tile_n);
        const bool k_hi_ok = ((row + 8) < tile_n);
        const uint32_t *q_row = row_ok ? reinterpret_cast<const uint32_t *>(sm.u.attn.s_q[warp][row]) : nullptr;
        const uint32_t *k_lo_row = k_lo_ok ? reinterpret_cast<const uint32_t *>(k_src[row]) : nullptr;
        const uint32_t *k_hi_row = k_hi_ok ? reinterpret_cast<const uint32_t *>(k_src[row + 8]) : nullptr;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int off = ks * 8 + tg;
          const uint32_t a0 = row_ok ? q_row[off] : 0u;
          const uint32_t a2 = row_ok ? q_row[off + 4] : 0u;
          const uint32_t b0_l = k_lo_ok ? k_lo_row[off] : 0u;
          const uint32_t b1_l = k_lo_ok ? k_lo_row[off + 4] : 0u;
          tqv_mma_m8n8k16(s0_lo, s1_lo, a0, a2, b0_l, b1_l);
          if (tile_n > 8) {
            const uint32_t b0_h = k_hi_ok ? k_hi_row[off] : 0u;
            const uint32_t b1_h = k_hi_ok ? k_hi_row[off + 4] : 0u;
            tqv_mma_m8n8k16(s0_hi, s1_hi, a0, a2, b0_h, b1_h);
          }
        }

        auto finalize_score = [&](float dot, int ki) -> float {
          if (!row_ok || ki >= tile_n) return -1e38f;
          const int dist = dist_base + row - ki;
          if (dist < 0) return -1e38f;
          float rb = 0.f;
          if (unsigned(dist) < unsigned(kTqVerifyRelExtent)) {
            const int ridx = (kTqVerifyKvTile - 1) + row - ki;
            rb = tqv_dot16_u32(
                reinterpret_cast<const uint32_t *>(sm.u.attn.s_r[warp][row]),
                reinterpret_cast<const uint32_t *>(sm.u.attn.s_rel[ridx]));
          }
          return __fmaf_rn(dot, a.softmax_scale, rb);
        };

        const float sc0_l = finalize_score(s0_lo, 2 * tg);
        const float sc1_l = finalize_score(s1_lo, 2 * tg + 1);
        const float sc0_h = (tile_n > 8) ? finalize_score(s0_hi, 8 + 2 * tg) : -1e38f;
        const float sc1_h = (tile_n > 8) ? finalize_score(s1_hi, 8 + 2 * tg + 1) : -1e38f;

        const float m_tile = tqv_grp4_max(fmaxf(fmaxf(sc0_l, sc1_l), fmaxf(sc0_h, sc1_h)));
        const float m_new = fmaxf(m_cur, m_tile);
        const float alpha = (l_cur > 0.f && m_new > -1e37f)
            ? tq::fast_exp2f((m_cur - m_new) * tq::kLog2e) : 0.f;
        const float p0_l = (sc0_l > -1e37f) ? tq::fast_exp2f((sc0_l - m_new) * tq::kLog2e) : 0.f;
        const float p1_l = (sc1_l > -1e37f) ? tq::fast_exp2f((sc1_l - m_new) * tq::kLog2e) : 0.f;
        const float p0_h = (sc0_h > -1e37f) ? tq::fast_exp2f((sc0_h - m_new) * tq::kLog2e) : 0.f;
        const float p1_h = (sc1_h > -1e37f) ? tq::fast_exp2f((sc1_h - m_new) * tq::kLog2e) : 0.f;
        const float l_tile = tqv_grp4_sum(__fadd_rn(__fadd_rn(p0_l, p1_l), __fadd_rn(p0_h, p1_h)));
        l_cur = __fmaf_rn(l_cur, alpha, l_tile);
        m_cur = m_new;

        const uint32_t pa0 = pack_bf16x2_f32(p0_l, p1_l);
        const uint32_t pa2 = pack_bf16x2_f32(p0_h, p1_h);
        const int k0 = 2 * tg, k1 = 2 * tg + 1, k2 = 8 + 2 * tg, k3 = 8 + 2 * tg + 1;
        const bool ok0 = (k0 < tile_n), ok1 = (k1 < tile_n);
        const bool ok2 = (k2 < tile_n), ok3 = (k3 < tile_n);

        #pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          o0[nb] *= alpha;
          o1[nb] *= alpha;
          const int col = nb * 8 + row;
          const uint32_t vb0 = (ok0 ? uint32_t(v_src[k0][col]) : 0u)
                             | ((ok1 ? uint32_t(v_src[k1][col]) : 0u) << 16);
          const uint32_t vb1 = (ok2 ? uint32_t(v_src[k2][col]) : 0u)
                             | ((ok3 ? uint32_t(v_src[k3][col]) : 0u) << 16);
          tqv_mma_m8n8k16(o0[nb], o1[nb], pa0, pa2, vb0, vb1);
        }
      }

      if (final_tile) break;
      __syncthreads();
    }

    if (num_splits == 1) {
      // Scatter per-lane HMMA accumulators into contiguous `sm.u.s_o_rot[g][t][0..127]`,
      // then run warp-parallel FWHT128 + signs + gate!
      __syncthreads();
      if (warp < kTqVerifyGroup && row_ok) {
        #pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int d = nb * 8 + 2 * tg;
          sm.u.s_o_rot[warp][row][d] = o0[nb];
          sm.u.s_o_rot[warp][row][d + 1] = o1[nb];
        }
      }
      __syncwarp();
      if (warp < kTqVerifyGroup) {
        const int qh = kvh * kTqVerifyGroup + warp;
        for (int t = 0; t < V; ++t) {
          const float m_t = __shfl_sync(0xFFFFFFFFu, m_cur, t * 4);
          const float l_t = __shfl_sync(0xFFFFFFFFu, l_cur, t * 4);
          tqv_finish_head_from_smem(a, sm.u.s_o_rot[warp][t], t, qh, lane,
                                    (l_t > 0.f ? m_t : -1e38f), l_t, true);
        }
      }
    } else if (warp < kTqVerifyGroup && row_ok) {
      const int qh = kvh * kTqVerifyGroup + warp;
      const size_t stat = (size_t(sp) * V + row) * kTqVerifyHq + qh;
      float *po = a.part_o + stat * kTqVerifyD;
      #pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int d = nb * 8 + 2 * tg;
        st_global_cg_f32(po + d,     o0[nb]);
        st_global_cg_f32(po + d + 1, o1[nb]);
      }
      if (tg == 0) {
        st_global_cg_f32(a.part_m + stat, (l_cur > 0.f) ? m_cur : -1e38f);
        st_global_cg_f32(a.part_l + stat, l_cur);
      }
    }
  } else {
    const int n_pairs = V * kTqVerifyGroup;
    if (tid < n_pairs) {
      const int t = tid / kTqVerifyGroup;
      const int g = tid - t * kTqVerifyGroup;
      const int qh = kvh * kTqVerifyGroup + g;
      const size_t stat = (size_t(sp) * V + t) * kTqVerifyHq + qh;
      st_global_cg_f32(a.part_m + stat, -1e38f);
      st_global_cg_f32(a.part_l + stat, 0.f);
    }
  }

  if (num_splits == 1) {
    pdl_launch_dependents();
    return;
  }

  // -------------------------------------------------------------------------
  // Stage 4: Last-CTA coherent split combine + sink + inverse RHT + gate.
  // -------------------------------------------------------------------------
  fence_acq_rel_gpu();
  __syncthreads();
  if (!tid) {
    const uint32_t prev = atom_acq_rel_add_u32(a.split_cnt + kvh, 1u);
    if (prev == uint32_t(num_splits - 1)) {
      st_global_rel_u32(a.split_cnt + kvh, 0u);
      sm.s_is_last = 1u;
    } else {
      sm.s_is_last = 0u;
    }
  }
  __syncthreads();
  if (!sm.s_is_last) {
    pdl_launch_dependents();
    return;
  }
  fence_acq_rel_gpu();

  const int n_pairs = V * kTqVerifyGroup;
  for (int p = warp; p < n_pairs; p += kTqVerifyWarps) {
    const int t = p / kTqVerifyGroup;
    const int qh = kvh * kTqVerifyGroup + (p - t * kTqVerifyGroup);
    float m_lo = -1e38f, m_hi = -1e38f;
    float l_lo = 0.f, l_hi = 0.f;
    if (lane < num_splits) {
      const size_t st0 = (size_t(lane) * V + t) * kTqVerifyHq + qh;
      l_lo = ld_global_cg_f32(a.part_l + st0);
      m_lo = (l_lo > 0.f) ? ld_global_cg_f32(a.part_m + st0) : -1e38f;
    }
    if (lane + 32 < num_splits) {
      const size_t st1 = (size_t(lane + 32) * V + t) * kTqVerifyHq + qh;
      l_hi = ld_global_cg_f32(a.part_l + st1);
      m_hi = (l_hi > 0.f) ? ld_global_cg_f32(a.part_m + st1) : -1e38f;
    }
    float m_max = fmaxf(m_lo, m_hi);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
      m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, off));

    const float c_lo = (l_lo > 0.f && m_max > -1e37f) ? tq::fast_exp2f((m_lo - m_max) * tq::kLog2e) : 0.f;
    const float c_hi = (l_hi > 0.f && m_max > -1e37f) ? tq::fast_exp2f((m_hi - m_max) * tq::kLog2e) : 0.f;
    if (lane < num_splits) sm.u.comb.s_pcorr[warp][lane] = c_lo;
    if (lane + 32 < num_splits) sm.u.comb.s_pcorr[warp][lane + 32] = c_hi;
    const float l_tot = tqv_lane_sum<32>(fmaf(l_lo, c_lo, l_hi * c_hi));
    __syncwarp();

    float4 o_tot = make_float4(0.f, 0.f, 0.f, 0.f);
    if (l_tot > 0.f) {
      #pragma unroll 1
      for (int s = 0; s < num_splits; ++s) {
        const float sc = sm.u.comb.s_pcorr[warp][s];
        if (sc > 0.f) {
          const size_t stat = (size_t(s) * V + t) * kTqVerifyHq + qh;
          const float4 ov = ld_global_cg_f32x4(a.part_o + stat * kTqVerifyD + lane * 4);
          o_tot.x = fmaf(ov.x, sc, o_tot.x);
          o_tot.y = fmaf(ov.y, sc, o_tot.y);
          o_tot.z = fmaf(ov.z, sc, o_tot.z);
          o_tot.w = fmaf(ov.w, sc, o_tot.w);
        }
      }
    }
    sm.u.comb.s_trans[warp][lane] = o_tot;
    __syncwarp();
    tqv_finish_head_from_smem(a, reinterpret_cast<const float *>(sm.u.comb.s_trans[warp]),
                              t, qh, lane, m_max, l_tot, false);
    __syncwarp();
  }
  pdl_launch_dependents();
#endif
}

} // namespace tq_verify
} // namespace sglang_trellis
