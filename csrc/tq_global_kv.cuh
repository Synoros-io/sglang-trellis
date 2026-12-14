// SPDX-License-Identifier: FSL-1.1-ALv2
// Standalone Blackwell/Hopper/Ampere CUDA kernels for QAH-validated `glob8_k4_v3_pk8`
// TurboQuant Global KV (132 B/head/tok: 4-bit K + 3-bit V + exact BF16 rotated prefix pos < 8).
// Indexed directly by physical token slot IDs (`out_cache_loc` / `req_to_token[req, pos]`) so
// SGLang RadixAttention prefix sharing, chunked prefill, decode, and DSpark verify work natively.
#pragma once

#include "trellis_common.cuh"

namespace sglang_trellis {
namespace tq {

// Canonical odd-symmetric Lloyd-Max constants matching QAH training bit-for-bit.
__device__ __constant__ float kK4Centers[16] = {
    -2.732589654f, -2.069017320f, -1.618046481f, -1.256231287f,
    -0.942340534f, -0.656759179f, -0.388048337f, -0.128395043f,
     0.128395043f,  0.388048337f,  0.656759179f,  0.942340534f,
     1.256231287f,  1.618046481f,  2.069017320f,  2.732589654f
};
__device__ __constant__ float kK4Bounds[15] = {
    -2.400803487f, -1.843531901f, -1.437138884f, -1.099285911f,
    -0.799549856f, -0.522403758f, -0.258221690f,  0.000000000f,
     0.258221690f,  0.522403758f,  0.799549856f,  1.099285911f,
     1.437138884f,  1.843531901f,  2.400803487f
};
__device__ __constant__ float kV3Centers[8] = {
    -2.151945705f, -1.343909279f, -0.756005281f, -0.245094179f,
     0.245094179f,  0.756005281f,  1.343909279f,  2.151945705f
};
__device__ __constant__ float kV3Bounds[7] = {
    -1.747927492f, -1.049957280f, -0.500549730f,  0.000000000f,
     0.500549730f,  1.049957280f,  1.747927492f
};

constexpr int kNumQHeads = 24;
constexpr int kNumKVHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kRelExtent = 1024;
constexpr int kPrefixKeep = 8;
constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

__device__ __forceinline__ float fast_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Register-resident 128-point orthonormal FWHT across 1 warp (lane owns dims lane + {0,32,64,96}).
__device__ __forceinline__ void fwht128_warp(float &x0, float &x1, float &x2, float &x3, int lane) {
  #pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, x0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, x1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, x2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, x3, mask);
    const bool hi = (lane & mask) != 0;
    x0 = hi ? (p0 - x0) : (x0 + p0);
    x1 = hi ? (p1 - x1) : (x1 + p1);
    x2 = hi ? (p2 - x2) : (x2 + p2);
    x3 = hi ? (p3 - x3) : (x3 + p3);
  }
  {
    const float a0 = x0 + x1, b0 = x0 - x1;
    const float a1 = x2 + x3, b1 = x2 - x3;
    x0 = a0; x1 = b0; x2 = a1; x3 = b1;
  }
  {
    const float a0 = x0 + x2, b0 = x0 - x2;
    const float a1 = x1 + x3, b1 = x1 - x3;
    x0 = a0; x2 = b0; x1 = a1; x3 = b1;
  }
  x0 *= kInvSqrt128; x1 *= kInvSqrt128; x2 *= kInvSqrt128; x3 *= kInvSqrt128;
}

template <int BITS>
__device__ __forceinline__ uint32_t quantize_lloyd_max(float u) {
  uint32_t c = 0;
  if constexpr (BITS == 4) {
    #pragma unroll
    for (int i = 0; i < 15; ++i) c += (u >= kK4Bounds[i]) ? 1u : 0u;
  } else {
    #pragma unroll
    for (int i = 0; i < 7; ++i) c += (u >= kV3Bounds[i]) ? 1u : 0u;
  }
  return c;
}

// ---------------------------------------------------------------------------
// 1. Slot-indexed `glob8_k4_v3_pk8` KV Store (decode, extend, and verify)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void tq_store_slots_kernel(
    const uint16_t *__restrict__ k_bf16,      // [T, 8, 128]
    const uint16_t *__restrict__ v_bf16,      // [T, 8, 128]
    const int64_t *__restrict__ out_cache_loc,// [T] physical slot IDs
    const int64_t *__restrict__ positions,    // [T] logical token positions
    const float *__restrict__ signs,          // [128] RHT signs (+1/-1)
    uint32_t *__restrict__ tq_words,          // [pool_size, 8, 32]
    uint32_t *__restrict__ tq_scales,         // [pool_size, 8]
    int32_t *__restrict__ loc_to_pk,          // [pool_size] pk slot id or -1 (optional)
    uint32_t *__restrict__ pk_bitmap,         // [pk_cap / 32] lock-free alloc bitmap (optional)
    uint32_t *__restrict__ pk_hint,           // [1] rolling search start word (optional)
    uint16_t *__restrict__ pk_k_rot,          // [pk_cap, 8, 128] bf16 (optional)
    uint16_t *__restrict__ pk_v_rot,          // [pk_cap, 8, 128] bf16 (optional)
    int pk_cap,
    int manage_pk)
{
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int h = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();

  const int64_t loc = out_cache_loc[t];
  if (loc <= 0) {
    pdl_launch_dependents();
    return;
  }
  const int64_t pos = positions ? positions[t] : kPrefixKeep;

  __shared__ int32_t s_pk_id;
  if (tid == 0) {
    int32_t pk_id = -1;
    if (loc_to_pk != nullptr && pk_k_rot != nullptr && pk_v_rot != nullptr && pk_cap > 0) {
      if (pos < kPrefixKeep) {
        pk_id = loc_to_pk[loc];
        if (pk_id < 0 && manage_pk != 0 && pk_bitmap != nullptr && pk_hint != nullptr) {
          const int nwords = pk_cap >> 5;
          const int start = int(atomicAdd(pk_hint, 1u) % uint32_t(nwords));
          for (int step = 0; step < nwords; ++step) {
            int wi = start + step;
            if (wi >= nwords) wi -= nwords;
            uint32_t w = pk_bitmap[wi];
            while (w != 0xFFFFFFFFu) {
              const int bit = __ffs(~w) - 1;
              const uint32_t mask = 1u << bit;
              const uint32_t prev = atomicOr(&pk_bitmap[wi], mask);
              if ((prev & mask) == 0u) {
                pk_id = (wi << 5) | bit;
                break;
              }
              w = prev | mask;
            }
            if (pk_id >= 0) break;
          }
          if (pk_id >= 0) loc_to_pk[loc] = pk_id;
        }
      } else if (manage_pk != 0 && pk_bitmap != nullptr) {
        const int32_t old = loc_to_pk[loc];
        if (old >= 0) {
          loc_to_pk[loc] = -1;
          if (old < pk_cap) {
            atomicAnd(&pk_bitmap[old >> 5], ~(1u << (old & 31)));
          }
        }
      }
    }
    s_pk_id = pk_id;
  }
  __syncthreads();
  const int32_t pk_id = s_pk_id;

  const float s0 = signs[lane + 0];
  const float s1 = signs[lane + 32];
  const float s2 = signs[lane + 64];
  const float s3 = signs[lane + 96];

  const size_t in_off = (size_t(t) * kNumKVHeads + h) * kHeadDim;
  uint32_t codes = 0, scales = 0;

  #pragma unroll
  for (int kv = 0; kv < 2; ++kv) {
    const uint16_t *x = (kv ? v_bf16 : k_bf16) + in_off + lane;
    float x0 = bf16_to_f32(x[0]),  x1 = bf16_to_f32(x[32]);
    float x2 = bf16_to_f32(x[64]), x3 = bf16_to_f32(x[96]);
    const float sq = warp_sum32(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
    const __half rms_h = __float2half(sqrtf(sq * (1.0f / 128.0f)));
    const float rms = __half2float(rms_h);
    const float inv_rms = (rms > 0.0f) ? (1.0f / rms) : 0.0f;
    scales |= uint32_t(__half_as_ushort(rms_h)) << (16 * kv);

    x0 *= s0; x1 *= s1; x2 *= s2; x3 *= s3;
    fwht128_warp(x0, x1, x2, x3, lane);
    const float rot[4] = {x0, x1, x2, x3};
    uint16_t *pk_dst = kv ? pk_v_rot : pk_k_rot;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (pk_id >= 0) {
        pk_dst[(size_t(pk_id) * kNumKVHeads + h) * kHeadDim + lane + 32 * i] = f32_to_bf16(rot[i]);
      }
      const float u = rot[i] * inv_rms;
      const uint32_t c = kv ? quantize_lloyd_max<3>(u) : quantize_lloyd_max<4>(u);
      codes |= c << (8 * i + 4 * kv);
    }
  }

  uint32_t word = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t pair = __shfl_sync(0xFFFFFFFFu, codes, (lane & 7) * 4 + i) >> (8 * (lane >> 3));
    word |= ((pair & 15u) << (4 * i)) | (((pair >> 4) & 7u) << (16 + 3 * i));
  }

  const size_t tok_h = size_t(loc) * kNumKVHeads + h;
  tq_words[tok_h * 32 + lane] = word;
  if (lane == 0) tq_scales[tok_h] = scales;

  pdl_launch_dependents();
}

// Shared warp-only last-CTA split-K combine + sink + inverse RHT + gate helper.
__device__ __forceinline__ void tq_maybe_last_cta_combine(
    const float *__restrict__ part_m,
    const float *__restrict__ part_l,
    const float *__restrict__ part_o,
    uint32_t *__restrict__ split_cnt,
    const uint16_t *__restrict__ sinks,
    const uint16_t *__restrict__ gate,
    const float *__restrict__ signs,
    uint16_t *__restrict__ out_bf16,
    int b, int hq, int num_splits, int lane)
{
  fence_acq_rel_gpu();
  __syncwarp();
  uint32_t is_last = 0u;
  const size_t cnt_idx = size_t(b) * kNumQHeads + hq;
  if (lane == 0) {
    uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(split_cnt + cnt_idx) : "memory");
#else
    __threadfence();
    prev = atomicAdd(split_cnt + cnt_idx, 1u);
#endif
    if (prev == uint32_t(num_splits - 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
      asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(split_cnt + cnt_idx) : "memory");
#else
      split_cnt[cnt_idx] = 0u;
#endif
      is_last = 1u;
    }
  }
  is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
  if (!is_last) return;
  fence_acq_rel_gpu();

  const size_t ml_base = cnt_idx * num_splits;
  // Lane-parallel split max/denom scan (eliminates serial 0..num_splits loop on verify/decode!).
  float sl_lo = 0.0f, sm_lo = -1e38f;
  float sl_hi = 0.0f, sm_hi = -1e38f;
  if (lane < num_splits) {
    sl_lo = ld_global_cg_f32(part_l + ml_base + lane);
    sm_lo = (sl_lo > 0.0f) ? ld_global_cg_f32(part_m + ml_base + lane) : -1e38f;
  }
  if (lane + 32 < num_splits) {
    sl_hi = ld_global_cg_f32(part_l + ml_base + lane + 32);
    sm_hi = (sl_hi > 0.0f) ? ld_global_cg_f32(part_m + ml_base + lane + 32) : -1e38f;
  }
  float cm = fmaxf(sm_lo, sm_hi);
  cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, 16));
  cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, 8));
  cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, 4));
  cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, 2));
  cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, 1));

  const float sc_lo = (sl_lo > 0.0f && cm > -1e30f) ? fast_exp2f((sm_lo - cm) * kLog2e) : 0.0f;
  const float sc_hi = (sl_hi > 0.0f && cm > -1e30f) ? fast_exp2f((sm_hi - cm) * kLog2e) : 0.0f;
  float cl = fmaf(sl_lo, sc_lo, sl_hi * sc_hi);
  cl += __shfl_xor_sync(0xFFFFFFFFu, cl, 16);
  cl += __shfl_xor_sync(0xFFFFFFFFu, cl, 8);
  cl += __shfl_xor_sync(0xFFFFFFFFu, cl, 4);
  cl += __shfl_xor_sync(0xFFFFFFFFu, cl, 2);
  cl += __shfl_xor_sync(0xFFFFFFFFu, cl, 1);

  float co0 = 0.0f, co1 = 0.0f, co2 = 0.0f, co3 = 0.0f;
  if (cm > -1e30f) {
    const uint32_t act_lo = __ballot_sync(0xFFFFFFFFu, sc_lo > 0.0f);
    uint32_t m_lo = act_lo;
    while (m_lo) {
      const int s = __ffs(m_lo) - 1;
      m_lo &= (m_lo - 1u);
      const float sc = __shfl_sync(0xFFFFFFFFu, sc_lo, s);
      const float *po = part_o + (ml_base + s) * kHeadDim;
      co0 = fmaf(ld_global_cg_f32(po + lane + 0),  sc, co0);
      co1 = fmaf(ld_global_cg_f32(po + lane + 32), sc, co1);
      co2 = fmaf(ld_global_cg_f32(po + lane + 64), sc, co2);
      co3 = fmaf(ld_global_cg_f32(po + lane + 96), sc, co3);
    }
    if (num_splits > 32) {
      uint32_t m_hi = __ballot_sync(0xFFFFFFFFu, sc_hi > 0.0f);
      while (m_hi) {
        const int s = __ffs(m_hi) - 1;
        m_hi &= (m_hi - 1u);
        const float sc = __shfl_sync(0xFFFFFFFFu, sc_hi, s);
        const float *po = part_o + (ml_base + s + 32) * kHeadDim;
        co0 = fmaf(ld_global_cg_f32(po + lane + 0),  sc, co0);
        co1 = fmaf(ld_global_cg_f32(po + lane + 32), sc, co1);
        co2 = fmaf(ld_global_cg_f32(po + lane + 64), sc, co2);
        co3 = fmaf(ld_global_cg_f32(po + lane + 96), sc, co3);
      }
    }
  }
  const float sink_v = bf16_to_f32(sinks[cnt_idx]);
  const float m_all = (sink_v > cm) ? sink_v : cm;
  const float exp_scale = (cm > -1e30f) ? expf(cm - m_all) : 0.0f;
  const float denom = (cm > -1e30f ? cl * exp_scale : 0.0f) + expf(sink_v - m_all);
  const float norm = (cm > -1e30f) ? (exp_scale / denom) : 0.0f;
  co0 *= norm; co1 *= norm; co2 *= norm; co3 *= norm;
  fwht128_warp(co0, co1, co2, co3, lane);
  co0 *= __ldg(signs + lane + 0);  co1 *= __ldg(signs + lane + 32);
  co2 *= __ldg(signs + lane + 64); co3 *= __ldg(signs + lane + 96);
  const size_t out_off = cnt_idx * kHeadDim;
  out_bf16[out_off + lane + 0]  = f32_to_bf16(co0 / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 0]))));
  out_bf16[out_off + lane + 32] = f32_to_bf16(co1 / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 32]))));
  out_bf16[out_off + lane + 64] = f32_to_bf16(co2 / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 64]))));
  out_bf16[out_off + lane + 96] = f32_to_bf16(co3 / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 96]))));
}

// ---------------------------------------------------------------------------
// 2. Unified Slot-Indexed Split-K `glob8_k4_v3_pk8` GQA-3 Attention
// ---------------------------------------------------------------------------
template <int GROUP, bool FUSED_SINGLE_SPLIT = false>
__global__ __launch_bounds__(128, 5) void tq_attn_split_gqa3_kernel(
    const uint16_t *__restrict__ q_bf16,
    const uint32_t *__restrict__ tq_words,
    const uint32_t *__restrict__ tq_scales,
    const int32_t *__restrict__ req_to_token,
    const int32_t *__restrict__ query_req_idx,
    const int64_t *__restrict__ query_pos,
    const int32_t *__restrict__ query_seq_len,
    const float *__restrict__ signs,
    const int32_t *__restrict__ loc_to_pk,
    const uint16_t *__restrict__ pk_k_rot,
    const uint16_t *__restrict__ pk_v_rot,
    const uint16_t *__restrict__ rel_bias,
    const uint16_t *__restrict__ sinks,
    const uint16_t *__restrict__ gate,
    float *__restrict__ part_m,
    float *__restrict__ part_l,
    float *__restrict__ part_o,
    uint32_t *__restrict__ split_cnt,
    uint16_t *__restrict__ out_bf16,
    int req_stride, int num_splits)
{
  const int b = blockIdx.x;
  const int first_head = blockIdx.y * GROUP;
  const int hkv = first_head / 3;
  const int sp = FUSED_SINGLE_SPLIT ? 0 : blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  alignas(16) __shared__ float s_q[GROUP][kHeadDim];
  alignas(16) __shared__ float2 s_k4_pair[256]; // 2,048 B
  alignas(16) __shared__ float2 s_v3_pair[64];  //   512 B
  alignas(16) __shared__ int32_t s_locs[32];    //   128 B

  #pragma unroll
  for (int i = tid; i < 256; i += 128)
    s_k4_pair[i] = make_float2(kK4Centers[i & 15], kK4Centers[i >> 4]);
  if (tid < 64)
    s_v3_pair[tid] = make_float2(kV3Centers[tid & 7], kV3Centers[tid >> 3]);

  pdl_wait();
  pdl_launch_dependents();

  const int qp = static_cast<int>(query_pos[b]);
  const int sl = query_seq_len[b];
  const int vis_len = (qp + 1 < sl) ? (qp + 1) : sl;

  int t_start, t_end;
  if constexpr (FUSED_SINGLE_SPLIT) {
    t_start = 0;
    t_end = vis_len;
  } else {
    // Proportional tile split boundaries (zero empty CTAs when tiles_total >= num_splits).
    const int tiles_total = (vis_len + 31) >> 5;
    const int tile_start = (tiles_total * sp) / num_splits;
    const int tile_end = (tiles_total * (sp + 1)) / num_splits;
    t_start = tile_start << 5;
    const int raw_end = tile_end << 5;
    t_end = (raw_end < vis_len) ? raw_end : vis_len;
    if (t_start >= t_end) {
      if (warp < GROUP) {
        const int hq = first_head + warp;
        const size_t ml_off = (size_t(b) * kNumQHeads + hq) * num_splits + sp;
        if (lane == 0) {
          st_global_cg_f32(part_m + ml_off, -INFINITY);
          st_global_cg_f32(part_l + ml_off, 0.0f);
        }
        if (split_cnt != nullptr) {
          tq_maybe_last_cta_combine(
              part_m, part_l, part_o, split_cnt, sinks, gate, signs, out_bf16,
              b, hq, num_splits, lane);
        }
      }
      return;
    }
  }

  constexpr float kSmScaleLog2 = kInvSqrt128 * kLog2e;

  if (warp == 0) {
    const float sg0 = signs[lane + 0];
    const float sg1 = signs[lane + 32];
    const float sg2 = signs[lane + 64];
    const float sg3 = signs[lane + 96];
    #pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      const uint16_t *qp_ptr = q_bf16 + (size_t(b) * kNumQHeads + (first_head + g)) * kHeadDim;
      float q0 = bf16_to_f32(qp_ptr[lane + 0])  * sg0;
      float q1 = bf16_to_f32(qp_ptr[lane + 32]) * sg1;
      float q2 = bf16_to_f32(qp_ptr[lane + 64]) * sg2;
      float q3 = bf16_to_f32(qp_ptr[lane + 96]) * sg3;
      fwht128_warp(q0, q1, q2, q3, lane);
      s_q[g][lane + 0]  = q0 * kSmScaleLog2;
      s_q[g][lane + 32] = q1 * kSmScaleLog2;
      s_q[g][lane + 64] = q2 * kSmScaleLog2;
      s_q[g][lane + 96] = q3 * kSmScaleLog2;
    }
  }
  __syncthreads();

  float qv[GROUP][4];
  #pragma unroll
  for (int g = 0; g < GROUP; ++g) {
    const float4 q4 = reinterpret_cast<const float4 *>(s_q[g])[lane];
    qv[g][0] = q4.x; qv[g][1] = q4.y; qv[g][2] = q4.z; qv[g][3] = q4.w;
  }

  float m[GROUP], l[GROUP] = {}, acc[GROUP][4] = {};
  #pragma unroll
  for (int g = 0; g < GROUP; ++g) m[g] = -1e38f;

  const uint16_t *rb = rel_bias + (size_t(b) * kNumQHeads + first_head) * kRelExtent;
  const int32_t *req_locs = req_to_token + size_t(query_req_idx[b]) * req_stride;

  for (int t_base = t_start; t_base < t_end; t_base += 32) {
    const int stop = (t_end - t_base < 32) ? (t_end - t_base) : 32;
    if (tid < stop) s_locs[tid] = req_locs[t_base + tid];
    __syncthreads();

    const int min_dist = qp - (t_base + stop - 1);
    const bool tile_has_bias = (min_dist < kRelExtent) && (qp >= t_base);
    const bool all_quant = (t_base >= kPrefixKeep) || (pk_k_rot == nullptr) || (loc_to_pk == nullptr);

    if (all_quant) {
      if constexpr (GROUP == 3) {
        constexpr int PREFETCH = 4;
        for (int start = warp; start < stop; start += 4 * PREFETCH) {
          uint32_t words[PREFETCH];
          uint32_t sc_p[PREFETCH];
          #pragma unroll
          for (int u = 0; u < PREFETCH; ++u) {
            const int j = start + u * 4;
            if (j < stop) {
              const size_t tok_h = size_t(s_locs[j]) * kNumKVHeads + hkv;
              words[u] = ld_w_u32(&tq_words[tok_h * 32 + lane]);
              sc_p[u]  = ld_w_u32_noprefetch(&tq_scales[tok_h]);
            } else {
              words[u] = 0u;
              sc_p[u]  = 0u;
            }
          }
          #pragma unroll
          for (int u = 0; u < PREFETCH; u += 2) {
            const int j0 = start + u * 4;
            if (j0 >= stop) break;
            const int j1 = j0 + 4;
            const bool has1 = (j1 < stop);
            const uint32_t w0 = words[u];
            const uint32_t w1 = has1 ? words[u + 1] : 0u;

            float s0[3];
            {
              const float kr0 = __half2float(__ushort_as_half(uint16_t(sc_p[u])));
              const float2 k01 = s_k4_pair[w0 & 255u];
              const float2 k23 = s_k4_pair[(w0 >> 8) & 255u];
              const int d0 = qp - (t_base + j0);
              const bool in_b0 = tile_has_bias && (unsigned(d0) < unsigned(kRelExtent));
              #pragma unroll
              for (int g = 0; g < 3; ++g) {
                const float dot0 = fmaf(qv[g][0], k01.x, fmaf(qv[g][1], k01.y, fmaf(qv[g][2], k23.x, qv[g][3] * k23.y)));
                const float b0 = in_b0 ? (bf16_to_f32(rb[g * kRelExtent + d0]) * kLog2e) : 0.f;
                s0[g] = fmaf(warp_sum32(dot0), kr0, b0);
              }
            }

            if (has1) {
              float s1[3];
              {
                const float kr1 = __half2float(__ushort_as_half(uint16_t(sc_p[u + 1])));
                const float2 k01 = s_k4_pair[w1 & 255u];
                const float2 k23 = s_k4_pair[(w1 >> 8) & 255u];
                const int d1 = qp - (t_base + j1);
                const bool in_b1 = tile_has_bias && (unsigned(d1) < unsigned(kRelExtent));
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                  const float dot1 = fmaf(qv[g][0], k01.x, fmaf(qv[g][1], k01.y, fmaf(qv[g][2], k23.x, qv[g][3] * k23.y)));
                  const float b1 = in_b1 ? (bf16_to_f32(rb[g * kRelExtent + d1]) * kLog2e) : 0.f;
                  s1[g] = fmaf(warp_sum32(dot1), kr1, b1);
                }
              }
              const float vr0 = __half2float(__ushort_as_half(uint16_t(sc_p[u] >> 16)));
              const float vr1 = __half2float(__ushort_as_half(uint16_t(sc_p[u + 1] >> 16)));
              float alpha[3], pv0[3], pv1[3];
              #pragma unroll
              for (int g = 0; g < 3; ++g) {
                const float smax = (s0[g] > s1[g]) ? s0[g] : s1[g];
                const float mn = (smax > m[g]) ? smax : m[g];
                alpha[g] = fast_exp2f(m[g] - mn);
                const float p0 = fast_exp2f(s0[g] - mn);
                const float p1 = fast_exp2f(s1[g] - mn);
                pv0[g] = p0 * vr0;
                pv1[g] = p1 * vr1;
                l[g] = fmaf(l[g], alpha[g], p0 + p1);
                m[g] = mn;
              }
              {
                const float2 v01 = s_v3_pair[(w0 >> 16) & 63u];
                const float2 v23 = s_v3_pair[(w0 >> 22) & 63u];
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                  acc[g][0] = fmaf(acc[g][0], alpha[g], pv0[g] * v01.x);
                  acc[g][1] = fmaf(acc[g][1], alpha[g], pv0[g] * v01.y);
                  acc[g][2] = fmaf(acc[g][2], alpha[g], pv0[g] * v23.x);
                  acc[g][3] = fmaf(acc[g][3], alpha[g], pv0[g] * v23.y);
                }
              }
              {
                const float2 v01 = s_v3_pair[(w1 >> 16) & 63u];
                const float2 v23 = s_v3_pair[(w1 >> 22) & 63u];
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                  acc[g][0] = fmaf(pv1[g], v01.x, acc[g][0]);
                  acc[g][1] = fmaf(pv1[g], v01.y, acc[g][1]);
                  acc[g][2] = fmaf(pv1[g], v23.x, acc[g][2]);
                  acc[g][3] = fmaf(pv1[g], v23.y, acc[g][3]);
                }
              }
            } else {
              const float vr0 = __half2float(__ushort_as_half(uint16_t(sc_p[u] >> 16)));
              const float2 v01 = s_v3_pair[(w0 >> 16) & 63u];
              const float2 v23 = s_v3_pair[(w0 >> 22) & 63u];
              #pragma unroll
              for (int g = 0; g < 3; ++g) {
                const float mn = (s0[g] > m[g]) ? s0[g] : m[g];
                const float alpha = fast_exp2f(m[g] - mn);
                const float p0 = fast_exp2f(s0[g] - mn);
                const float pv0 = p0 * vr0;
                l[g] = fmaf(l[g], alpha, p0);
                acc[g][0] = fmaf(acc[g][0], alpha, pv0 * v01.x);
                acc[g][1] = fmaf(acc[g][1], alpha, pv0 * v01.y);
                acc[g][2] = fmaf(acc[g][2], alpha, pv0 * v23.x);
                acc[g][3] = fmaf(acc[g][3], alpha, pv0 * v23.y);
                m[g] = mn;
              }
            }
          }
        }
      } else {
        constexpr int PREFETCH = 8;
        for (int start = warp; start < stop; start += 4 * PREFETCH) {
          uint32_t words[PREFETCH];
          uint32_t sc_p[PREFETCH];
          #pragma unroll
          for (int u = 0; u < PREFETCH; ++u) {
            const int j = start + u * 4;
            if (j < stop) {
              const size_t tok_h = size_t(s_locs[j]) * kNumKVHeads + hkv;
              words[u] = ld_w_u32(&tq_words[tok_h * 32 + lane]);
              sc_p[u]  = ld_w_u32_noprefetch(&tq_scales[tok_h]);
            } else {
              words[u] = 0u;
              sc_p[u]  = 0u;
            }
          }
          #pragma unroll
          for (int u = 0; u < PREFETCH; u += 2) {
            const int j0 = start + u * 4;
            if (j0 >= stop) break;
            const int j1 = j0 + 4;
            const bool has1 = (j1 < stop);
            const uint32_t w0 = words[u];
            const uint32_t w1 = has1 ? words[u + 1] : 0u;

            const float kr0 = __half2float(__ushort_as_half(uint16_t(sc_p[u])));
            const float vr0 = __half2float(__ushort_as_half(uint16_t(sc_p[u] >> 16)));
            float s0;
            {
              const float2 k01 = s_k4_pair[w0 & 255u];
              const float2 k23 = s_k4_pair[(w0 >> 8) & 255u];
              const float dot0 = fmaf(qv[0][0], k01.x, fmaf(qv[0][1], k01.y, fmaf(qv[0][2], k23.x, qv[0][3] * k23.y)));
              const int d0 = qp - (t_base + j0);
              const float b0 = (tile_has_bias && unsigned(d0) < unsigned(kRelExtent))
                             ? (bf16_to_f32(rb[d0]) * kLog2e) : 0.f;
              s0 = fmaf(warp_sum32(dot0), kr0, b0);
            }
            if (has1) {
              const float kr1 = __half2float(__ushort_as_half(uint16_t(sc_p[u + 1])));
              const float vr1 = __half2float(__ushort_as_half(uint16_t(sc_p[u + 1] >> 16)));
              float s1;
              {
                const float2 k01 = s_k4_pair[w1 & 255u];
                const float2 k23 = s_k4_pair[(w1 >> 8) & 255u];
                const float dot1 = fmaf(qv[0][0], k01.x, fmaf(qv[0][1], k01.y, fmaf(qv[0][2], k23.x, qv[0][3] * k23.y)));
                const int d1 = qp - (t_base + j1);
                const float b1 = (tile_has_bias && unsigned(d1) < unsigned(kRelExtent))
                               ? (bf16_to_f32(rb[d1]) * kLog2e) : 0.f;
                s1 = fmaf(warp_sum32(dot1), kr1, b1);
              }
              const float smax = (s0 > s1) ? s0 : s1;
              const float mn = (smax > m[0]) ? smax : m[0];
              const float alpha = fast_exp2f(m[0] - mn);
              const float p0 = fast_exp2f(s0 - mn);
              const float p1 = fast_exp2f(s1 - mn);
              const float pv0 = p0 * vr0;
              const float pv1 = p1 * vr1;
              l[0] = fmaf(l[0], alpha, p0 + p1);
              m[0] = mn;
              {
                const float2 v01 = s_v3_pair[(w0 >> 16) & 63u];
                const float2 v23 = s_v3_pair[(w0 >> 22) & 63u];
                acc[0][0] = fmaf(acc[0][0], alpha, pv0 * v01.x);
                acc[0][1] = fmaf(acc[0][1], alpha, pv0 * v01.y);
                acc[0][2] = fmaf(acc[0][2], alpha, pv0 * v23.x);
                acc[0][3] = fmaf(acc[0][3], alpha, pv0 * v23.y);
              }
              {
                const float2 v01 = s_v3_pair[(w1 >> 16) & 63u];
                const float2 v23 = s_v3_pair[(w1 >> 22) & 63u];
                acc[0][0] = fmaf(pv1, v01.x, acc[0][0]);
                acc[0][1] = fmaf(pv1, v01.y, acc[0][1]);
                acc[0][2] = fmaf(pv1, v23.x, acc[0][2]);
                acc[0][3] = fmaf(pv1, v23.y, acc[0][3]);
              }
            } else {
              const float2 v01 = s_v3_pair[(w0 >> 16) & 63u];
              const float2 v23 = s_v3_pair[(w0 >> 22) & 63u];
              const float mn = (s0 > m[0]) ? s0 : m[0];
              const float alpha = fast_exp2f(m[0] - mn);
              const float p0 = fast_exp2f(s0 - mn);
              const float pv0 = p0 * vr0;
              l[0] = fmaf(l[0], alpha, p0);
              acc[0][0] = fmaf(acc[0][0], alpha, pv0 * v01.x);
              acc[0][1] = fmaf(acc[0][1], alpha, pv0 * v01.y);
              acc[0][2] = fmaf(acc[0][2], alpha, pv0 * v23.x);
              acc[0][3] = fmaf(acc[0][3], alpha, pv0 * v23.y);
              m[0] = mn;
            }
          }
        }
      }
    } else {
      for (int j = warp; j < stop; j += 4) {
        const int t = t_base + j;
        const int32_t loc = s_locs[j];
        const int32_t pk_id = (t < kPrefixKeep) ? loc_to_pk[loc] : -1;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        float kr = 1.0f, vr = 1.0f;
        if (pk_id >= 0) {
          const size_t pk_off = (size_t(pk_id) * kNumKVHeads + hkv) * kHeadDim;
          const uint2 ku = reinterpret_cast<const uint2 *>(pk_k_rot + pk_off)[lane];
          const uint2 vu = reinterpret_cast<const uint2 *>(pk_v_rot + pk_off)[lane];
          k0 = bf16_to_f32(uint16_t(ku.x));       k1 = bf16_to_f32(uint16_t(ku.x >> 16));
          k2 = bf16_to_f32(uint16_t(ku.y));       k3 = bf16_to_f32(uint16_t(ku.y >> 16));
          v0 = bf16_to_f32(uint16_t(vu.x));       v1 = bf16_to_f32(uint16_t(vu.x >> 16));
          v2 = bf16_to_f32(uint16_t(vu.y));       v3 = bf16_to_f32(uint16_t(vu.y >> 16));
        } else {
          const size_t tok_h = size_t(loc) * kNumKVHeads + hkv;
          const uint32_t word = ld_w_u32(&tq_words[tok_h * 32 + lane]);
          const uint32_t sc_p = ld_w_u32_noprefetch(&tq_scales[tok_h]);
          kr = __half2float(__ushort_as_half(uint16_t(sc_p)));
          vr = __half2float(__ushort_as_half(uint16_t(sc_p >> 16)));
          const float2 k01 = s_k4_pair[word & 255u];
          const float2 k23 = s_k4_pair[(word >> 8) & 255u];
          const float2 v01 = s_v3_pair[(word >> 16) & 63u];
          const float2 v23 = s_v3_pair[(word >> 22) & 63u];
          k0 = k01.x; k1 = k01.y; k2 = k23.x; k3 = k23.y;
          v0 = v01.x; v1 = v01.y; v2 = v23.x; v3 = v23.y;
        }
        const int dj = qp - t;
        const bool in_bj = tile_has_bias && (unsigned(dj) < unsigned(kRelExtent));
        #pragma unroll
        for (int g = 0; g < GROUP; ++g) {
          const float dot = fmaf(qv[g][0], k0, fmaf(qv[g][1], k1, fmaf(qv[g][2], k2, qv[g][3] * k3)));
          const float bj = in_bj ? (bf16_to_f32(rb[g * kRelExtent + dj]) * kLog2e) : 0.f;
          const float sc = fmaf(warp_sum32(dot), kr, bj);
          const float mn = (sc > m[g]) ? sc : m[g];
          const float alpha = fast_exp2f(m[g] - mn);
          const float p = fast_exp2f(sc - mn);
          const float p_v = p * vr;
          l[g] = fmaf(l[g], alpha, p);
          acc[g][0] = fmaf(acc[g][0], alpha, p_v * v0);
          acc[g][1] = fmaf(acc[g][1], alpha, p_v * v1);
          acc[g][2] = fmaf(acc[g][2], alpha, p_v * v2);
          acc[g][3] = fmaf(acc[g][3], alpha, p_v * v3);
          m[g] = mn;
        }
      }
    }
    __syncthreads();
  }

  __shared__ float s_m[GROUP][4];
  __shared__ float s_l[GROUP][4];
  alignas(16) __shared__ float s_o[GROUP][4][kHeadDim];

  #pragma unroll
  for (int g = 0; g < GROUP; ++g) {
    if (lane == 0) {
      s_m[g][warp] = (l[g] > 0.0f) ? (m[g] * kLn2) : -1e38f;
      s_l[g][warp] = l[g];
    }
    reinterpret_cast<float4 *>(s_o[g][warp])[lane] =
        make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
  }
  __syncthreads();

  if (warp < GROUP) {
    const int g = warp;
    const int hq = first_head + g;
    float gm = -1e38f;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      if (s_l[g][w] > 0.0f && s_m[g][w] > gm) gm = s_m[g][w];

    float gl = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (gm > -1e30f) {
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (s_l[g][w] > 0.0f) {
          const float sc = expf(s_m[g][w] - gm);
          gl += s_l[g][w] * sc;
          const float4 ov = reinterpret_cast<const float4 *>(s_o[g][w])[lane];
          o0 = fmaf(ov.x, sc, o0);
          o1 = fmaf(ov.y, sc, o1);
          o2 = fmaf(ov.z, sc, o2);
          o3 = fmaf(ov.w, sc, o3);
        }
      }
    }
    if constexpr (FUSED_SINGLE_SPLIT) {
      const float sink_v = bf16_to_f32(sinks[b * kNumQHeads + hq]);
      const float m_all = (sink_v > gm) ? sink_v : gm;
      const float exp_scale = (gm > -1e30f) ? expf(gm - m_all) : 0.0f;
      const float denom = (gm > -1e30f ? gl * exp_scale : 0.0f) + expf(sink_v - m_all);
      reinterpret_cast<float4 *>(s_o[g][0])[lane] = make_float4(
          (gm > -1e30f) ? ((o0 * exp_scale) / denom) : 0.0f,
          (gm > -1e30f) ? ((o1 * exp_scale) / denom) : 0.0f,
          (gm > -1e30f) ? ((o2 * exp_scale) / denom) : 0.0f,
          (gm > -1e30f) ? ((o3 * exp_scale) / denom) : 0.0f);
      __syncwarp();
      float x0 = s_o[g][0][lane + 0];
      float x1 = s_o[g][0][lane + 32];
      float x2 = s_o[g][0][lane + 64];
      float x3 = s_o[g][0][lane + 96];
      fwht128_warp(x0, x1, x2, x3, lane);
      x0 *= signs[lane + 0];
      x1 *= signs[lane + 32];
      x2 *= signs[lane + 64];
      x3 *= signs[lane + 96];
      const size_t out_off = (size_t(b) * kNumQHeads + hq) * kHeadDim;
      const float g0 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 0])));
      const float g1 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 32])));
      const float g2 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 64])));
      const float g3 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 96])));
      out_bf16[out_off + lane + 0]  = f32_to_bf16(x0 * g0);
      out_bf16[out_off + lane + 32] = f32_to_bf16(x1 * g1);
      out_bf16[out_off + lane + 64] = f32_to_bf16(x2 * g2);
      out_bf16[out_off + lane + 96] = f32_to_bf16(x3 * g3);
    } else {
      const size_t ml_off = (size_t(b) * kNumQHeads + hq) * num_splits + sp;
      if (lane == 0) {
        st_global_cg_f32(part_m + ml_off, gm);
        st_global_cg_f32(part_l + ml_off, gl);
      }
      float *po = part_o + ml_off * kHeadDim;
      st_global_cg_f32x4(po + lane * 4, make_float4(o0, o1, o2, o3));
      if (split_cnt != nullptr) {
        tq_maybe_last_cta_combine(
            part_m, part_l, part_o, split_cnt, sinks, gate, signs, out_bf16,
            b, hq, num_splits, lane);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Fallback Split-K Combine + Attention Sink + Inverse RHT + Sigmoid Gate
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(32) void tq_combine_inv_rht_gate_sink_kernel(
    const float *__restrict__ part_m,
    const float *__restrict__ part_l,
    const float *__restrict__ part_o,
    const uint16_t *__restrict__ sinks,
    const uint16_t *__restrict__ gate,
    const float *__restrict__ inv_signs,
    uint16_t *__restrict__ out_bf16,
    int num_splits)
{
  const int b = blockIdx.x;
  const int hq = blockIdx.y;
  const int lane = threadIdx.x;

  const float s0 = __ldg(inv_signs + lane + 0);
  const float s1 = __ldg(inv_signs + lane + 32);
  const float s2 = __ldg(inv_signs + lane + 64);
  const float s3 = __ldg(inv_signs + lane + 96);

  pdl_wait();
  pdl_launch_dependents();

  const size_t ml_base = (size_t(b) * kNumQHeads + hq) * num_splits;
  float gm = -1e38f;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float l = ld_global_cg_f32(part_l + ml_base + sp);
    const float m = ld_global_cg_f32(part_m + ml_base + sp);
    if (l > 0.0f && m > gm) gm = m;
  }

  float gl = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  if (gm > -1e30f) {
    for (int sp = 0; sp < num_splits; ++sp) {
      const float l = ld_global_cg_f32(part_l + ml_base + sp);
      if (l > 0.0f) {
        const float sc = fast_exp2f((ld_global_cg_f32(part_m + ml_base + sp) - gm) * kLog2e);
        gl += l * sc;
        const float *po = part_o + (ml_base + sp) * kHeadDim;
        o0 = fmaf(ld_global_cg_f32(po + lane + 0),  sc, o0);
        o1 = fmaf(ld_global_cg_f32(po + lane + 32), sc, o1);
        o2 = fmaf(ld_global_cg_f32(po + lane + 64), sc, o2);
        o3 = fmaf(ld_global_cg_f32(po + lane + 96), sc, o3);
      }
    }
  }

  const float sink_v = bf16_to_f32(sinks[b * kNumQHeads + hq]);
  const float m_all = (sink_v > gm) ? sink_v : gm;
  const float exp_scale = (gm > -1e30f) ? expf(gm - m_all) : 0.0f;
  const float denom = (gm > -1e30f ? gl * exp_scale : 0.0f) + expf(sink_v - m_all);
  const float norm = (gm > -1e30f) ? (exp_scale / denom) : 0.0f;
  o0 *= norm; o1 *= norm; o2 *= norm; o3 *= norm;

  fwht128_warp(o0, o1, o2, o3, lane);
  o0 *= s0; o1 *= s1; o2 *= s2; o3 *= s3;

  const size_t out_off = (size_t(b) * kNumQHeads + hq) * kHeadDim;
  const float g0 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 0])));
  const float g1 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 32])));
  const float g2 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 64])));
  const float g3 = 1.0f / (1.0f + expf(-bf16_to_f32(gate[out_off + lane + 96])));
  out_bf16[out_off + lane + 0]  = f32_to_bf16(o0 * g0);
  out_bf16[out_off + lane + 32] = f32_to_bf16(o1 * g1);
  out_bf16[out_off + lane + 64] = f32_to_bf16(o2 * g2);
  out_bf16[out_off + lane + 96] = f32_to_bf16(o3 * g3);
}

} // namespace tq
} // namespace sglang_trellis
