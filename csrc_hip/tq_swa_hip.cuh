// SPDX-License-Identifier: FSL-1.1-ALv2
// gfx1200 Wave32. Include once in the HIP ops translation unit.
// Projection -> store -> attention ordering comes from the caller's HIP stream.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <type_traits>

namespace st_rdna_attention {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1200__) && !defined(__gfx1201__)
#error "TQ and SWA require gfx12 Wave32"
#endif

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __uint_as_float(uint32_t(bits) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  const uint32_t u = __float_as_uint(x);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ uint32_t pack_bf16x2_f32(float x, float y) {
  return f32_to_bf16(x) | (uint32_t(f32_to_bf16(y)) << 16);
}
__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t u) {
  return make_float2(bf16_to_f32(uint16_t(u)), bf16_to_f32(uint16_t(u >> 16)));
}
__device__ __forceinline__ float warp_sum32(float v) {
  #pragma unroll
  for (int mask = 16; mask; mask >>= 1) v += __shfl_xor(v, mask);
  return v;
}

// Scratch is reused on the stream. Publish each producer's stores before the
// leader joins the agent-scope release sequence; the winner carries acquire
// back through the barrier. Volatile payloads prevent hoisting across fences.
__device__ __forceinline__ float ld_global_cg_f32(const float *p) {
  return *static_cast<const volatile float *>(p);
}
__device__ __forceinline__ void st_global_cg_f32(float *p, float v) {
  *static_cast<volatile float *>(p) = v;
}
using Payload4 = float __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float4 ld_global_cg_f32x4(const float *p) {
  auto v = *reinterpret_cast<const volatile Payload4 *>(p);
  return make_float4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ void st_global_cg_f32x4(float *p, float4 v) {
  *reinterpret_cast<volatile Payload4 *>(p) = Payload4{v.x,v.y,v.z,v.w};
}
__device__ __forceinline__ bool arrive(uint32_t *cnt, int n) {
  uint32_t prev = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
  if (prev + 1u != unsigned(n)) return false;
  __hip_atomic_store(cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  return true;
}
__device__ __forceinline__ bool last_block(uint32_t *cnt, int n, uint32_t &last) {
  __threadfence();
  __syncthreads();
  if (!threadIdx.x) last = arrive(cnt, n);
  __syncthreads();
  if (!last) return false;
  __threadfence();
  return true;
}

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
  return exp2f(x);
}

// Register-resident 128-point orthonormal FWHT across 1 warp (lane owns dims lane + {0,32,64,96}).
__device__ __forceinline__ void fwht128_warp(float &x0, float &x1, float &x2, float &x3, int lane) {
  #pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const float p0 = __shfl_xor(x0, mask);
    const float p1 = __shfl_xor(x1, mask);
    const float p2 = __shfl_xor(x2, mask);
    const float p3 = __shfl_xor(x3, mask);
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


  const int64_t loc = out_cache_loc[t];
  if (loc <= 0) {
    return;
  }
  const int64_t pos = positions ? positions[t] : kPrefixKeep;

  __shared__ int32_t s_pk_id;
  if (tid == 0) {
    int32_t pk_id = -1;
    if (loc_to_pk != nullptr && pk_k_rot != nullptr && pk_v_rot != nullptr && pk_cap > 0) {
      if (pos < kPrefixKeep) {
        pk_id = loc_to_pk[loc];
        if (pk_id < 0 && pk_cap >= 32 && manage_pk != 0 && pk_bitmap != nullptr && pk_hint != nullptr) {
          const int nwords = pk_cap >> 5;
          const int start = int(atomicAdd(pk_hint, 1u) % uint32_t(nwords));
          for (int step = 0; step < nwords; ++step) {
            int wi = start + step;
            if (wi >= nwords) wi -= nwords;
            uint32_t w = __hip_atomic_load(pk_bitmap + wi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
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
    const uint32_t pair = __shfl(codes, (lane & 7) * 4 + i) >> (8 * (lane >> 3));
    word |= ((pair & 15u) << (4 * i)) | (((pair >> 4) & 7u) << (16 + 3 * i));
  }

  const size_t tok_h = size_t(loc) * kNumKVHeads + h;
  tq_words[tok_h * 32 + lane] = word;
  if (lane == 0) tq_scales[tok_h] = scales;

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
  const size_t cnt_idx = size_t(b) * kNumQHeads + hq;
  __threadfence();
  __syncwarp();
  uint32_t last = lane == 0 && arrive(split_cnt + cnt_idx, num_splits);
  if (!__shfl(last, 0)) return;
  __threadfence();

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
  cm = fmaxf(cm, __shfl_xor(cm, 16));
  cm = fmaxf(cm, __shfl_xor(cm, 8));
  cm = fmaxf(cm, __shfl_xor(cm, 4));
  cm = fmaxf(cm, __shfl_xor(cm, 2));
  cm = fmaxf(cm, __shfl_xor(cm, 1));

  const float sc_lo = (sl_lo > 0.0f && cm > -1e30f) ? fast_exp2f((sm_lo - cm) * kLog2e) : 0.0f;
  const float sc_hi = (sl_hi > 0.0f && cm > -1e30f) ? fast_exp2f((sm_hi - cm) * kLog2e) : 0.0f;
  float cl = fmaf(sl_lo, sc_lo, sl_hi * sc_hi);
  cl += __shfl_xor(cl, 16);
  cl += __shfl_xor(cl, 8);
  cl += __shfl_xor(cl, 4);
  cl += __shfl_xor(cl, 2);
  cl += __shfl_xor(cl, 1);

  float co0 = 0.0f, co1 = 0.0f, co2 = 0.0f, co3 = 0.0f;
  if (cm > -1e30f) {
    const uint32_t act_lo = uint32_t(__ballot(sc_lo > 0.0f));
    uint32_t m_lo = act_lo;
    while (m_lo) {
      const int s = __ffs(m_lo) - 1;
      m_lo &= (m_lo - 1u);
      const float sc = __shfl(sc_lo, s);
      const float *po = part_o + (ml_base + s) * kHeadDim;
      co0 = fmaf(ld_global_cg_f32(po + lane + 0),  sc, co0);
      co1 = fmaf(ld_global_cg_f32(po + lane + 32), sc, co1);
      co2 = fmaf(ld_global_cg_f32(po + lane + 64), sc, co2);
      co3 = fmaf(ld_global_cg_f32(po + lane + 96), sc, co3);
    }
    if (num_splits > 32) {
      uint32_t m_hi = uint32_t(__ballot(sc_hi > 0.0f));
      while (m_hi) {
        const int s = __ffs(m_hi) - 1;
        m_hi &= (m_hi - 1u);
        const float sc = __shfl(sc_hi, s);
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
__global__ __launch_bounds__(128) void tq_attn_split_gqa3_kernel(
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

  __shared__ __align__(16) float s_q[GROUP][kHeadDim];
  __shared__ __align__(16) float2 s_k4_pair[256]; // 2,048 B
  __shared__ __align__(16) float2 s_v3_pair[64];  //   512 B
  __shared__ __align__(16) int32_t s_locs[32];    //   128 B

  #pragma unroll
  for (int i = tid; i < 256; i += 128)
    s_k4_pair[i] = make_float2(kK4Centers[i & 15], kK4Centers[i >> 4]);
  if (tid < 64)
    s_v3_pair[tid] = make_float2(kV3Centers[tid & 7], kV3Centers[tid >> 3]);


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
    const bool all_quant = (t_base >= kPrefixKeep) || !pk_k_rot || !pk_v_rot || !loc_to_pk;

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
              words[u] = tq_words[tok_h * 32 + lane];
              sc_p[u]  = tq_scales[tok_h];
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
              words[u] = tq_words[tok_h * 32 + lane];
              sc_p[u]  = tq_scales[tok_h];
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
          const uint32_t word = tq_words[tok_h * 32 + lane];
          const uint32_t sc_p = tq_scales[tok_h];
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
  __shared__ __align__(16) float s_o[GROUP][4][kHeadDim];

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
  return rsqrtf(x);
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

__device__ __forceinline__ float swa_sigmoid_approx(float x) {
  return 1.0f / (1.0f + exp2f(-x * kSwaLog2E));
}
__device__ __forceinline__ float swa_exp2_ftz(float x) { return exp2f(x); }

__device__ __forceinline__ void swa_load_bf16_x4(const uint16_t *p, float &v0, float &v1, float &v2, float &v3) {
  const uint2 raw = *reinterpret_cast<const uint2 *>(p);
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
    float pcorr[kSwaGroup][64];
  };
  float s_red_m[WARPS][kSwaGroup];      //    48 B (4w) /    72 B (6w)
  float s_red_l[WARPS][kSwaGroup];      //    48 B (4w) /    72 B (6w)
  float s_kv_norm[4];                   //    16 B
  uint32_t s_is_last;                   //     4 B
};

static_assert(sizeof(SwaFusedSmem<kSwaWarps>) <= 32768, "SWA LDS limit");
__global__ __launch_bounds__(kSwaThreads) void swa_decode_fused_gqa3_kernel(SwaDecodeArgs a) {
  constexpr int WARPS = kSwaWarps;
  __shared__ SwaFusedSmem<WARPS> sm;
  const int bh = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x;
  const int b = bh / kSwaHkv;
  const int kvh = bh - b * kSwaHkv;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_splits = a.num_splits;
  const bool is_last_split = (sp == num_splits - 1);

  // metadata + split bounds so empty splits exit immediately without touching Q/R/sconv!
  const bool is_rail = (a.page_size == -1);
  const int rail_start = is_rail ? a.seq_lens[b] : 0;
  const int seq_len = is_rail ? (a.seq_lens[b + 1] - rail_start) : a.seq_lens[b];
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

  // static K/V sconv weights & cache prefix (only on sp == num_splits - 1, tid < 128!).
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


  if (seq_len <= 0) {
    if (is_last_split && tid < kSwaD) {
      #pragma unroll
      for (int g = 0; g < kSwaGroup; ++g) {
        const int qh = kvh * kSwaGroup + g;
        *(a.out_bf16 + size_t(b) * (kSwaHq * kSwaD) + qh * kSwaD + tid) = 0u;
      }
    }
    return;
  }

  const uint16_t *proj_row = a.projected + size_t(b) * a.proj_stride;

  if (!empty_split) {
    // Stage 1: In-register Q L2-clip (warps 0..2) and R L2-clip (warp 3).
  if (warp < kSwaGroup) {
    const int qh = kvh * kSwaGroup + warp;
    float q0, q1, q2, q3;
    swa_load_bf16_x4(proj_row + kOffQ + qh * kSwaD + lane * 4, q0, q1, q2, q3);
    q0 = __fmul_rn(q0, qs0);
    q1 = __fmul_rn(q1, qs1);
    q2 = __fmul_rn(q2, qs2);
    q3 = __fmul_rn(q3, qs3);
    const float sq = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, __fmul_rn(q3, q3))));
    const float c = swa_clip_coeff(warp_sum32(sq), a.qk_threshold, a.clip_eps);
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
        const float r_raw = bf16_to_f32(*(proj_row + kOffR + qh * kSwaDRel + lane));
        const float rs = swa_read_w(a.r_scale, qh * kSwaDRel + lane, a.scale_is_f32);
        rv = __fmul_rn(r_raw, rs);
      }
      float sq = __fmul_rn(rv, rv);
      sq = __fadd_rn(sq, __shfl_xor(sq, 8));
      sq = __fadd_rn(sq, __shfl_xor(sq, 4));
      sq = __fadd_rn(sq, __shfl_xor(sq, 2));
      sq = __fadd_rn(sq, __shfl_xor(sq, 1));
      const float c = swa_clip_coeff(sq, a.rel_threshold, a.clip_eps);
      if (lane < kSwaDRel) sm.s_r[g][lane] = swa_bf_round(__fmul_rn(rv, c));
    }
  }

  // Stage 2 (ONLY sp == num_splits - 1): K/V static sconv4 + K L2-clip + V RMSNorm + KV store!
  if (is_last_split) {
    float k_conv = 0.0f, v_conv = 0.0f;
    if (tid < kSwaD) {
      const int ch = kvh * kSwaD + tid;
      const float k_cur = bf16_to_f32(*(proj_row + kOffK + ch));
      const float v_cur = bf16_to_f32(*(proj_row + kOffV + ch));

      float k_acc = __fmul_rn(k_pre[2], kw[0]);
      k_acc = fmaf(k_pre[1], kw[1], k_acc);
      k_acc = fmaf(k_pre[0], kw[2], k_acc);
      k_acc = fmaf(k_cur, kw[3], k_acc);
      k_conv = swa_bf_round(__fmul_rn(__fadd_rn(k_acc, k_cur), kSwaConvScale));

      float v_acc = __fmul_rn(v_pre[2], vw[0]);
      v_acc = fmaf(v_pre[1], vw[1], v_acc);
      v_acc = fmaf(v_pre[0], vw[2], v_acc);
      v_acc = fmaf(v_cur, vw[3], v_acc);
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
      const float k_wsq = warp_sum32(__fmul_rn(k_conv, k_conv));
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
      const float v_wsq = warp_sum32(__fmul_rn(v_conv, v_conv));
      if (lane == 0) sm.s_kv_norm[warp] = v_wsq;
    }
    __syncthreads();
    if (tid < kSwaD) {
      const float v_tot = (sm.s_kv_norm[0] + sm.s_kv_norm[1]) + (sm.s_kv_norm[2] + sm.s_kv_norm[3]);
      const float v_c = swa_rsqrt_approx(fmaf(v_tot, 0.0078125f, a.norm_eps));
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
        acc_r = __fadd_rn(acc_r, __shfl_xor(acc_r, 8));
        acc_r = __fadd_rn(acc_r, __shfl_xor(acc_r, 4));
        acc_r = __fadd_rn(acc_r, __shfl_xor(acc_r, 2));
        acc_r = __fadd_rn(acc_r, __shfl_xor(acc_r, 1));
        rb[g] = swa_bf_round(__shfl(acc_r, 0));
      }
    }

    #pragma unroll
    for (int g = 0; g < kSwaGroup; ++g) {
      float dot = fmaf(q_r[g][0], k0,
                  fmaf(q_r[g][1], k1,
                  fmaf(q_r[g][2], k2, __fmul_rn(q_r[g][3], k3))));
      const float score = fmaf(warp_sum32(dot), a.softmax_scale, rb[g]);
      const float m_old = m_w[g];
      const float m_new = fmaxf(m_old, score);
      const float alpha = (m_old == -INFINITY) ? 0.0f : swa_exp2_ftz((m_old - m_new) * kSwaLog2E);
      const float p = swa_exp2_ftz((score - m_new) * kSwaLog2E);
      l_w[g] = fmaf(l_w[g], alpha, p);
      o_w[g][0] = fmaf(o_w[g][0], alpha, __fmul_rn(p, v0));
      o_w[g][1] = fmaf(o_w[g][1], alpha, __fmul_rn(p, v1));
      o_w[g][2] = fmaf(o_w[g][2], alpha, __fmul_rn(p, v2));
      o_w[g][3] = fmaf(o_w[g][3], alpha, __fmul_rn(p, v3));
      m_w[g] = m_new;
    }
  };

  auto load_hist_slot = [&](int pos) -> size_t {
    if (is_rail) return size_t(__ldg(reinterpret_cast<const int64_t *>(a.page_table) + rail_start + pos));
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
        acc_r = __fadd_rn(acc_r, __shfl_xor(acc_r, 8));
        acc_r = __fadd_rn(acc_r, __shfl_xor(acc_r, 4));
        acc_r = __fadd_rn(acc_r, __shfl_xor(acc_r, 2));
        acc_r = __fadd_rn(acc_r, __shfl_xor(acc_r, 1));
        const float my_rb = swa_bf_round(acc_r);

        const float d0 = fmaf(q_r[g][0], k0a.x,
                         fmaf(q_r[g][1], k0a.y,
                         fmaf(q_r[g][2], k0b.x, __fmul_rn(q_r[g][3], k0b.y))));
        const float d1 = fmaf(q_r[g][0], k1a.x,
                         fmaf(q_r[g][1], k1a.y,
                         fmaf(q_r[g][2], k1b.x, __fmul_rn(q_r[g][3], k1b.y))));
        const float keep = (half_id == 0) ? d0 : d1;
        const float send = (half_id == 0) ? d1 : d0;
        float hsum = __fadd_rn(keep, __shfl_xor(send, 16));
        hsum = __fadd_rn(hsum, __shfl_xor(hsum, 8));
        hsum = __fadd_rn(hsum, __shfl_xor(hsum, 4));
        hsum = __fadd_rn(hsum, __shfl_xor(hsum, 2));
        hsum = __fadd_rn(hsum, __shfl_xor(hsum, 1));
        const float my_sc = fmaf(hsum, a.softmax_scale, my_rb);
        const float oth_sc = __shfl_xor(my_sc, 16);
        const float sc0 = (half_id == 0) ? my_sc : oth_sc;
        const float sc1 = (half_id == 0) ? oth_sc : my_sc;

        const float m_old = m_w[g];
        const float m_new = fmaxf(m_old, fmaxf(sc0, sc1));
        const float alpha = (m_old == -INFINITY) ? 0.0f : swa_exp2_ftz((m_old - m_new) * kSwaLog2E);
        const float p0 = swa_exp2_ftz((sc0 - m_new) * kSwaLog2E);
        const float p1 = swa_exp2_ftz((sc1 - m_new) * kSwaLog2E);
        l_w[g] = fmaf(l_w[g], alpha, __fadd_rn(p0, p1));
        o_w[g][0] = fmaf(p1, v1a.x, fmaf(o_w[g][0], alpha, __fmul_rn(p0, v0a.x)));
        o_w[g][1] = fmaf(p1, v1a.y, fmaf(o_w[g][1], alpha, __fmul_rn(p0, v0a.y)));
        o_w[g][2] = fmaf(p1, v1b.x, fmaf(o_w[g][2], alpha, __fmul_rn(p0, v0b.x)));
        o_w[g][3] = fmaf(p1, v1b.y, fmaf(o_w[g][3], alpha, __fmul_rn(p0, v0b.y)));
        m_w[g] = m_new;
      }
      kr0 = nkr0; kr1 = nkr1; vr0 = nvr0; vr1 = nvr1;
    }
  }
  if (pos < tok_hi) {
    const size_t kv_base = (load_hist_slot(pos) * kSwaHkv + kvh) * kSwaD + lane * 4;
    float k0, k1, k2, k3, v0, v1, v2, v3;
    swa_load_bf16_x4(a.k_cache + kv_base, k0, k1, k2, k3);
    swa_load_bf16_x4(a.v_cache + kv_base, v0, v1, v2, v3);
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
          l_sp = fmaf(corr, sm.s_red_l[w][g], l_sp);
          const float4 ow = reinterpret_cast<const float4 *>(sm.s_red_o[g][w])[lane];
          o_sp.x = fmaf(corr, ow.x, o_sp.x);
          o_sp.y = fmaf(corr, ow.y, o_sp.y);
          o_sp.z = fmaf(corr, ow.z, o_sp.z);
          o_sp.w = fmaf(corr, ow.w, o_sp.w);
        }
      }
    }
    if (num_splits == 1) {
      const float inv_l = (m_sp > -INFINITY && l_sp > 0.0f) ? (1.0f / l_sp) : 0.0f;
      const float lse = (m_sp > -INFINITY) ? (m_sp + logf(l_sp)) : -INFINITY;
      const float sink_v = bf16_to_f32(*(proj_row + kOffSinks + qh));
      const float s_scale = inv_l * swa_sigmoid_approx(lse - sink_v);
      float g0, g1, g2, g3;
      swa_load_bf16_x4(proj_row + kOffGate + qh * kSwaD + lane * 4, g0, g1, g2, g3);
      uint16_t *dst = a.out_bf16 + size_t(b) * (kSwaHq * kSwaD) + qh * kSwaD + lane * 4;
      *(dst + 0) = f32_to_bf16(o_sp.x * s_scale * swa_sigmoid_approx(g0));
      *(dst + 1) = f32_to_bf16(o_sp.y * s_scale * swa_sigmoid_approx(g1));
      *(dst + 2) = f32_to_bf16(o_sp.z * s_scale * swa_sigmoid_approx(g2));
      *(dst + 3) = f32_to_bf16(o_sp.w * s_scale * swa_sigmoid_approx(g3));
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
    return;
  }

  // Stage 5: Last-CTA warp-per-Q-head vectorized float4 split-K combine + gate + sink!
  if (!last_block(a.split_cnt + bh, num_splits, sm.s_is_last)) return;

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
    m_max = fmaxf(m_max, __shfl_xor(m_max, 16));
    m_max = fmaxf(m_max, __shfl_xor(m_max, 8));
    m_max = fmaxf(m_max, __shfl_xor(m_max, 4));
    m_max = fmaxf(m_max, __shfl_xor(m_max, 2));
    m_max = fmaxf(m_max, __shfl_xor(m_max, 1));

    const float c_lo = (m_lo > -INFINITY && m_max > -INFINITY) ? swa_exp2_ftz((m_lo - m_max) * kSwaLog2E) : 0.0f;
    const float c_hi = (m_hi > -INFINITY && m_max > -INFINITY) ? swa_exp2_ftz((m_hi - m_max) * kSwaLog2E) : 0.0f;
    if (lane < num_splits) sm.pcorr[g][lane] = c_lo;
    if (lane + 32 < num_splits) sm.pcorr[g][lane + 32] = c_hi;
    const float l_tot = warp_sum32(fmaf(c_lo, l_lo, __fmul_rn(c_hi, l_hi)));
    __syncwarp();

    float4 o_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (m_max > -INFINITY) {
      #pragma unroll 1
      for (int s = 0; s < num_splits; ++s) {
        const float corr = sm.pcorr[g][s];
        if (corr > 0.0f) {
          const size_t stat = (size_t(s) * a.B + b) * kSwaHq + qh;
          const float4 ov = ld_global_cg_f32x4(a.part_o + stat * kSwaD + lane * 4);
          o_tot.x = fmaf(corr, ov.x, o_tot.x);
          o_tot.y = fmaf(corr, ov.y, o_tot.y);
          o_tot.z = fmaf(corr, ov.z, o_tot.z);
          o_tot.w = fmaf(corr, ov.w, o_tot.w);
        }
      }
    }
    const float inv_l = (m_max > -INFINITY && l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float lse = (m_max > -INFINITY) ? (m_max + logf(l_tot)) : -INFINITY;
    const float sink_v = bf16_to_f32(*(proj_row + kOffSinks + qh));
    const float s_scale = inv_l * swa_sigmoid_approx(lse - sink_v);
    float g0, g1, g2, g3;
    swa_load_bf16_x4(proj_row + kOffGate + qh * kSwaD + lane * 4, g0, g1, g2, g3);
    uint16_t *dst = a.out_bf16 + size_t(b) * (kSwaHq * kSwaD) + qh * kSwaD + lane * 4;
    *(dst + 0) = f32_to_bf16(o_tot.x * s_scale * swa_sigmoid_approx(g0));
    *(dst + 1) = f32_to_bf16(o_tot.y * s_scale * swa_sigmoid_approx(g1));
    *(dst + 2) = f32_to_bf16(o_tot.z * s_scale * swa_sigmoid_approx(g2));
    *(dst + 3) = f32_to_bf16(o_tot.w * s_scale * swa_sigmoid_approx(g3));
  }
}

constexpr int kVerifyMaxV = 8;
constexpr int kVerifyKvTile = 16;
constexpr int kVerifyDPad = 136; // Padded LDS pitch, in BF16 elements.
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
      uint16_t k[kVerifyKvTile][kVerifyDPad];
      uint16_t v[kVerifyKvTile][kVerifyDPad];
      uint16_t rel[32][kSwaDRel];
      uint16_t bias[kSwaGroup][kVerifyMaxV][32];
    } attn;
  } u;

  uint32_t s_is_last;
};
static_assert(sizeof(SwaVerifySmem) <= 32 * 1024, "SwaVerifySmem must fit inside 32 KiB");

template <int Width>
__device__ __forceinline__ float verify_lane_sum(float v) {
  #pragma unroll
  for (int x = Width / 2; x; x >>= 1)
    v = __fadd_rn(v, __shfl_xor(v, x));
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
      acc = fmaf(v, v, acc);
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
        for (int k = 0; k < 4; ++k) acc = fmaf(v[k], v[k], acc);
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

__device__ __forceinline__ void verify_output_x4(const SwaVerifyArgs &a, int t, int qh,
    int lane, float4 o_tot, float m_max, float l_tot, uint2 gate, uint16_t sink) {
  const float inv_l = (m_max > -INFINITY && l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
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

// gfx12: lane 16*h+j holds A[j,8*h:8*h+8], B[8*h:8*h+8,j]
// and C[8*h:8*h+8,j]. Put keys along M, queries along N, so the
// BF16 probability fragment is already in B order for V^T @ P.
using B8 = short __attribute__((ext_vector_type(8)));
using F8 = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ B8 frag(const uint16_t *p) {
  return *reinterpret_cast<const B8 *>(p);
}
__device__ __forceinline__ F8 wmma(B8 a, B8 b, F8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__global__ __launch_bounds__(kSwaThreads) void swa_verify_fused_gqa3_kernel(SwaVerifyArgs a) {
  __shared__ SwaVerifySmem sm;
  const int kvh = int(blockIdx.x);
  const int sp = int(blockIdx.y); // split 0 owns the new tokens
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int V = a.V;
  const int max_splits = a.num_splits;

  const bool is_rail = (a.page_size == -1);
  const int rail_start = is_rail ? a.seq_lens[0] : 0;
  const int seq_len = is_rail ? ((a.seq_lens[1] - rail_start) + V) : a.seq_lens[0];
  if (seq_len <= 0) {
    if (sp == 0) {
      for (int t = 0; t < V; ++t)
        for (int g = 0; g < kSwaGroup; ++g)
          a.out_bf16[(t * kSwaHq + kvh * kSwaGroup + g) * kSwaD + tid] = 0;
    }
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

    #pragma unroll 1
    for (int t = 0; t < V; ++t) {
      const uint16_t *proj_t = a.projected + size_t(t) * a.proj_stride;
      const uint16_t k_in_u16 = proj_t[kOffK + ch], v_in_u16 = proj_t[kOffV + ch];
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

      float k_acc = fmaf(kc0, kw[0], 0.0f);
      k_acc = fmaf(kc1, kw[1], k_acc);
      k_acc = fmaf(kc2, kw[2], k_acc);
      k_acc = fmaf(k_in, kw[3], k_acc);
      float v_acc = fmaf(vc0, vw[0], 0.0f);
      v_acc = fmaf(vc1, vw[1], v_acc);
      v_acc = fmaf(vc2, vw[2], v_acc);
      v_acc = fmaf(v_in, vw[3], v_acc);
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
      sm.u.s1.v_inv[vt] = swa_rsqrt_approx(fmaf(vsq, 1.0f / kSwaD, a.norm_eps));
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < V; ++t) {
      const uint16_t k_fin = f32_to_bf16(__fmul_rn(bf16_to_f32(sm.s_knew[t][tid]), sm.u.s1.k_coeff[t]));
      const uint16_t v_fin = f32_to_bf16(__fmul_rn(bf16_to_f32(sm.s_vnew[t][tid]), sm.u.s1.v_inv[t]));
      sm.s_knew[t][tid] = k_fin;
      sm.s_vnew[t][tid] = v_fin;

      const int64_t wloc = a.write_locs_is_i32
          ? int64_t(static_cast<const int32_t *>(a.write_locs)[t])
          : static_cast<const int64_t *>(a.write_locs)[t];
      if (wloc >= 0) {
        const size_t kv_off = (size_t(wloc) * kSwaHkv + kvh) * kSwaD + tid;
        a.k_cache[kv_off] = k_fin;
        a.v_cache[kv_off] = v_fin;
      }
    }
    __syncthreads(); // done with u.s1 before writing u.attn
  }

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

    // Two WMMA waves cover 24 columns (three heads x eight queries).
    // All four waves stage the paged history. The last tile on split 0
    // comes from LDS; it never races the scatter into the physical cache.
    auto &tile = sm.u.attn;
    const int col = lane & 15, half = (lane >> 4) * 8;
    const int g = warp * 2 + (col >> 3), t = col & 7;
    const bool active = g < kSwaGroup && t < V;
    float m = -INFINITY, l = 0.0f;
    F8 o[8] = {};
    #pragma unroll 1
    for (int base = tok_lo; ; base += kVerifyKvTile) {
      const bool tail = base >= tok_hi;
      const int n = tail ? V : min(kVerifyKvTile, tok_hi - base);
      const int dist_base = tail ? 0 : prefix_len - base;
      if (!tail) {
        #pragma unroll
        for (int j = tid >> 4; j < kVerifyKvTile; j += 8) {
          B8 k{}, v{};
          if (j < n) {
            const int pos = base + j;
            size_t slot;
            if (is_rail) {
              slot = size_t(reinterpret_cast<const int64_t *>(a.page_table)[rail_start + pos]);
            } else {
              const int pg = a.page_size == 1 ? pos : pos / a.page_size;
              slot = size_t(a.page_table[pg]) * a.page_size + (pos - pg * a.page_size);
            }
            const size_t off = (slot * kSwaHkv + kvh) * kSwaD + col * 8;
            k = frag(a.k_cache + off);
            v = frag(a.v_cache + off);
          }
          *reinterpret_cast<B8 *>(tile.k[j] + col * 8) = k;
          *reinterpret_cast<B8 *>(tile.v[j] + col * 8) = v;
        }
      }
      // Rows 0..22 correspond to distances base+7 through base-15.
      if (tid < 64) {
        const int r = tid >> 1, d = dist_base + 7 - r;
        const int start = (tid & 1) * 8;
        *reinterpret_cast<B8 *>(tile.rel[r] + start) =
            (r < kVerifyRelWin && unsigned(d) < kSwaRelExtent)
                ? frag(a.rel_proj_T + d * kSwaDRel + start) : B8{};
      }
      __syncthreads();
      if (warp < 2) {
        const B8 r = active ? frag(tile.s_r[g][t] + half) : B8{};
        #pragma unroll
        for (int j = 0; j < 32; j += 16) {
          F8 b = wmma(frag(tile.rel[j + col] + half), r, F8{});
          B8 bits;
          #pragma unroll
          for (int i = 0; i < 8; ++i) bits[i] = f32_to_bf16(b[i]);
          if (active) *reinterpret_cast<B8 *>(tile.bias[g][t] + j + half) = bits;
        }
        __syncwarp();
        F8 scores{};
        #pragma unroll
        for (int ks = 0; ks < kSwaD; ks += 16) {
          B8 k = tail ? (col < n ? frag(sm.s_knew[col] + ks + half) : B8{})
                      : frag(tile.k[col] + ks + half);
          B8 q = active ? frag(tile.s_q[g][t] + ks + half) : B8{};
          scores = wmma(k, q, scores);
        }
        float top = m;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int j = half + i, d = dist_base + t - j;
          scores[i] = active && j < n && unsigned(d) <= unsigned(a.window_size)
              ? fmaf(scores[i], a.softmax_scale, bf16_to_f32(tile.bias[g][t][7 - t + j]))
              : -INFINITY;
          top = fmaxf(top, scores[i]);
        }
        top = fmaxf(top, __shfl_xor(top, 16));
        const float alpha = m > -INFINITY ? swa_exp2_ftz((m - top) * kSwaLog2E) : 0.0f;
        B8 p;
        F8 probs;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          probs[i] = scores[i] > -INFINITY ? swa_exp2_ftz((scores[i] - top) * kSwaLog2E) : 0.0f;
          p[i] = f32_to_bf16(probs[i]);
        }
        // Match the CUDA four-lane denominator tree: sum neighboring pairs,
        // then corresponding pairs in the other half, then reduce four pairs.
        float pairs[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float pair = probs[2*i] + probs[2*i+1];
          pairs[i] = pair + __shfl_xor(pair, 16);
        }
        l = fmaf(l, alpha, (pairs[0] + pairs[1]) + (pairs[2] + pairs[3]));
        m = top;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          B8 v;
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int j = half + i, d = nb * 16 + col;
            v[i] = tail ? (j < n ? sm.s_vnew[j][d] : 0) : tile.v[j][d];
          }
          o[nb] = wmma(v, p, o[nb] * alpha);
        }
      }
      if (tail || (!owns_tail && base + n == tok_hi)) break;
      __syncthreads();  // All WMMA reads finish before overwriting this tile.
    }
    if (active) {
      const int qh = kvh * kSwaGroup + g;
      const int head = t * kSwaHq + qh;
      if (num_splits == 1) {
        const uint16_t *proj = a.projected + size_t(t) * a.proj_stride;
        const float sink = bf16_to_f32(proj[kOffSinks + qh]);
        const float scale = l > 0 ? (1.0f / l) * swa_sigmoid_approx((m + logf(l)) - sink) : 0;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          const int d = nb * 16 + half;
          const uint16_t *gate = proj + kOffGate + qh * kSwaD + d;
          B8 result;
          #pragma unroll
          for (int i = 0; i < 8; ++i)
            result[i] = f32_to_bf16(o[nb][i] * scale * swa_sigmoid_approx(bf16_to_f32(gate[i])));
          *reinterpret_cast<B8 *>(a.out_bf16 + head * kSwaD + d) = result;
        }
      } else {
        float *po = a.part_o + (sp * V * kSwaHq + head) * kSwaD;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          const int d = nb * 16 + half;
          *reinterpret_cast<volatile Payload4 *>(po + d) = o[nb].lo;
          *reinterpret_cast<volatile Payload4 *>(po + d + 4) = o[nb].hi;
        }
        if (!half) {
          const int stat = head * num_splits + sp;
          st_global_cg_f32(a.part_m + stat, m);
          st_global_cg_f32(a.part_l + stat, l);
        }
      }
    }
  }
  if (num_splits == 1 || !last_block(a.split_cnt + kvh, num_splits, sm.s_is_last)) return;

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
    // Keep four 128-bit loads in flight without keeping the entire split set in VGPRs.
    constexpr int kBurst = 4;
    const int stride = V * kSwaHq * kSwaD;
    const float *base = a.part_o + (t * kSwaHq + qh) * kSwaD + lane * 4;
    float4 ov[kBurst];
    #pragma unroll
    for (int j = 0; j < kBurst; ++j)
      if (j < num_splits) ov[j] = ld_global_cg_f32x4(base + j * stride);
    float m_max = fmaxf(m_lo, m_hi);
    m_max = fmaxf(m_max, __shfl_xor(m_max, 16));
    m_max = fmaxf(m_max, __shfl_xor(m_max, 8));
    m_max = fmaxf(m_max, __shfl_xor(m_max, 4));
    m_max = fmaxf(m_max, __shfl_xor(m_max, 2));
    m_max = fmaxf(m_max, __shfl_xor(m_max, 1));

    const float c_lo = (m_lo > -INFINITY && m_max > -INFINITY) ? swa_exp2_ftz((m_lo - m_max) * kSwaLog2E) : 0.0f;
    const float c_hi = (m_hi > -INFINITY && m_max > -INFINITY) ? swa_exp2_ftz((m_hi - m_max) * kSwaLog2E) : 0.0f;
    const float l_tot = warp_sum32(fmaf(c_lo, l_lo, __fmul_rn(c_hi, l_hi)));
    float4 o_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto accumulate = [&](float corr, float4 o) {
      o_tot.x = fmaf(corr, o.x, o_tot.x);
      o_tot.y = fmaf(corr, o.y, o_tot.y);
      o_tot.z = fmaf(corr, o.z, o_tot.z);
      o_tot.w = fmaf(corr, o.w, o_tot.w);
    };
    #pragma unroll
    for (int j = 0; j < kBurst; ++j) {
      if (j < num_splits) accumulate(__shfl(c_lo, j), ov[j]);
    }
    #pragma unroll 1
    for (int j = kBurst; j < num_splits; ++j) {
      const float corr = __shfl(j < 32 ? c_lo : c_hi, j & 31);
      accumulate(corr, ld_global_cg_f32x4(base + j * stride));
    }
    verify_output_x4(a, t, qh, lane, o_tot, m_max, l_tot, gate, sink);
  }
}

} // namespace swa
} // namespace st_rdna_attention

extern "C" {
int st_tq_store_slots(
    const uint16_t *k_bf16,
    const uint16_t *v_bf16,
    const int64_t *out_cache_loc,
    const int64_t *positions,
    const float *signs,
    uint32_t *tq_words,
    uint32_t *tq_scales,
    int32_t *loc_to_pk,
    uint32_t *pk_bitmap,
    uint32_t *pk_hint,
    uint16_t *pk_k_rot,
    uint16_t *pk_v_rot,
    int pk_cap,
    int manage_pk,
    int num_tokens,
    int use_pdl,
    void *stream_ptr)
{
  if (!k_bf16 || !v_bf16 || !out_cache_loc || !signs || !tq_words || !tq_scales) return -1;
  if (num_tokens <= 0) return 0;
  (void)use_pdl;
  st_rdna_attention::tq::tq_store_slots_kernel<<<num_tokens, 256, 0, reinterpret_cast<hipStream_t>(stream_ptr)>>>(
      k_bf16, v_bf16, out_cache_loc, positions, signs, tq_words, tq_scales,
      loc_to_pk, pk_bitmap, pk_hint, pk_k_rot, pk_v_rot, pk_cap, manage_pk);
  return hipGetLastError() == hipSuccess ? 0 : -10;
}

int st_tq_attn_gqa3(
    const uint16_t *q_bf16,
    const uint32_t *tq_words,
    const uint32_t *tq_scales,
    const int32_t *req_to_token,
    const int32_t *query_req_idx,
    const int64_t *query_pos,
    const int32_t *query_seq_len,
    const float *signs,
    const int32_t *loc_to_pk,
    const uint16_t *pk_k_rot,
    const uint16_t *pk_v_rot,
    const uint16_t *rel_bias,
    const uint16_t *sinks,
    const uint16_t *gate,
    float *part_m,
    float *part_l,
    float *part_o,
    uint32_t *split_cnt,
    uint16_t *out_bf16,
    int num_q_tokens,
    int req_stride,
    int num_splits,
    int use_pdl,
    void *stream_ptr)
{
  if (!q_bf16 || !tq_words || !tq_scales || !req_to_token || !query_req_idx ||
      !query_pos || !query_seq_len || !signs || !rel_bias || !sinks || !gate || !out_bf16)
    return -1;
  if (num_q_tokens <= 0 || req_stride <= 0 || num_splits <= 0) return -2;

  using namespace st_rdna_attention;
  (void)use_pdl;
  if (num_splits > 1 && (!part_m || !part_l || !part_o)) return -3;
  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  // The in-kernel reducer scans two groups of 32 lanes. Larger externally
  // supplied split counts can still use the ordered second launch.
  if (num_splits > 64) split_cnt = nullptr;
  auto launch = [&](auto group, auto single) {
    constexpr int G = decltype(group)::value;
    constexpr bool One = decltype(single)::value;
    dim3 grid(num_q_tokens, tq::kNumQHeads / G, num_splits);
    tq::tq_attn_split_gqa3_kernel<G, One><<<grid, 128, 0, stream>>>(
        q_bf16, tq_words, tq_scales, req_to_token, query_req_idx, query_pos, query_seq_len,
        signs, loc_to_pk, pk_k_rot, pk_v_rot, rel_bias, sinks, gate,
        part_m, part_l, part_o, split_cnt, out_bf16, req_stride, num_splits);
  };
  auto dispatch = [&](auto single) {
    if (num_q_tokens <= 4) launch(std::integral_constant<int, 1>{}, single);
    else launch(std::integral_constant<int, 3>{}, single);
  };
  if (num_splits == 1) dispatch(std::true_type{});
  else dispatch(std::false_type{});
  if (hipGetLastError() != hipSuccess) return num_splits == 1 ? -10 : -11;
  if (num_splits == 1 || split_cnt) return 0;
  tq::tq_combine_inv_rht_gate_sink_kernel<<<dim3(num_q_tokens, tq::kNumQHeads), 32, 0, stream>>>(
      part_m, part_l, part_o, sinks, gate, signs, out_bf16, num_splits);
  return hipGetLastError() == hipSuccess ? 0 : -12;
}

int st_swa_decode_fused_gqa3(
    const uint16_t *projected,
    int proj_stride,
    const void *k_sconv_w,
    const void *v_sconv_w,
    int64_t sw0,
    int64_t sw1,
    int w_is_f32,
    uint16_t *k_sconv_cache,
    uint16_t *v_sconv_cache,
    int64_t sc0,
    int64_t sc1,
    const int64_t *sconv_indices,
    const uint8_t *sconv_mask,
    const uint8_t *track_mask,
    const int64_t *track_indices,
    const void *q_scale,
    const void *r_scale,
    int scale_is_f32,
    const uint16_t *rel_proj_T,
    uint16_t *k_cache,
    uint16_t *v_cache,
    int page_size,
    const int32_t *page_table,
    int page_table_stride,
    const int32_t *seq_lens,
    const void *write_locs,
    int write_locs_is_i32,
    float softmax_scale,
    float qk_threshold,
    float rel_threshold,
    float clip_eps,
    float norm_eps,
    int window_size,
    float *part_o,
    float *part_m,
    float *part_l,
    uint32_t *split_cnt,
    uint16_t *out_bf16,
    int B,
    int num_splits,
    int use_pdl,
    void *stream_ptr)
{
  using namespace st_rdna_attention;
  (void)use_pdl;
  if (!projected || !k_sconv_w || !v_sconv_w || !k_sconv_cache || !v_sconv_cache ||
      !sconv_indices || !sconv_mask || !q_scale || !r_scale || !rel_proj_T ||
      !k_cache || !v_cache || !page_table || !seq_lens || !write_locs || !out_bf16)
    return -1;
  if (B <= 0 || (page_size <= 0 && page_size != -1) || num_splits <= 0 || num_splits > 64) return -2;
  if (num_splits > 1 && (!part_o || !part_m || !part_l || !split_cnt)) return -3;

  swa::SwaDecodeArgs args{
      projected, proj_stride,
      k_sconv_w, v_sconv_w, sw0, sw1, w_is_f32,
      k_sconv_cache, v_sconv_cache, sc0, sc1,
      sconv_indices, sconv_mask, track_mask, track_indices,
      q_scale, r_scale, scale_is_f32, rel_proj_T,
      k_cache, v_cache, page_size, page_table, page_table_stride, seq_lens,
      write_locs, write_locs_is_i32,
      softmax_scale, qk_threshold, rel_threshold, clip_eps, norm_eps, window_size,
      part_o, part_m, part_l, split_cnt, out_bf16, B, num_splits};

  const dim3 grid(B * swa::kSwaHkv, num_splits);
  swa::swa_decode_fused_gqa3_kernel<<<grid, swa::kSwaThreads, 0, reinterpret_cast<hipStream_t>(stream_ptr)>>>(args);
  return hipGetLastError() == hipSuccess ? 0 : -10;
}

int st_swa_verify_fused_gqa3(
    const uint16_t *projected,
    int proj_stride,
    const void *k_sconv_w,
    const void *v_sconv_w,
    int64_t sw0,
    int64_t sw1,
    int w_is_f32,
    const uint16_t *k_sconv_cache,
    const uint16_t *v_sconv_cache,
    int64_t sc0,
    int64_t sc1,
    const int64_t *sconv_indices,
    const uint8_t *sconv_mask,
    uint16_t *k_window, uint16_t *v_window,
    int64_t k_swb, int64_t k_swt, int64_t k_sww,
    int64_t v_swb, int64_t v_swt, int64_t v_sww,
    const int32_t *window_rows,
    const void *q_scale,
    const void *r_scale,
    int scale_is_f32,
    const uint16_t *rel_proj_T,
    uint16_t *k_cache,
    uint16_t *v_cache,
    int page_size,
    const int32_t *page_table,
    int page_table_stride,
    const int32_t *seq_lens,
    const void *write_locs,
    int write_locs_is_i32,
    float softmax_scale,
    float qk_threshold,
    float rel_threshold,
    float clip_eps,
    float norm_eps,
    int window_size,
    float *part_o,
    float *part_m,
    float *part_l,
    uint32_t *split_cnt,
    uint16_t *out_bf16,
    int B,
    int num_splits,
    int use_pdl,
    void *stream_ptr)
{
  using namespace st_rdna_attention;
  (void)use_pdl;
  if (!projected || !k_sconv_w || !v_sconv_w || !k_sconv_cache || !v_sconv_cache ||
      !k_window || !v_window || !sconv_indices || !sconv_mask || !q_scale || !r_scale || !rel_proj_T ||
      !k_cache || !v_cache || !page_table || !seq_lens || !write_locs || !out_bf16)
    return -1;
  if (B < 1 || B > swa::kVerifyMaxV || (page_size <= 0 && page_size != -1) || num_splits < 1 || num_splits > 64 ||
      proj_stride < swa::kOffSinks + swa::kSwaHq || proj_stride % 4 || window_size < 0 ||
      window_size >= swa::kSwaRelExtent) return -2;
  if (num_splits > 1 && (!part_o || !part_m || !part_l || !split_cnt)) return -3;

  swa::SwaVerifyArgs args{
      projected, proj_stride,
      k_sconv_w, v_sconv_w, sw0, sw1, w_is_f32,
      k_sconv_cache, v_sconv_cache, sc0, sc1,
      sconv_indices, sconv_mask,
      k_window, v_window, k_swb, k_swt, k_sww, v_swb, v_swt, v_sww, window_rows,
      q_scale, r_scale, scale_is_f32, rel_proj_T,
      k_cache, v_cache, page_size, page_table, page_table_stride, seq_lens,
      write_locs, write_locs_is_i32,
      softmax_scale, qk_threshold, rel_threshold, clip_eps, norm_eps, window_size,
      part_o, part_m, part_l, split_cnt, out_bf16, B, num_splits};

  const dim3 grid(swa::kSwaHkv, num_splits);
  swa::swa_verify_fused_gqa3_kernel<<<grid, swa::kSwaThreads, 0, reinterpret_cast<hipStream_t>(stream_ptr)>>>(args);
  return hipGetLastError() == hipSuccess ? 0 : -10;
}

} // extern "C"
