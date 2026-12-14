// SPDX-License-Identifier: FSL-1.1-ALv2
// Copyright 2026 Synoros
//
// Group-32 symmetric INT4 weight-only GEMV / low-M (B <= 8) kernels for SM120.
// Used to compress unquantized BF16 speculative draft models (3-layer MTP + folded
// 201k x 256 Markov head) by 3.56x with zero impact on target-verified accuracy.
//
// Packing layout (group_size = 32, cols % 32 == 0):
//   q_words: [rows, cols / 8]  uint32  (8 unsigned nibbles u = clamp(round(w/s), -8, 7) + 8)
//            packed in interleaved lane order per uint32 so 4 uint32 (= 1 uint4 = 1 group of 32):
//            word j (j in 0..3) holds columns [g*32 + j*8 .. g*32 + j*8 + 7] as:
//              nibble 0 (bits  0.. 3): col + 0,  nibble 4 (bits 16..19): col + 1
//              nibble 1 (bits  4.. 7): col + 2,  nibble 5 (bits 20..23): col + 3
//              nibble 2 (bits  8..11): col + 4,  nibble 6 (bits 24..27): col + 5
//              nibble 3 (bits 12..15): col + 6,  nibble 7 (bits 28..31): col + 7
//            This lets each pair (col+2k, col+2k+1) unpack directly into an FP16x2 via
//            `((w >> (4*k)) & 0x000F000Fu) | 0x64006400u` minus `half2(1032.0, 1032.0)`
//            with ZERO I2F instructions and exact integer representation in [-8..7].
//   scales:  [rows, cols / 32] uint16 (IEEE FP16 per 32-element group).

#pragma once

#include "trellis_common.cuh"

namespace sglang_trellis {
namespace draft_w4 {

constexpr int kGroupSize = 32;
constexpr uint32_t kFp16Bias1024Pair = 0x64006400u; // half2(1024.0, 1024.0): ULP == 1.0
constexpr uint32_t kNibblePairMask   = 0x000F000Fu;

// Unpack 8 nibbles in `w` into 4 exact integer half2 pairs in [-8..7] and dot with 4 half2 of X.
__device__ __forceinline__ __half2 dot8_q4_h2(
    uint32_t w,
    uint4 x_pair4,
    __half2 h2_neg1032,
    __half2 acc)
{
  const uint32_t p0 = (w & kNibblePairMask) | kFp16Bias1024Pair;
  const uint32_t p1 = ((w >> 4) & kNibblePairMask) | kFp16Bias1024Pair;
  const uint32_t p2 = ((w >> 8) & kNibblePairMask) | kFp16Bias1024Pair;
  const uint32_t p3 = ((w >> 12) & kNibblePairMask) | kFp16Bias1024Pair;
  const __half2 w0 = __hadd2(*reinterpret_cast<const __half2 *>(&p0), h2_neg1032);
  const __half2 w1 = __hadd2(*reinterpret_cast<const __half2 *>(&p1), h2_neg1032);
  const __half2 w2 = __hadd2(*reinterpret_cast<const __half2 *>(&p2), h2_neg1032);
  const __half2 w3 = __hadd2(*reinterpret_cast<const __half2 *>(&p3), h2_neg1032);
  acc = __hfma2(w0, *reinterpret_cast<const __half2 *>(&x_pair4.x), acc);
  acc = __hfma2(w1, *reinterpret_cast<const __half2 *>(&x_pair4.y), acc);
  acc = __hfma2(w2, *reinterpret_cast<const __half2 *>(&x_pair4.z), acc);
  acc = __hfma2(w3, *reinterpret_cast<const __half2 *>(&x_pair4.w), acc);
  return acc;
}

// Convert 8 BF16 elements (one uint4) to 8 FP16 elements (one uint4) in registers.
__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 b) {
  const float2 f0 = bf16x2_to_f32x2(b.x);
  const float2 f1 = bf16x2_to_f32x2(b.y);
  const float2 f2 = bf16x2_to_f32x2(b.z);
  const float2 f3 = bf16x2_to_f32x2(b.w);
  const __half2 h0 = __float22half2_rn(f0);
  const __half2 h1 = __float22half2_rn(f1);
  const __half2 h2 = __float22half2_rn(f2);
  const __half2 h3 = __float22half2_rn(f3);
  return make_uint4(
      *reinterpret_cast<const uint32_t *>(&h0),
      *reinterpret_cast<const uint32_t *>(&h1),
      *reinterpret_cast<const uint32_t *>(&h2),
      *reinterpret_cast<const uint32_t *>(&h3));
}

// ---------------------------------------------------------------------------
// 1. Pack BF16 [rows, cols] -> Group-32 INT4 q_words + FP16 scales (on-GPU at load)
// ---------------------------------------------------------------------------
__global__ void draft_w4_pack_bf16_kernel(
    const uint16_t *__restrict__ w_bf16, // [rows, cols]
    uint32_t *__restrict__ q_words,      // [rows, cols / 8]
    uint16_t *__restrict__ scales_f16,   // [rows, cols / 32]
    int rows,
    int cols)
{
  // One warp packs one 32-element group: lane i owns element i of the group.
  const int groups_per_row = cols >> 5;
  const int g_global = int(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_groups = rows * groups_per_row;
  if (g_global >= total_groups) return;

  const int row = g_global / groups_per_row;
  const int g = g_global - row * groups_per_row;
  const float val = bf16_to_f32(w_bf16[size_t(row) * cols + g * 32 + lane]);

  float amax = fabsf(val);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  const float scale = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
  const __half scale_h = __float2half_rn(scale);
  const float inv_scale = (__half2float(scale_h) > 0.0f) ? (1.0f / __half2float(scale_h)) : 0.0f;

  int q = __float2int_rn(val * inv_scale);
  if (q < -8) q = -8;
  if (q > 7) q = 7;
  const uint32_t u = static_cast<uint32_t>(q + 8) & 0xFu;

  // Pack 4 uint32 words in interleaved pair order:
  // word j (j=0..3) takes lanes [8*j .. 8*j+7] ->
  //   even lanes 8*j+2*k -> bits 4*k..4*k+3, odd lanes 8*j+2*k+1 -> bits 16+4*k..19+4*k.
  const int sub_lane = lane & 7;
  const int pair_idx = sub_lane >> 1;
  const int is_odd = sub_lane & 1;
  const uint32_t contrib = u << (is_odd ? (16 + 4 * pair_idx) : (4 * pair_idx));
  uint32_t word = contrib;
  word |= __shfl_xor_sync(0xFFFFFFFFu, word, 1);
  word |= __shfl_xor_sync(0xFFFFFFFFu, word, 2);
  word |= __shfl_xor_sync(0xFFFFFFFFu, word, 4);

  if ((lane & 7) == 0) {
    const int j = lane >> 3;
    q_words[size_t(g_global) * 4 + j] = word;
  }
  if (lane == 0) {
    scales_f16[g_global] = *reinterpret_cast<const uint16_t *>(&scale_h);
  }
}

// ---------------------------------------------------------------------------
// 2. General Low-M (B <= 8) Group-32 INT4 GEMV/GEMM for 3-layer MTP draft
// ---------------------------------------------------------------------------
// 4 warps/CTA = 4 rows/CTA (grid = ceil(rows / 4)), each warp strides across K groups
// in steps of 32 groups (1,024 cols/iter) with coalesced 128-bit weight loads.
// Stages X[B, cols] into L1/L2 (and converts BF16->FP16 in registers on the fly).
template <int MAX_B, bool HAS_BIAS>
__global__ __launch_bounds__(128, 6) void draft_w4_lowm_kernel(
    const uint32_t *__restrict__ q_words,   // [rows, cols / 8]
    const uint16_t *__restrict__ scales_f16,// [rows, cols / 32]
    const uint16_t *__restrict__ x_bf16,    // [B, cols]
    const uint16_t *__restrict__ bias_bf16, // [rows] or nullptr
    uint16_t *__restrict__ out_bf16,        // [B, rows]
    int B,
    int rows,
    int cols)
{
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = int(blockIdx.x) * 4 + warp;
  if (row >= rows) return;

  pdl_wait();
  pdl_launch_dependents();

  const int groups = cols >> 5;
  const uint4 *w_row = reinterpret_cast<const uint4 *>(q_words + size_t(row) * (groups * 4));
  const uint16_t *s_row = scales_f16 + size_t(row) * groups;
  const uint4 *x_u4 = reinterpret_cast<const uint4 *>(x_bf16);
  const int x_stride_u4 = cols >> 3; // cols / 8

  const __half2 h2_neg1032 = __float2half2_rn(-1032.0f);
  float acc[MAX_B];
  #pragma unroll
  for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

  // Each lane handles group g = lane, lane + 32, ... -> 32 lanes read 32 consecutive
  // 16-byte uint4s (512 B = 4 full cache lines, 100% coalesced).
  #pragma unroll 1
  for (int g = lane; g < groups; g += 32) {
    const uint4 w4 = ld_w_v4<false>(w_row + g);
    const uint16_t sc_bits = ld_w_u16<false>(s_row + g);
    const float sc = __half2float(*reinterpret_cast<const __half *>(&sc_bits));

    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
      if (b >= B) break;
      const uint4 *xb = x_u4 + size_t(b) * x_stride_u4 + g * 4;
      const uint4 x0 = bf16x8_to_f16x8(__ldg(xb + 0));
      const uint4 x1 = bf16x8_to_f16x8(__ldg(xb + 1));
      const uint4 x2 = bf16x8_to_f16x8(__ldg(xb + 2));
      const uint4 x3 = bf16x8_to_f16x8(__ldg(xb + 3));
      __half2 h = __float2half2_rn(0.0f);
      h = dot8_q4_h2(w4.x, x0, h2_neg1032, h);
      h = dot8_q4_h2(w4.y, x1, h2_neg1032, h);
      h = dot8_q4_h2(w4.z, x2, h2_neg1032, h);
      h = dot8_q4_h2(w4.w, x3, h2_neg1032, h);
      const float2 f = __half22float2(h);
      acc[b] = fmaf(f.x + f.y, sc, acc[b]);
    }
  }

  const float bias_val = (HAS_BIAS && bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row]) : 0.0f;
  #pragma unroll
  for (int b = 0; b < MAX_B; ++b) {
    if (b >= B) break;
    float s = acc[b];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    }
    if (lane == 0) {
      out_bf16[size_t(b) * rows + row] = f32_to_bf16(s + bias_val);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Dedicated K=256 Markov Head Step (`y = [base +] bias + latent @ W_q4^T`)
// ---------------------------------------------------------------------------
// For Inkling2MTPHead._fold_weight [201,024, 256] (K=256 == 8 groups of 32!):
// 1 CTA = 256 threads = 32 rows (8 threads/row, 1 group of 32 per thread -> ZERO loop!).
// Stages latent[256] into 512 B of SMEM as FP16 once per CTA -> 100% coalesced 128 B
// weight loads, 3-step intra-row shuffle, optional fused base_logits add & bias!
template <bool ADD_BASE>
__global__ __launch_bounds__(256, 4) void draft_w4_markov_k256_kernel(
    const uint32_t *__restrict__ q_words,    // [rows, 32] (8 groups * 4 u32)
    const uint16_t *__restrict__ scales_f16, // [rows, 8]
    const uint16_t *__restrict__ latent_bf16,// [B, 256]
    const uint16_t *__restrict__ bias_bf16,  // [rows] (nullable)
    const uint16_t *__restrict__ base_bf16,  // [B, rows] (used when ADD_BASE)
    uint16_t *__restrict__ out_bf16,         // [B, rows]
    int rows,
    int base_stride)
{
  __shared__ uint4 s_x[32]; // 256 FP16 = 32 uint4 (512 B)
  const int b = int(blockIdx.y);
  const int tid = threadIdx.x;
  const int row = int(blockIdx.x) * 32 + (tid >> 3);
  const int g = tid & 7; // 0..7 (group index within K=256)

  pdl_wait();
  pdl_launch_dependents();

  if (tid < 32) {
    const uint4 *xb = reinterpret_cast<const uint4 *>(latent_bf16 + size_t(b) * 256);
    s_x[tid] = bf16x8_to_f16x8(__ldg(xb + tid));
  }
  __syncthreads();

  const bool row_ok = (row < rows);
  float s = 0.0f;
  if (row_ok) {
    // 8 consecutive threads read 8 consecutive uint4 (128 B = 1 exact cache line per row!).
    const uint4 *w_row = reinterpret_cast<const uint4 *>(q_words + size_t(row) * 32);
    const uint4 w4 = ld_w_v4<false>(w_row + g);
    const uint16_t sc_bits = ld_w_u16<false>(scales_f16 + size_t(row) * 8 + g);
    const float sc = __half2float(*reinterpret_cast<const __half *>(&sc_bits));

    const __half2 h2_neg1032 = __float2half2_rn(-1032.0f);
    __half2 h = __float2half2_rn(0.0f);
    h = dot8_q4_h2(w4.x, s_x[g * 4 + 0], h2_neg1032, h);
    h = dot8_q4_h2(w4.y, s_x[g * 4 + 1], h2_neg1032, h);
    h = dot8_q4_h2(w4.z, s_x[g * 4 + 2], h2_neg1032, h);
    h = dot8_q4_h2(w4.w, s_x[g * 4 + 3], h2_neg1032, h);
    const float2 f = __half22float2(h);
    s = (f.x + f.y) * sc;
  }

  // 3-step warp shuffle executed unconditionally by all 32 lanes (avoids warp deadlock when rows % 4 != 0).
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);

  if (row_ok && g == 0) {
    if (bias_bf16 != nullptr) s += bf16_to_f32(bias_bf16[row]);
    if constexpr (ADD_BASE) {
      s += bf16_to_f32(base_bf16[size_t(b) * base_stride + row]);
    }
    out_bf16[size_t(b) * rows + row] = f32_to_bf16(s);
  }
}

// Fused greedy argmax step for K=256 Markov head:
// Computes argmax_{r < vocab_limit} softcap(base[r] + bias[r] + dot(latent, W_q4[r]))
// directly in 2 kernels (block-argmax -> 1-block final reduce), eliminating BOTH the
// 201k BF16 logits store/reload AND the softcap/mask/argmax kernels!
__global__ __launch_bounds__(256, 4) void draft_w4_markov_k256_argmax_stage1_kernel(
    const uint32_t *__restrict__ q_words,     // [rows, 32]
    const uint16_t *__restrict__ scales_f16,  // [rows, 8]
    const uint16_t *__restrict__ latent_bf16, // [B, 256]
    const uint16_t *__restrict__ bias_bf16,   // [rows] (nullable)
    const uint16_t *__restrict__ base_bf16,   // [B, base_stride]
    float *__restrict__ part_val,             // [B, gridDim.x]
    int32_t *__restrict__ part_idx,           // [B, gridDim.x]
    int vocab_limit,
    int base_stride)
{
  __shared__ uint4 s_x[32];
  __shared__ float s_max_v[8];
  __shared__ int32_t s_max_i[8];

  const int b = int(blockIdx.y);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = tid & 7;
  // Each CTA processes 4 tiles of 32 rows = 128 rows -> gridDim.x = ceil(200058/128) = 1563 CTAs!
  const int row_base = int(blockIdx.x) * 128 + (tid >> 3);

  pdl_wait();
  pdl_launch_dependents();

  if (tid < 32) {
    const uint4 *xb = reinterpret_cast<const uint4 *>(latent_bf16 + size_t(b) * 256);
    s_x[tid] = bf16x8_to_f16x8(__ldg(xb + tid));
  }
  __syncthreads();

  const __half2 h2_neg1032 = __float2half2_rn(-1032.0f);
  float best_v = -INFINITY;
  int32_t best_i = 0;

  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int row = row_base + it * 32;
    const bool row_ok = (row < vocab_limit);
    float s = 0.0f;
    if (row_ok) {
      const uint4 *w_row = reinterpret_cast<const uint4 *>(q_words + size_t(row) * 32);
      const uint4 w4 = ld_w_v4<false>(w_row + g);
      const uint16_t sc_bits = ld_w_u16<false>(scales_f16 + size_t(row) * 8 + g);
      const float sc = __half2float(*reinterpret_cast<const __half *>(&sc_bits));
      __half2 h = __float2half2_rn(0.0f);
      h = dot8_q4_h2(w4.x, s_x[g * 4 + 0], h2_neg1032, h);
      h = dot8_q4_h2(w4.y, s_x[g * 4 + 1], h2_neg1032, h);
      h = dot8_q4_h2(w4.z, s_x[g * 4 + 2], h2_neg1032, h);
      h = dot8_q4_h2(w4.w, s_x[g * 4 + 3], h2_neg1032, h);
      const float2 f = __half22float2(h);
      s = (f.x + f.y) * sc;
    }
    // All 32 lanes participate in warp shuffles unconditionally (vocab_limit=200058 % 4 != 0).
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    if (row_ok && g == 0) {
      if (bias_bf16 != nullptr) s += bf16_to_f32(bias_bf16[row]);
      // softcap is strictly monotone increasing, so argmax(softcap(x)) == argmax(x)!
      s += bf16_to_f32(base_bf16[size_t(b) * base_stride + row]);
      if (s > best_v) {
        best_v = s;
        best_i = row;
      }
    }
  }

  // Reduce the 4 active g==0 lanes (lanes 0, 8, 16, 24) per warp.
  #pragma unroll
  for (int off = 16; off >= 8; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_max_v[warp] = best_v;
    s_max_i[warp] = best_i;
  }
  __syncthreads();
  if (tid < 8) {
    float v = s_max_v[tid];
    int32_t idx = s_max_i[tid];
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFu, v, off);
      const int32_t oi = __shfl_xor_sync(0xFFu, idx, off);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (tid == 0) {
      part_val[size_t(b) * gridDim.x + blockIdx.x] = v;
      part_idx[size_t(b) * gridDim.x + blockIdx.x] = idx;
    }
  }
}

__global__ void draft_w4_argmax_stage2_kernel(
    const float *__restrict__ part_val,
    const int32_t *__restrict__ part_idx,
    int64_t *__restrict__ out_tokens,
    int num_parts)
{
  const int b = int(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];

  pdl_wait();
  pdl_launch_dependents();

  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int p = tid; p < num_parts; p += 256) {
    const float v = part_val[size_t(b) * num_parts + p];
    const int32_t idx = part_idx[size_t(b) * num_parts + p];
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_v[warp] = best_v;
    s_i[warp] = best_i;
  }
  __syncthreads();
  if (tid < 8) {
    float v = s_v[tid];
    int32_t idx = s_i[tid];
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFu, v, off);
      const int32_t oi = __shfl_xor_sync(0xFFu, idx, off);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (tid == 0) {
      out_tokens[b] = static_cast<int64_t>(idx);
    }
  }
}

} // namespace draft_w4
} // namespace sglang_trellis
