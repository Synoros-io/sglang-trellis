// SPDX-License-Identifier: FSL-1.1-ALv2
// Copyright 2026 Synoros
//
// SM120 (Blackwell) Tensor-Core Draft Engine for Inkling-2-Mini DSpark / MTP.
// Draft quantization is 100% lossless on target-verified outputs, so we pack
// the 3-layer MTP linears to group-32 INT4 HMMA, offer both W3-g32 (midpoint
// {-3.5..+3.5}, 202.6 MB) and W4-g32 (260.5 MB) HMMA draft lm_head kernels
// directly requantized from 5-bit b5c without materializing BF16 unembed, fuse
// the RNN input-gather + proj + gates into 1 launch, and fuse the full gamma-step
// greedy Markov walk into 1 persistent launch with L2 pinning on the 28.95 MB
// folded Markov head.
//
// All kernels target zero local/stack spills (`STACK:0`, `LOCAL:0`) on `sm_120a`.

#pragma once

#include "trellis_common.cuh"

namespace sglang_trellis {
namespace draft_engine {

// Inkling-2-Mini MTP architecture constants (from Inkling-2-Mini config.json / mtp.safetensors).
constexpr int kGroupSize = 32;
constexpr int kDraftHiddenSize = 2304;
constexpr int kDraftMarkovRank = 256;
constexpr int kDraftRnnInCols = 2 * kDraftMarkovRank + 2 * kDraftHiddenSize; // 5120 = 160 groups of 32
constexpr int kDraftRnnGroups = kDraftRnnInCols / kGroupSize;                // 160

// Per-(rg16, cc4) tile sizes (16 output rows x 128 input cols = 4 groups of 32 cols):
//   W4-g32 HMMA: 32 lanes x 8 uint32 = 256 uint32 (1,024 B exact) + 32 uint32 FP16x2 scales (128 B).
//   W3-g32 HMMA: 32 lanes x 6 uint32 = 192 uint32 (  768 B exact) + 32 uint32 FP16x2 scales (128 B).
constexpr int kW4HmmaWordsPerBlock = 256;
constexpr int kW4HmmaScalesPerBlock = 32;
constexpr int kW3HmmaWordsPerBlock = 192;
constexpr int kW3HmmaScalesPerBlock = 32;

// 5-bit b5c tile layout constants (matching b5c_kernels.cuh) for direct b5c -> W3/W4 requantization.
constexpr int kB5cWordsPerBlock = 320;
constexpr int kB5cScalesPerBlock = 32;

// Optimal Gaussian clip factor for 3-bit symmetric midpoint {-3.5..+3.5} measured on
// real Inkling-2-Mini lm_head (reduces weight rel-L2 from 19.68% -> 17.96%).
constexpr float kDefaultW3ClipRatio = 0.85f;

// FP16 nibble unpack constants for K=256 / RNN scalar-FP16 paths (exact integers in [-8..7]).
constexpr uint32_t kFp16Bias1024Pair = 0x64006400u; // half2(1024.0, 1024.0): ULP == 1.0
constexpr uint32_t kNibblePairMask = 0x000F000Fu;

// ---------------------------------------------------------------------------
// 1. SM120 Register-Direct BF16 Dual-Half Unpack & HMMA Helpers
// ---------------------------------------------------------------------------

// Round FP32 -> BF16 -> FP32 so fused RNN gate arithmetic matches eager BF16 torch ops bit-for-bit.
__device__ __forceinline__ float bf16_round_f32(float x) {
  return bf16_to_f32(f32_to_bf16(x));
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

// Unpack 8 nibbles in `w` (interleaved even/odd pair order) into 4 exact [-8..7] FP16x2 pairs and dot.
__device__ __forceinline__ __half2 dot8_q4_h2(
    uint32_t w,
    uint4 x_pair4,
    __half2 h2_neg1032,
    __half2 acc)
{
  const uint32_t p0 = lop3_and_or(w, kNibblePairMask, kFp16Bias1024Pair);
  const uint32_t p1 = lop3_and_or(w >> 4, kNibblePairMask, kFp16Bias1024Pair);
  const uint32_t p2 = lop3_and_or(w >> 8, kNibblePairMask, kFp16Bias1024Pair);
  const uint32_t p3 = lop3_and_or(w >> 12, kNibblePairMask, kFp16Bias1024Pair);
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float4 &d, uint4 a, uint32_t b0, uint32_t b1)
{
  mma_m16n8k16_bf16_portable(d.x, d.y, d.z, d.w, a.x, a.y, a.z, a.w, b0, b1);
}
#endif

// Sign-magnitude INT8 -> exact BF16 pairs. PRMT's sign-replication mode
// expands two sign bits into the high bytes; the low 7 bits fit exactly
// above the BF16 bias of 128. Subtract the same signed bias to get +/-q.
template<int SHIFT>
__device__ __forceinline__ uint32_t w8_pair(uint32_t q) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t bytes, result;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(bytes) : "r"(q), "n"(0x9180 + SHIFT * 0x1111));
  uint32_t a = lop3_and_or(bytes, 0x807f807fu, 0x43004300u);
  uint32_t b = lop3_and_or(bytes, 0x80008000u, 0x43004300u);
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
  return result;
#else
  const uint32_t p = q >> (SHIFT * 8);
  const int x = (p & 128) ? -int(p & 127) : int(p & 127);
  const int y = (p & 32768) ? -int((p >> 8) & 127) : int((p >> 8) & 127);
  return uint32_t(f32_to_bf16(float(x))) | (uint32_t(f32_to_bf16(float(y))) << 16);
#endif
}

// One CTA computes 16 output rows for up to eight draft tokens. Each
// warp consumes disjoint K16s, 256 bytes of codes + 32 bytes of scales.
__global__ __launch_bounds__(256) void draft_w8_hmma_linear_kernel(
    const uint2 *__restrict__ words, const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ x, const uint16_t *__restrict__ bias,
    uint16_t *__restrict__ out, int B, int rows, int cols) {
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int r = lane / 4, t = lane % 4, rg = blockIdx.x;
  const int groups = cols / 16;
  const uint2 *u = reinterpret_cast<const uint2 *>(x) + (r < B ? r : 0) * (cols / 4);
  float4 sum = {};
  pdl_wait();
  pdl_launch_dependents();
  #pragma unroll 4
  for (int g = warp; g < groups; g += 8) {
    const int tile = rg * groups + g;
    uint2 q = __ldg(words + tile * 32 + lane);
    uint2 v = __ldg(u + g * 4 + t);
    uint32_t sc = __ldg(scales + tile * 8 + r);
    float4 d = {};
    mma_m16n8k16_bf16_portable(d.x, d.y, d.z, d.w,
        w8_pair<0>(q.x), w8_pair<2>(q.x), w8_pair<0>(q.y), w8_pair<2>(q.y), v.x, v.y);
    float2 s = __half22float2(*reinterpret_cast<const __half2 *>(&sc));
    sum.x = fmaf(d.x, s.x, sum.x);
    sum.y = fmaf(d.y, s.x, sum.y);
    sum.z = fmaf(d.z, s.y, sum.z);
    sum.w = fmaf(d.w, s.y, sum.w);
  }
  __shared__ float4 parts[8][32];
  parts[warp][lane] = sum;
  __syncthreads();
  // Flatten a lane's four accumulators as (row half, token within pair).
  if (tid < 128) {
    const int b = (tid / 4 % 4) * 2 + (tid % 2);
    const int row = rg * 16 + tid / 16 + (tid / 2 % 2) * 8;
    if (b < B) {
      float s = 0.f;
      #pragma unroll
      for (int k = 0; k < 8; ++k)
        s += reinterpret_cast<const float *>(parts[k])[tid];
      if (bias) s += bf16_to_f32(bias[row]);
      out[b * rows + row] = f32_to_bf16(s);
    }
  }
}

// Exact bf16x2(u0 - 8, u1 - 8) from a dual-half word with u0 in [3:0] and u1 in [19:16].
// Exponent 0x4300 = 128.0 has ULP = 1.0 in BF16, so subtracting 0x4308 (136.0) is bit-exact.
__device__ __forceinline__ uint32_t u4_dual_to_bf16x2(uint32_t packed_u4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint32_t raw = lop3_and_or(packed_u4, 0x000F000Fu, 0x43004300u);
  uint32_t pair;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(pair) : "r"(raw), "r"(0x43084308u));
  return pair;
#else
  const uint32_t u0 = packed_u4 & 15u;
  const uint32_t u1 = (packed_u4 >> 16) & 15u;
  const uint32_t f0 = __float_as_uint(__uint_as_float(0x4B400000u | u0) + (-12582920.0f));
  const uint32_t f1 = __float_as_uint(__uint_as_float(0x4B400000u | u1) + (-12582920.0f));
#if defined(__CUDA_ARCH__)
  return __byte_perm(f0, f1, 0x7632u);
#else
  return (f0 >> 16) | (f1 & 0xFFFF0000u);
#endif
#endif
}

// One uint32 holds all 4 dual-half nibble pairs (8 weights) for one m16n8k16 A-operand.
__device__ __forceinline__ uint4 unpack_w4_dual_a(uint32_t w) {
  uint4 a;
  a.x = u4_dual_to_bf16x2(w);
  a.y = u4_dual_to_bf16x2(w >> 4);
  a.z = u4_dual_to_bf16x2(w >> 8);
  a.w = u4_dual_to_bf16x2(w >> 12);
  return a;
}

// Exact bf16x2(u0 - 3.5, u1 - 3.5) for 3-bit midpoint weights {-3.5, -2.5, ..., +3.5}
// sitting at bit offset BO in {1, 2, 3, 4} inside each 16-bit halfword — zero shift needed!
//   BO=1: 0x4280 (64.0, ULP=0.5)   | (u<<1) = 64 + u -> minus 0x4287 (67.5) = u - 3.5
//   BO=2: 0x4200 (32.0, ULP=0.25)  | (u<<2) = 32 + u -> minus 0x420E (35.5) = u - 3.5
//   BO=3: 0x4180 (16.0, ULP=0.125) | (u<<3) = 16 + u -> minus 0x419C (19.5) = u - 3.5
//   BO=4: 0x4100 ( 8.0, ULP=0.0625)| (u<<4) =  8 + u -> minus 0x4138 (11.5) = u - 3.5
template <int BO>
__device__ __forceinline__ uint32_t u3_dual_mid_to_bf16x2(uint32_t packed) {
  static_assert(BO >= 1 && BO <= 4, "u3_dual_mid_to_bf16x2 requires BO in 1..4");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr uint32_t kMask = (BO == 1) ? 0x000E000Eu :
                             (BO == 2) ? 0x001C001Cu :
                             (BO == 3) ? 0x00380038u : 0x00700070u;
  constexpr uint32_t kBias = (BO == 1) ? 0x42804280u :
                             (BO == 2) ? 0x42004200u :
                             (BO == 3) ? 0x41804180u : 0x41004100u;
  constexpr uint32_t kSub  = (BO == 1) ? 0x42874287u :
                             (BO == 2) ? 0x420E420Eu :
                             (BO == 3) ? 0x419C419Cu : 0x41384138u;
  const uint32_t raw = lop3_and_or(packed, kMask, kBias);
  uint32_t pair;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(pair) : "r"(raw), "r"(kSub));
  return pair;
#else
  const uint32_t u0 = (packed >> BO) & 7u;
  const uint32_t u1 = (packed >> (16 + BO)) & 7u;
  return pack_bf16x2_f32(float(u0) - 3.5f, float(u1) - 3.5f);
#endif
}

// Unpack two 32-col chunks (16 dual-half 3-bit symbols = 48 bits/half = 3 uint32 words)
// into two pairs of m16n8k16 A-operands. Only 2 __byte_perm ops across 32 weights!
__device__ __forceinline__ void unpack_w3_chunk0(
    uint32_t wa, uint32_t wb, uint4 &a0, uint4 &a1)
{
  a0.x = u3_dual_mid_to_bf16x2<1>(wa << 1);  // bits 0..2   -> 1..3
  a0.y = u3_dual_mid_to_bf16x2<3>(wa);       // bits 3..5   (zero shift!)
  a0.z = u3_dual_mid_to_bf16x2<1>(wa >> 5);  // bits 6..8   -> 1..3
  a0.w = u3_dual_mid_to_bf16x2<1>(wa >> 8);  // bits 9..11  -> 1..3
  a1.x = u3_dual_mid_to_bf16x2<1>(wa >> 11); // bits 12..14 -> 1..3
  // Symbol 5 spans wa[15] + wb[0..1]; __byte_perm(wa, wb, 0x6341) puts wa[15:8] at [7:0] and wb[7:0] at [15:8].
#if defined(__CUDA_ARCH__)
  const uint32_t bp01 = __byte_perm(wa, wb, 0x6341u);
#else
  const uint32_t bp01 = ((wa >> 8) & 0x00FF00FFu) | ((wb & 0x00FF00FFu) << 8);
#endif
  a1.y = u3_dual_mid_to_bf16x2<1>(bp01 >> 6); // bp01[7..9] -> 1..3
  a1.z = u3_dual_mid_to_bf16x2<2>(wb);        // bits 2..4  (zero shift!)
  a1.w = u3_dual_mid_to_bf16x2<1>(wb >> 4);   // bits 5..7  -> 1..3
}

__device__ __forceinline__ void unpack_w3_chunk1(
    uint32_t wb, uint32_t wc, uint4 &a2, uint4 &a3)
{
  a2.x = u3_dual_mid_to_bf16x2<1>(wb >> 7);  // bits 8..10  -> 1..3
  a2.y = u3_dual_mid_to_bf16x2<1>(wb >> 10); // bits 11..13 -> 1..3
#if defined(__CUDA_ARCH__)
  const uint32_t bp12 = __byte_perm(wb, wc, 0x6341u);
#else
  const uint32_t bp12 = ((wb >> 8) & 0x00FF00FFu) | ((wc & 0x00FF00FFu) << 8);
#endif
  a2.z = u3_dual_mid_to_bf16x2<1>(bp12 >> 5); // bp12[6..8] -> 1..3
  a2.w = u3_dual_mid_to_bf16x2<1>(wc);        // bits 1..3  (zero shift!)
  a3.x = u3_dual_mid_to_bf16x2<4>(wc);        // bits 4..6  (zero shift!)
  a3.y = u3_dual_mid_to_bf16x2<1>(wc >> 6);   // bits 7..9  -> 1..3
  a3.z = u3_dual_mid_to_bf16x2<1>(wc >> 9);   // bits 10..12 -> 1..3
  a3.w = u3_dual_mid_to_bf16x2<1>(wc >> 12);  // bits 13..15 -> 1..3
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
// Shared L1-streaming HMMA inner step for one 32-col group (two m16n8k16 calls).
// Reads X directly in native BF16 from L1/L2 (zero BF16->FP16 conversion) and shares
// the already-unpacked W across all M_GROUPS * 8 draft tokens simultaneously.
template <int M_GROUPS, bool B1_ONLY = false>
__device__ __forceinline__ void hmma_1chunk_l1x(
    uint4 a0, uint4 a1,
    uint32_t sc_lane_pair, int c_sub,
    const uint16_t *__restrict__ x_bf16,
    int b_base, int B, int cols, int cc,
    float4 acc[M_GROUPS])
{
  const int lane = threadIdx.x & 31;
  const int grp = lane >> 2;
  const int tg = lane & 3;
  const uint32_t sc_u = __shfl_sync(0xFFFFFFFFu, sc_lane_pair, (grp << 2) | c_sub);
  const float2 sc = f16x2_to_f32x2(sc_u);
  const int col = cc * 32 + 2 * tg;

  if constexpr (B1_ONLY) {
    uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
    if (grp == 0) {
      const uint16_t *xrow = x_bf16 + col;
      b00 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 0));
      b01 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 8));
      b10 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 16));
      b11 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 24));
    }
    float4 t = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_bf16_m16n8k16(t, a0, b00, b01);
    mma_bf16_m16n8k16(t, a1, b10, b11);
    acc[0].x = fmaf(t.x, sc.x, acc[0].x);
    acc[0].z = fmaf(t.z, sc.y, acc[0].z);
  } else {
    #pragma unroll
    for (int mg = 0; mg < M_GROUPS; ++mg) {
      const int tok = b_base + mg * 8 + grp;
      uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
      if (tok < B) {
        const uint16_t *xrow = x_bf16 + size_t(tok) * cols + col;
        b00 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 0));
        b01 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 8));
        b10 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 16));
        b11 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 24));
      }
      float4 t = {0.0f, 0.0f, 0.0f, 0.0f};
      mma_bf16_m16n8k16(t, a0, b00, b01);
      mma_bf16_m16n8k16(t, a1, b10, b11);
      acc[mg].x = fmaf(t.x, sc.x, acc[mg].x);
      acc[mg].y = fmaf(t.y, sc.x, acc[mg].y);
      acc[mg].z = fmaf(t.z, sc.y, acc[mg].z);
      acc[mg].w = fmaf(t.w, sc.y, acc[mg].w);
    }
  }
}
#endif

// ---------------------------------------------------------------------------
// 2. On-GPU Quantizers / Packers (BF16 -> HMMA & Direct b5c -> W3/W4 HMMA)
// ---------------------------------------------------------------------------

// Pack BF16 [rows, cols] -> W4-g32 HMMA [rg16, cc4] on GPU (< 0.5 ms for all 15 draft linears).
// Optional `scale_mul` folds `1.0 / logits_mup_width_multiplier` into group scales at load time.
// Grid: (ceil(rows/16), ceil(cols/128)), Block: 128 threads (4 warps).
__global__ __launch_bounds__(128, 4) void draft_w4_pack_bf16_hmma_kernel(
    const uint16_t *__restrict__ w_bf16, // [rows, cols]
    uint32_t *__restrict__ out_words,    // [rg16, cc4, 256]
    uint32_t *__restrict__ out_scales,   // [rg16, cc4,  32]
    int rows,
    int cols,
    float scale_mul)
{
  __shared__ uint8_t s_u[16][128];   // 2,048 B: unsigned nibbles in [0..15]
  __shared__ uint16_t s_sc[16][4];   //   128 B: FP16 group scales

  const int rg = int(blockIdx.x);
  const int cc4 = int(blockIdx.y);
  const int cc4_count = ((cols >> 5) + 3) >> 2;
  const int chunks = cols >> 5;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 4 warps each quantize 4 rows x 4 chunks (16 groups per warp -> 64 groups total).
  #pragma unroll
  for (int ri = 0; ri < 4; ++ri) {
    const int r_loc = warp * 4 + ri;
    const int r_glb = rg * 16 + r_loc;
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int cc = cc4 * 4 + sub;
      float val = 0.0f;
      if (r_glb < rows && cc < chunks) {
        val = bf16_to_f32(w_bf16[size_t(r_glb) * cols + cc * 32 + lane]);
      }
      float amax = fabsf(val);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      }
      const float sc_raw = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
      const __half sc_q_h = __float2half_rn(sc_raw);
      const float sc_q = __half2float(sc_q_h);
      const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
      int q = __float2int_rn(val * inv_sc);
      if (q < -8) q = -8;
      if (q > 7) q = 7;
      s_u[r_loc][sub * 32 + lane] = static_cast<uint8_t>(q + 8);
      if (lane == 0) {
        const __half sc_out_h = __float2half_rn(sc_q * scale_mul);
        s_sc[r_loc][sub] = *reinterpret_cast<const uint16_t *>(&sc_out_h);
      }
    }
  }
  __syncthreads();

  if (tid < 32) {
    const int grp = tid >> 2;
    const int tg = tid & 3;
    const int r_lo = grp;
    const int r_hi = grp + 8;

    uint32_t *w_blk = out_words + (size_t(rg) * cc4_count + cc4) * kW4HmmaWordsPerBlock;
    uint32_t *s_blk = out_scales + (size_t(rg) * cc4_count + cc4) * kW4HmmaScalesPerBlock;

    s_blk[tid] = uint32_t(s_sc[r_lo][tg]) | (uint32_t(s_sc[r_hi][tg]) << 16);

    uint32_t words8[8];
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int k_base = sub * 32 + kh * 16 + 2 * tg;
        uint32_t w = 0u;
        const uint32_t e0 = s_u[r_lo][k_base + 0], o0 = s_u[r_lo][k_base + 1];
        const uint32_t e1 = s_u[r_hi][k_base + 0], o1 = s_u[r_hi][k_base + 1];
        const uint32_t e2 = s_u[r_lo][k_base + 8], o2 = s_u[r_lo][k_base + 9];
        const uint32_t e3 = s_u[r_hi][k_base + 8], o3 = s_u[r_hi][k_base + 9];
        w = (e0) | (e1 << 4) | (e2 << 8) | (e3 << 12) |
            (o0 << 16) | (o1 << 20) | (o2 << 24) | (o3 << 28);
        words8[sub * 2 + kh] = w;
      }
    }
    reinterpret_cast<uint4 *>(w_blk)[tid] = make_uint4(words8[0], words8[1], words8[2], words8[3]);
    reinterpret_cast<uint4 *>(w_blk + 128)[tid] = make_uint4(words8[4], words8[5], words8[6], words8[7]);
  }
}

// Pack BF16 [rows, cols] -> W3-g32 midpoint {-3.5..+3.5} HMMA [rg16, cc4] on GPU.
// Grid: (ceil(rows/16), ceil(cols/128)), Block: 128 threads (4 warps).
__global__ __launch_bounds__(128, 4) void draft_w3_pack_bf16_hmma_kernel(
    const uint16_t *__restrict__ w_bf16, // [rows, cols]
    uint32_t *__restrict__ out_words,    // [rg16, cc4, 192]
    uint32_t *__restrict__ out_scales,   // [rg16, cc4,  32]
    int rows,
    int cols,
    float clip_ratio,
    float scale_mul)
{
  __shared__ uint8_t s_u[16][128];   // 2,048 B: unsigned 3-bit symbols in [0..7]
  __shared__ uint16_t s_sc[16][4];   //   128 B: FP16 group scales

  const int rg = int(blockIdx.x);
  const int cc4 = int(blockIdx.y);
  const int cc4_count = ((cols >> 5) + 3) >> 2;
  const int chunks = cols >> 5;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  #pragma unroll
  for (int ri = 0; ri < 4; ++ri) {
    const int r_loc = warp * 4 + ri;
    const int r_glb = rg * 16 + r_loc;
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int cc = cc4 * 4 + sub;
      float val = 0.0f;
      if (r_glb < rows && cc < chunks) {
        val = bf16_to_f32(w_bf16[size_t(r_glb) * cols + cc * 32 + lane]);
      }
      float amax = fabsf(val);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      }
      const float sc_raw = (amax > 0.0f) ? (amax * clip_ratio / 3.5f) : 0.0f;
      const __half sc_q_h = __float2half_rn(sc_raw);
      const float sc_q = __half2float(sc_q_h);
      const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
      // Midpoint levels: q in {-3.5, -2.5, ..., +3.5} -> u = round(val/sc + 3.5) clamped to [0..7].
      int u = __float2int_rn(val * inv_sc + 3.5f);
      if (u < 0) u = 0;
      if (u > 7) u = 7;
      s_u[r_loc][sub * 32 + lane] = static_cast<uint8_t>(u);
      if (lane == 0) {
        const __half sc_out_h = __float2half_rn(sc_q * scale_mul);
        s_sc[r_loc][sub] = *reinterpret_cast<const uint16_t *>(&sc_out_h);
      }
    }
  }
  __syncthreads();

  if (tid < 32) {
    const int grp = tid >> 2;
    const int tg = tid & 3;
    const int r_lo = grp;
    const int r_hi = grp + 8;

    uint32_t *w_blk = out_words + (size_t(rg) * cc4_count + cc4) * kW3HmmaWordsPerBlock;
    uint32_t *s_blk = out_scales + (size_t(rg) * cc4_count + cc4) * kW3HmmaScalesPerBlock;

    s_blk[tid] = uint32_t(s_sc[r_lo][tg]) | (uint32_t(s_sc[r_hi][tg]) << 16);

    uint32_t w[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    int bitpos = 0;
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int k_base = sub * 32 + kh * 16 + 2 * tg;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int rr = (p & 1) ? r_hi : r_lo;
          const int kk = k_base + ((p >> 1) * 8);
          const uint32_t u_ev = static_cast<uint32_t>(s_u[rr][kk + 0]) & 7u;
          const uint32_t u_od = static_cast<uint32_t>(s_u[rr][kk + 1]) & 7u;
          const int wi = bitpos >> 4;
          const int bo = bitpos & 15;
          w[wi] |= ((u_ev << bo) & 0xFFFFu) | (((u_od << bo) & 0xFFFFu) << 16);
          if (bo + 3 > 16) {
            const int sh = 16 - bo;
            w[wi + 1] |= (u_ev >> sh) | ((u_od >> sh) << 16);
          }
          bitpos += 3;
        }
      }
    }
    reinterpret_cast<uint4 *>(w_blk)[tid] = make_uint4(w[0], w[1], w[2], w[3]);
    reinterpret_cast<uint2 *>(w_blk + 128)[tid] = make_uint2(w[4], w[5]);
  }
}

// Helper: extract 16 dual-half 5-bit unsigned pairs (sub=0..1, kh=0..1, p=0..3) from 5 b5c words.
__device__ __forceinline__ void extract_b5c_2chunks_u5(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    uint32_t out_pairs[16])
{
  const uint32_t bp01 = __byte_perm(w0, w1, 0x6341u);
  const uint32_t bp12 = __byte_perm(w1, w2, 0x6341u);
  const uint32_t bp23 = __byte_perm(w2, w3, 0x6341u);
  const uint32_t bp34 = __byte_perm(w3, w4, 0x6341u);
  out_pairs[0]  = w0 & 0x001F001Fu;
  out_pairs[1]  = (w0 >> 5) & 0x001F001Fu;
  out_pairs[2]  = (w0 >> 10) & 0x001F001Fu;
  out_pairs[3]  = (bp01 >> 7) & 0x001F001Fu;
  out_pairs[4]  = (w1 >> 4) & 0x001F001Fu;
  out_pairs[5]  = (w1 >> 9) & 0x001F001Fu;
  out_pairs[6]  = (bp12 >> 6) & 0x001F001Fu;
  out_pairs[7]  = (w2 >> 3) & 0x001F001Fu;
  out_pairs[8]  = (w2 >> 8) & 0x001F001Fu;
  out_pairs[9]  = (bp23 >> 5) & 0x001F001Fu;
  out_pairs[10] = (w3 >> 2) & 0x001F001Fu;
  out_pairs[11] = (w3 >> 7) & 0x001F001Fu;
  out_pairs[12] = (bp34 >> 4) & 0x001F001Fu;
  out_pairs[13] = (w4 >> 1) & 0x001F001Fu;
  out_pairs[14] = (w4 >> 6) & 0x001F001Fu;
  out_pairs[15] = (w4 >> 11) & 0x001F001Fu;
}

// Direct 5-bit b5c [rg16, cc4] -> W4-g32 or W3-g32 HMMA [rg16, cc4] requantizer on GPU!
// ZERO BF16 lm_head allocation, ZERO SMEM: within each b5c tile, the 4 lanes sharing `grp`
// (tg = 0..3) hold all 32 elements of row r_lo (and all 32 of r_hi) for every group, so two
// intra-group warp shuffles (^1, ^2) find the exact group-32 max in registers.
// Grid: (rg16_count, cc4_count), Block: 32 threads (1 warp).
template <bool IS_W3>
__global__ __launch_bounds__(32, 16) void draft_pack_from_b5c_hmma_kernel(
    const uint32_t *__restrict__ b5c_words,  // [rg16, cc4, 320]
    const uint32_t *__restrict__ b5c_scales, // [rg16, cc4,  32]
    uint32_t *__restrict__ out_words,        // [rg16, cc4, 192 or 256]
    uint32_t *__restrict__ out_scales,       // [rg16, cc4,  32]
    int cc4_count,
    float clip_ratio,
    float scale_mul)
{
  const int rg = int(blockIdx.x);
  const int cc4 = int(blockIdx.y);
  const int lane = threadIdx.x;
  const int grp = lane >> 2;
  const int tg = lane & 3;
  const size_t blk_idx = size_t(rg) * cc4_count + cc4;

  const uint32_t *wb = b5c_words + blk_idx * kB5cWordsPerBlock;
  const uint4 w01 = reinterpret_cast<const uint4 *>(wb)[lane];
  const uint4 w23 = reinterpret_cast<const uint4 *>(wb + 128)[lane];
  const uint2 w4p = reinterpret_cast<const uint2 *>(wb + 256)[lane];
  const uint32_t sc_b5c_lane = b5c_scales[blk_idx * kB5cScalesPerBlock + lane];

  uint32_t pairs[32];
  extract_b5c_2chunks_u5(w01.x, w01.y, w01.z, w01.w, w4p.x, pairs + 0);
  extract_b5c_2chunks_u5(w23.x, w23.y, w23.z, w23.w, w4p.y, pairs + 16);

  uint32_t new_sc_out = 0u;
  uint32_t w4_out[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  uint32_t w3_out[6] = {0u, 0u, 0u, 0u, 0u, 0u};
  int bitpos3 = 0;

  #pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    // Find exact group-32 max |q5| for r_lo (even p: 0,2,4,6) and r_hi (odd p: 1,3,5,7).
    int max_lo = 0;
    int max_hi = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t pr = pairs[sub * 8 + i];
      const int q_ev = int(pr & 31u) - 16;
      const int q_od = int((pr >> 16) & 31u) - 16;
      const int m = max(abs(q_ev), abs(q_od));
      if (i & 1) max_hi = max(max_hi, m);
      else       max_lo = max(max_lo, m);
    }
    max_lo = max(max_lo, __shfl_xor_sync(0xFFFFFFFFu, max_lo, 1));
    max_lo = max(max_lo, __shfl_xor_sync(0xFFFFFFFFu, max_lo, 2));
    max_hi = max(max_hi, __shfl_xor_sync(0xFFFFFFFFu, max_hi, 1));
    max_hi = max(max_hi, __shfl_xor_sync(0xFFFFFFFFu, max_hi, 2));

    const uint32_t sc5_u = __shfl_sync(0xFFFFFFFFu, sc_b5c_lane, (grp << 2) | sub);
    const float2 sc5 = f16x2_to_f32x2(sc5_u);

    constexpr float kMaxLevel = IS_W3 ? 3.5f : 7.0f;
    const float qscale_lo = (max_lo > 0) ? (float(max_lo) * clip_ratio / kMaxLevel) : 0.0f;
    const float qscale_hi = (max_hi > 0) ? (float(max_hi) * clip_ratio / kMaxLevel) : 0.0f;
    const float inv_lo = (qscale_lo > 0.0f) ? (1.0f / qscale_lo) : 0.0f;
    const float inv_hi = (qscale_hi > 0.0f) ? (1.0f / qscale_hi) : 0.0f;

    if (tg == sub) {
      const __half slo_h = __float2half_rn(sc5.x * qscale_lo * scale_mul);
      const __half shi_h = __float2half_rn(sc5.y * qscale_hi * scale_mul);
      new_sc_out = uint32_t(*reinterpret_cast<const uint16_t *>(&slo_h)) |
                   (uint32_t(*reinterpret_cast<const uint16_t *>(&shi_h)) << 16);
    }

    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      uint32_t w4_word = 0u;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t pr = pairs[sub * 8 + kh * 4 + p];
        const float q_ev = float(int(pr & 31u) - 16);
        const float q_od = float(int((pr >> 16) & 31u) - 16);
        const float inv = (p & 1) ? inv_hi : inv_lo;
        if constexpr (IS_W3) {
          int u_ev = __float2int_rn(q_ev * inv + 3.5f);
          int u_od = __float2int_rn(q_od * inv + 3.5f);
          u_ev = max(0, min(7, u_ev));
          u_od = max(0, min(7, u_od));
          const int wi = bitpos3 >> 4;
          const int bo = bitpos3 & 15;
          w3_out[wi] |= ((uint32_t(u_ev) << bo) & 0xFFFFu) | (((uint32_t(u_od) << bo) & 0xFFFFu) << 16);
          if (bo + 3 > 16) {
            const int sh = 16 - bo;
            w3_out[wi + 1] |= (uint32_t(u_ev) >> sh) | ((uint32_t(u_od) >> sh) << 16);
          }
          bitpos3 += 3;
        } else {
          int q4_ev = __float2int_rn(q_ev * inv);
          int q4_od = __float2int_rn(q_od * inv);
          q4_ev = max(-8, min(7, q4_ev));
          q4_od = max(-8, min(7, q4_od));
          const uint32_t u_ev = static_cast<uint32_t>(q4_ev + 8) & 15u;
          const uint32_t u_od = static_cast<uint32_t>(q4_od + 8) & 15u;
          w4_word |= (u_ev << (4 * p)) | (u_od << (16 + 4 * p));
        }
      }
      if constexpr (!IS_W3) {
        w4_out[sub * 2 + kh] = w4_word;
      }
    }
  }

  out_scales[blk_idx * kW4HmmaScalesPerBlock + lane] = new_sc_out;
  if constexpr (IS_W3) {
    uint32_t *dst = out_words + blk_idx * kW3HmmaWordsPerBlock;
    reinterpret_cast<uint4 *>(dst)[lane] = make_uint4(w3_out[0], w3_out[1], w3_out[2], w3_out[3]);
    reinterpret_cast<uint2 *>(dst + 128)[lane] = make_uint2(w3_out[4], w3_out[5]);
  } else {
    uint32_t *dst = out_words + blk_idx * kW4HmmaWordsPerBlock;
    reinterpret_cast<uint4 *>(dst)[lane] = make_uint4(w4_out[0], w4_out[1], w4_out[2], w4_out[3]);
    reinterpret_cast<uint4 *>(dst + 128)[lane] = make_uint4(w4_out[4], w4_out[5], w4_out[6], w4_out[7]);
  }
}

// ---------------------------------------------------------------------------
// 3. HMMA Tensor-Core Low-M W4-g32 Linear & Draft lm_head (`B <= 16`)
// ---------------------------------------------------------------------------
// Replaces scalar draft_w4_lowm_kernel for all 15 MTP linears and W4 draft lm_head:
// 1x weight read + 1x unpack shared across all B <= 8 (M_GROUPS=1) or B <= 16 (M_GROUPS=2)
// draft tokens via native mma_bf16_m16n8k16, with L2::evict_first by default so draft
// never evicts the target model's L2-pinned looped core.
template <int M_GROUPS, int K_WARPS, bool L2_LAST, bool HAS_BIAS, bool B1_ONLY = false>
__global__ __launch_bounds__(K_WARPS * 32, (M_GROUPS > 1 ? (K_WARPS > 3 ? 2 : 4) : (K_WARPS >= 6 ? 4 : 8)))
void draft_w4_hmma_linear_kernel(
    const uint32_t *__restrict__ words,     // [rg16, cc4, 256]
    const uint32_t *__restrict__ scales,    // [rg16, cc4,  32]
    const uint16_t *__restrict__ x_bf16,    // [B, cols]
    const uint16_t *__restrict__ bias_bf16, // [rows] (nullable)
    uint16_t *__restrict__ out_bf16,        // [B, out_stride] (nullable if out_f32 != null)
    float *__restrict__ out_f32,            // [B, out_stride] (nullable)
    int B,
    int rows,
    int cols,
    int out_stride,
    float logit_scale,
    int vocab_mask_from)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int rg = int(blockIdx.x);
  const int mt = int(blockIdx.y);
  const int m0 = mt * (M_GROUPS * 8);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int chunks = cols >> 5;
  const int cc4_count = (chunks + 3) >> 2;
  const uint32_t *w_rg = words + size_t(rg) * cc4_count * kW4HmmaWordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * cc4_count * kW4HmmaScalesPerBlock;

  // Preload first tile before pdl_wait so memory latency overlaps with predecessor tail.
  int c4 = warp;
  uint4 w01 = {}, w23 = {};
  uint32_t sc_p = 0u;
  if (c4 < cc4_count) {
    const uint32_t *wb = w_rg + size_t(c4) * kW4HmmaWordsPerBlock;
    w01 = ld_w_v4<L2_LAST>(wb + lane * 4);
    w23 = ld_w_v4<L2_LAST>(wb + 128 + lane * 4);
    sc_p = ld_w_u32<L2_LAST>(s_rg + size_t(c4) * kW4HmmaScalesPerBlock + lane);
  }

  pdl_wait();
  pdl_launch_dependents();

  float4 acc[M_GROUPS];
  #pragma unroll
  for (int mg = 0; mg < M_GROUPS; ++mg) acc[mg] = {0.0f, 0.0f, 0.0f, 0.0f};

  #pragma unroll 1
  for (; c4 < cc4_count; c4 += K_WARPS) {
    const int nc4 = c4 + K_WARPS;
    uint4 nw01 = {}, nw23 = {};
    uint32_t nsc_p = 0u;
    if (nc4 < cc4_count) {
      const uint32_t *nwb = w_rg + size_t(nc4) * kW4HmmaWordsPerBlock;
      nw01 = ld_w_v4<L2_LAST>(nwb + lane * 4);
      nw23 = ld_w_v4<L2_LAST>(nwb + 128 + lane * 4);
      nsc_p = ld_w_u32<L2_LAST>(s_rg + size_t(nc4) * kW4HmmaScalesPerBlock + lane);
    }

    const int c_base = c4 * 4;
    hmma_1chunk_l1x<M_GROUPS, B1_ONLY>(
        unpack_w4_dual_a(w01.x), unpack_w4_dual_a(w01.y), sc_p, 0,
        x_bf16, m0, B, cols, c_base + 0, acc);
    if (c_base + 1 < chunks) {
      hmma_1chunk_l1x<M_GROUPS, B1_ONLY>(
          unpack_w4_dual_a(w01.z), unpack_w4_dual_a(w01.w), sc_p, 1,
          x_bf16, m0, B, cols, c_base + 1, acc);
    }
    if (c_base + 2 < chunks) {
      hmma_1chunk_l1x<M_GROUPS, B1_ONLY>(
          unpack_w4_dual_a(w23.x), unpack_w4_dual_a(w23.y), sc_p, 2,
          x_bf16, m0, B, cols, c_base + 2, acc);
    }
    if (c_base + 3 < chunks) {
      hmma_1chunk_l1x<M_GROUPS, B1_ONLY>(
          unpack_w4_dual_a(w23.z), unpack_w4_dual_a(w23.w), sc_p, 3,
          x_bf16, m0, B, cols, c_base + 3, acc);
    }
    w01 = nw01; w23 = nw23; sc_p = nsc_p;
  }

  const int grp = lane >> 2;
  const int tg = lane & 3;
  if constexpr (B1_ONLY) {
    __shared__ float s_red1[K_WARPS][16];
    if (tg == 0) {
      s_red1[warp][grp]     = acc[0].x;
      s_red1[warp][grp + 8] = acc[0].z;
    }
    __syncthreads();
    if (tid < 16) {
      const int gr = rg * 16 + tid;
      if (gr < rows) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < K_WARPS; ++w) s += s_red1[w][tid];
        if constexpr (HAS_BIAS) {
          if (bias_bf16 != nullptr) s += bf16_to_f32(bias_bf16[gr]);
        }
        s *= logit_scale;
        if (vocab_mask_from > 0 && gr >= vocab_mask_from) s = -INFINITY;
        if (out_f32) out_f32[gr] = s;
        else         out_bf16[gr] = f32_to_bf16(s);
      }
    }
  } else {
    __shared__ float s_red[K_WARPS][M_GROUPS * 8][16];
    #pragma unroll
    for (int mg = 0; mg < M_GROUPS; ++mg) {
      const int t0 = mg * 8 + 2 * tg;
      s_red[warp][t0][grp]         = acc[mg].x;
      s_red[warp][t0 + 1][grp]     = acc[mg].y;
      s_red[warp][t0][grp + 8]     = acc[mg].z;
      s_red[warp][t0 + 1][grp + 8] = acc[mg].w;
    }
    __syncthreads();

    constexpr int kTileM = M_GROUPS * 8;
    const int left_m = (B - m0 < kTileM) ? (B - m0) : kTileM;
    const int total_elems = left_m * 16;
    for (int idx = tid; idx < total_elems; idx += K_WARPS * 32) {
      const int tok_local = idx >> 4;
      const int r_local = idx & 15;
      const int gr = rg * 16 + r_local;
      if (gr >= rows) continue;
      float s = 0.0f;
      #pragma unroll
      for (int w = 0; w < K_WARPS; ++w) s += s_red[w][tok_local][r_local];
      if constexpr (HAS_BIAS) {
        if (bias_bf16 != nullptr) s += bf16_to_f32(bias_bf16[gr]);
      }
      s *= logit_scale;
      if (vocab_mask_from > 0 && gr >= vocab_mask_from) s = -INFINITY;
      const int gm = m0 + tok_local;
      if (out_f32) out_f32[size_t(gm) * out_stride + gr] = s;
      else         out_bf16[size_t(gm) * out_stride + gr] = f32_to_bf16(s);
    }
  }
#endif
}

// Specialized K=2304 (chunks=72, cc4=18 exact) W4-g32 HMMA draft lm_head kernel.
// Eliminates all chunk bounds branches inside the K loop.
template <int M_GROUPS, int K_WARPS>
__global__ __launch_bounds__(K_WARPS * 32, (M_GROUPS > 1 ? (K_WARPS > 3 ? 2 : 4) : (K_WARPS >= 6 ? 4 : 8)))
void draft_w4_lmhead_k2304_kernel(
    const uint32_t *__restrict__ words,  // [rg16, 18, 256]
    const uint32_t *__restrict__ scales, // [rg16, 18,  32]
    const uint16_t *__restrict__ x_bf16, // [B, 2304]
    uint16_t *__restrict__ out_bf16,     // [B, out_stride]
    int B,
    int rows,
    int out_stride,
    float logit_scale)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int kCols = 2304;
  constexpr int kCc4Count = 18; // 2304 / 128 == 18 exact!
  const int rg = int(blockIdx.x);
  const int mt = int(blockIdx.y);
  const int m0 = mt * (M_GROUPS * 8);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t *w_rg = words + size_t(rg) * kCc4Count * kW4HmmaWordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * kCc4Count * kW4HmmaScalesPerBlock;

  int c4 = warp;
  uint4 w01 = {}, w23 = {};
  uint32_t sc_p = 0u;
  if (c4 < kCc4Count) {
    const uint32_t *wb = w_rg + size_t(c4) * kW4HmmaWordsPerBlock;
    w01 = ld_w_v4<false>(wb + lane * 4);
    w23 = ld_w_v4<false>(wb + 128 + lane * 4);
    sc_p = ld_w_u32<false>(s_rg + size_t(c4) * kW4HmmaScalesPerBlock + lane);
  }

  pdl_wait();
  pdl_launch_dependents();

  float4 acc[M_GROUPS];
  #pragma unroll
  for (int mg = 0; mg < M_GROUPS; ++mg) acc[mg] = {0.0f, 0.0f, 0.0f, 0.0f};

  #pragma unroll 1
  for (; c4 < kCc4Count; c4 += K_WARPS) {
    const int nc4 = c4 + K_WARPS;
    uint4 nw01 = {}, nw23 = {};
    uint32_t nsc_p = 0u;
    if (nc4 < kCc4Count) {
      const uint32_t *nwb = w_rg + size_t(nc4) * kW4HmmaWordsPerBlock;
      nw01 = ld_w_v4<false>(nwb + lane * 4);
      nw23 = ld_w_v4<false>(nwb + 128 + lane * 4);
      nsc_p = ld_w_u32<false>(s_rg + size_t(nc4) * kW4HmmaScalesPerBlock + lane);
    }
    const int c_base = c4 * 4;
    hmma_1chunk_l1x<M_GROUPS, false>(
        unpack_w4_dual_a(w01.x), unpack_w4_dual_a(w01.y), sc_p, 0,
        x_bf16, m0, B, kCols, c_base + 0, acc);
    hmma_1chunk_l1x<M_GROUPS, false>(
        unpack_w4_dual_a(w01.z), unpack_w4_dual_a(w01.w), sc_p, 1,
        x_bf16, m0, B, kCols, c_base + 1, acc);
    hmma_1chunk_l1x<M_GROUPS, false>(
        unpack_w4_dual_a(w23.x), unpack_w4_dual_a(w23.y), sc_p, 2,
        x_bf16, m0, B, kCols, c_base + 2, acc);
    hmma_1chunk_l1x<M_GROUPS, false>(
        unpack_w4_dual_a(w23.z), unpack_w4_dual_a(w23.w), sc_p, 3,
        x_bf16, m0, B, kCols, c_base + 3, acc);
    w01 = nw01; w23 = nw23; sc_p = nsc_p;
  }

  __shared__ float s_red[K_WARPS][M_GROUPS * 8][16];
  const int grp = lane >> 2;
  const int tg = lane & 3;
  #pragma unroll
  for (int mg = 0; mg < M_GROUPS; ++mg) {
    const int t0 = mg * 8 + 2 * tg;
    s_red[warp][t0][grp]         = acc[mg].x;
    s_red[warp][t0 + 1][grp]     = acc[mg].y;
    s_red[warp][t0][grp + 8]     = acc[mg].z;
    s_red[warp][t0 + 1][grp + 8] = acc[mg].w;
  }
  __syncthreads();

  constexpr int kTileM = M_GROUPS * 8;
  const int left_m = (B - m0 < kTileM) ? (B - m0) : kTileM;
  const int total_elems = left_m * 16;
  for (int idx = tid; idx < total_elems; idx += K_WARPS * 32) {
    const int tok_local = idx >> 4;
    const int r_local = idx & 15;
    const int gr = rg * 16 + r_local;
    if (gr >= rows) continue;
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < K_WARPS; ++w) s += s_red[w][tok_local][r_local];
    out_bf16[size_t(m0 + tok_local) * out_stride + gr] = f32_to_bf16(s * logit_scale);
  }
#endif
}

// ---------------------------------------------------------------------------
// 4. Super-Fast W3-g32 HMMA Draft lm_head (`[201024, 2304]`, 202.6 MB -> ~141 us!)
// ---------------------------------------------------------------------------
// 896 B per (rg16, cc4) block = 36.4% less GDDR7 traffic than 5-bit b5c (1,408 B).
// Uses symmetric midpoint {-3.5, -2.5, -1.5, -0.5, +0.5, +1.5, +2.5, +3.5} for
// 21% lower quantization error than integer 3-bit, with zero-shift BO=1..4 BF16 unpack.
template <int M_GROUPS, int K_WARPS>
__global__ __launch_bounds__(K_WARPS * 32, (M_GROUPS > 1 ? (K_WARPS > 3 ? 2 : 4) : (K_WARPS >= 6 ? 4 : 8)))
void draft_w3_lmhead_k2304_kernel(
    const uint32_t *__restrict__ words,  // [rg16, 18, 192]
    const uint32_t *__restrict__ scales, // [rg16, 18,  32]
    const uint16_t *__restrict__ x_bf16, // [B, 2304]
    uint16_t *__restrict__ out_bf16,     // [B, out_stride]
    int B,
    int rows,
    int out_stride,
    float logit_scale)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int kCols = 2304;
  constexpr int kCc4Count = 18;
  const int rg = int(blockIdx.x);
  const int mt = int(blockIdx.y);
  const int m0 = mt * (M_GROUPS * 8);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t *w_rg = words + size_t(rg) * kCc4Count * kW3HmmaWordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * kCc4Count * kW3HmmaScalesPerBlock;

  int c4 = warp;
  uint4 w0123 = {};
  uint2 w45 = {};
  uint32_t sc_p = 0u;
  if (c4 < kCc4Count) {
    const uint32_t *wb = w_rg + size_t(c4) * kW3HmmaWordsPerBlock;
    w0123 = ld_w_v4<false>(wb + lane * 4);
    w45 = ld_w_v2<false>(wb + 128 + lane * 2);
    sc_p = ld_w_u32<false>(s_rg + size_t(c4) * kW3HmmaScalesPerBlock + lane);
  }

  pdl_wait();
  pdl_launch_dependents();

  float4 acc[M_GROUPS];
  #pragma unroll
  for (int mg = 0; mg < M_GROUPS; ++mg) acc[mg] = {0.0f, 0.0f, 0.0f, 0.0f};

  #pragma unroll 1
  for (; c4 < kCc4Count; c4 += K_WARPS) {
    const int nc4 = c4 + K_WARPS;
    uint4 nw0123 = {};
    uint2 nw45 = {};
    uint32_t nsc_p = 0u;
    if (nc4 < kCc4Count) {
      const uint32_t *nwb = w_rg + size_t(nc4) * kW3HmmaWordsPerBlock;
      nw0123 = ld_w_v4<false>(nwb + lane * 4);
      nw45 = ld_w_v2<false>(nwb + 128 + lane * 2);
      nsc_p = ld_w_u32<false>(s_rg + size_t(nc4) * kW3HmmaScalesPerBlock + lane);
    }

    const int c_base = c4 * 4;
    uint4 a0, a1;
    unpack_w3_chunk0(w0123.x, w0123.y, a0, a1);
    hmma_1chunk_l1x<M_GROUPS, false>(a0, a1, sc_p, 0, x_bf16, m0, B, kCols, c_base + 0, acc);
    unpack_w3_chunk1(w0123.y, w0123.z, a0, a1);
    hmma_1chunk_l1x<M_GROUPS, false>(a0, a1, sc_p, 1, x_bf16, m0, B, kCols, c_base + 1, acc);
    unpack_w3_chunk0(w0123.w, w45.x, a0, a1);
    hmma_1chunk_l1x<M_GROUPS, false>(a0, a1, sc_p, 2, x_bf16, m0, B, kCols, c_base + 2, acc);
    unpack_w3_chunk1(w45.x, w45.y, a0, a1);
    hmma_1chunk_l1x<M_GROUPS, false>(a0, a1, sc_p, 3, x_bf16, m0, B, kCols, c_base + 3, acc);

    w0123 = nw0123; w45 = nw45; sc_p = nsc_p;
  }

  __shared__ float s_red[K_WARPS][M_GROUPS * 8][16];
  const int grp = lane >> 2;
  const int tg = lane & 3;
  #pragma unroll
  for (int mg = 0; mg < M_GROUPS; ++mg) {
    const int t0 = mg * 8 + 2 * tg;
    s_red[warp][t0][grp]         = acc[mg].x;
    s_red[warp][t0 + 1][grp]     = acc[mg].y;
    s_red[warp][t0][grp + 8]     = acc[mg].z;
    s_red[warp][t0 + 1][grp + 8] = acc[mg].w;
  }
  __syncthreads();

  constexpr int kTileM = M_GROUPS * 8;
  const int left_m = (B - m0 < kTileM) ? (B - m0) : kTileM;
  const int total_elems = left_m * 16;
  for (int idx = tid; idx < total_elems; idx += K_WARPS * 32) {
    const int tok_local = idx >> 4;
    const int r_local = idx & 15;
    const int gr = rg * 16 + r_local;
    if (gr >= rows) continue;
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < K_WARPS; ++w) s += s_red[w][tok_local][r_local];
    out_bf16[size_t(m0 + tok_local) * out_stride + gr] = f32_to_bf16(s * logit_scale);
  }
#endif
}

// Generic W3-g32 HMMA low-M linear (for arbitrary cols % 32 == 0, e.g. optional W3 draft MLP).
template <int M_GROUPS, int K_WARPS, bool L2_LAST, bool HAS_BIAS>
__global__ __launch_bounds__(K_WARPS * 32, (M_GROUPS > 1 ? (K_WARPS > 3 ? 2 : 4) : (K_WARPS >= 6 ? 4 : 8)))
void draft_w3_hmma_linear_kernel(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ bias_bf16,
    uint16_t *__restrict__ out_bf16,
    int B,
    int rows,
    int cols,
    int out_stride)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int rg = int(blockIdx.x);
  const int mt = int(blockIdx.y);
  const int m0 = mt * (M_GROUPS * 8);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int chunks = cols >> 5;
  const int cc4_count = (chunks + 3) >> 2;
  const uint32_t *w_rg = words + size_t(rg) * cc4_count * kW3HmmaWordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * cc4_count * kW3HmmaScalesPerBlock;

  int c4 = warp;
  uint4 w0123 = {};
  uint2 w45 = {};
  uint32_t sc_p = 0u;
  if (c4 < cc4_count) {
    const uint32_t *wb = w_rg + size_t(c4) * kW3HmmaWordsPerBlock;
    w0123 = ld_w_v4<L2_LAST>(wb + lane * 4);
    w45 = ld_w_v2<L2_LAST>(wb + 128 + lane * 2);
    sc_p = ld_w_u32<L2_LAST>(s_rg + size_t(c4) * kW3HmmaScalesPerBlock + lane);
  }

  pdl_wait();
  pdl_launch_dependents();

  float4 acc[M_GROUPS];
  #pragma unroll
  for (int mg = 0; mg < M_GROUPS; ++mg) acc[mg] = {0.0f, 0.0f, 0.0f, 0.0f};

  #pragma unroll 1
  for (; c4 < cc4_count; c4 += K_WARPS) {
    const int nc4 = c4 + K_WARPS;
    uint4 nw0123 = {};
    uint2 nw45 = {};
    uint32_t nsc_p = 0u;
    if (nc4 < cc4_count) {
      const uint32_t *nwb = w_rg + size_t(nc4) * kW3HmmaWordsPerBlock;
      nw0123 = ld_w_v4<L2_LAST>(nwb + lane * 4);
      nw45 = ld_w_v2<L2_LAST>(nwb + 128 + lane * 2);
      nsc_p = ld_w_u32<L2_LAST>(s_rg + size_t(nc4) * kW3HmmaScalesPerBlock + lane);
    }

    const int c_base = c4 * 4;
    uint4 a0, a1;
    unpack_w3_chunk0(w0123.x, w0123.y, a0, a1);
    hmma_1chunk_l1x<M_GROUPS, false>(a0, a1, sc_p, 0, x_bf16, m0, B, cols, c_base + 0, acc);
    if (c_base + 1 < chunks) {
      unpack_w3_chunk1(w0123.y, w0123.z, a0, a1);
      hmma_1chunk_l1x<M_GROUPS, false>(a0, a1, sc_p, 1, x_bf16, m0, B, cols, c_base + 1, acc);
    }
    if (c_base + 2 < chunks) {
      unpack_w3_chunk0(w0123.w, w45.x, a0, a1);
      hmma_1chunk_l1x<M_GROUPS, false>(a0, a1, sc_p, 2, x_bf16, m0, B, cols, c_base + 2, acc);
    }
    if (c_base + 3 < chunks) {
      unpack_w3_chunk1(w45.x, w45.y, a0, a1);
      hmma_1chunk_l1x<M_GROUPS, false>(a0, a1, sc_p, 3, x_bf16, m0, B, cols, c_base + 3, acc);
    }
    w0123 = nw0123; w45 = nw45; sc_p = nsc_p;
  }

  __shared__ float s_red[K_WARPS][M_GROUPS * 8][16];
  const int grp = lane >> 2;
  const int tg = lane & 3;
  #pragma unroll
  for (int mg = 0; mg < M_GROUPS; ++mg) {
    const int t0 = mg * 8 + 2 * tg;
    s_red[warp][t0][grp]         = acc[mg].x;
    s_red[warp][t0 + 1][grp]     = acc[mg].y;
    s_red[warp][t0][grp + 8]     = acc[mg].z;
    s_red[warp][t0 + 1][grp + 8] = acc[mg].w;
  }
  __syncthreads();

  constexpr int kTileM = M_GROUPS * 8;
  const int left_m = (B - m0 < kTileM) ? (B - m0) : kTileM;
  const int total_elems = left_m * 16;
  for (int idx = tid; idx < total_elems; idx += K_WARPS * 32) {
    const int tok_local = idx >> 4;
    const int r_local = idx & 15;
    const int gr = rg * 16 + r_local;
    if (gr >= rows) continue;
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < K_WARPS; ++w) s += s_red[w][tok_local][r_local];
    if constexpr (HAS_BIAS) {
      if (bias_bf16 != nullptr) s += bf16_to_f32(bias_bf16[gr]);
    }
    out_bf16[size_t(m0 + tok_local) * out_stride + gr] = f32_to_bf16(s);
  }
#endif
}

// ---------------------------------------------------------------------------
// 5. 1-Launch Fused RNN Step (`rnn_inputs + rnn_proj + rnn_gates`)
// ---------------------------------------------------------------------------
// Combines all 3 per-step RNN ops into 1 kernel launch (-14 launches across 7 Markov steps)
// with zero [B, 5120] concat buffer and zero [B, 768] proj buffer!
// Each CTA owns one output channel r in 0..255 across all 3 projections (gate=r, cand=r+256,
// out=r+512), sharing the single read of [state, markov_w1[tok], hidden, f_rnn] across all 3 rows.
// 160 threads (5 warps) = 1 group of 32 columns per thread -> zero K-loop!

// Runtime-policy variants of ld_w_v4 / ld_w_u16 so loops switching between
// L2::evict_last (steps 0..gamma-2) and L2::evict_first (final step) avoid duplicating SASS.
__device__ __forceinline__ uint4 ld_w_v4_pol(const void *ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
  return v;
#else
  (void)pol;
  return ld_w_v4<false>(ptr);
#endif
}

__device__ __forceinline__ uint16_t ld_w_u16_pol(const void *ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint16_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u16 %0, [%1], %2;"
               : "=h"(v) : "l"(ptr), "l"(pol));
  return v;
#else
  (void)pol;
  return ld_w_u16<false>(ptr);
#endif
}

// Helper: load one 32-element BF16 input segment for group g in [0..159] and convert to FP16x8[4].
// Segments:
//   g in [  0..  7]: state[b, 0..255]        (zero when zero_state == true)
//   g in [  8.. 15]: markov_w1[tok, 0..255]
//   g in [ 16.. 87]: hidden[b, 0..2303]
//   g in [ 88..159]: f_rnn[b, 0..2303]
template <bool COHERENT_STATE>
__device__ __forceinline__ void load_rnn_input_group32_f16(
    int g,
    bool zero_state,
    const uint16_t *__restrict__ state_row,
    const uint16_t *__restrict__ w1_tok_row,
    const uint16_t *__restrict__ hidden_row,
    const uint16_t *__restrict__ frnn_row,
    uint4 &x0, uint4 &x1, uint4 &x2, uint4 &x3)
{
  if (g < 8) {
    if (zero_state) {
      x0 = make_uint4(0u, 0u, 0u, 0u);
      x1 = make_uint4(0u, 0u, 0u, 0u);
      x2 = make_uint4(0u, 0u, 0u, 0u);
      x3 = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const uint4 *src = reinterpret_cast<const uint4 *>(state_row) + g * 4;
    if constexpr (COHERENT_STATE) {
      x0 = bf16x8_to_f16x8(ld_global_cg_v4(src + 0));
      x1 = bf16x8_to_f16x8(ld_global_cg_v4(src + 1));
      x2 = bf16x8_to_f16x8(ld_global_cg_v4(src + 2));
      x3 = bf16x8_to_f16x8(ld_global_cg_v4(src + 3));
    } else {
      x0 = bf16x8_to_f16x8(__ldg(src + 0));
      x1 = bf16x8_to_f16x8(__ldg(src + 1));
      x2 = bf16x8_to_f16x8(__ldg(src + 2));
      x3 = bf16x8_to_f16x8(__ldg(src + 3));
    }
  } else {
    const uint4 *src = nullptr;
    if (g < 16) {
      src = reinterpret_cast<const uint4 *>(w1_tok_row) + (g - 8) * 4;
    } else if (g < 88) {
      src = reinterpret_cast<const uint4 *>(hidden_row) + (g - 16) * 4;
    } else {
      src = reinterpret_cast<const uint4 *>(frnn_row) + (g - 88) * 4;
    }
    x0 = bf16x8_to_f16x8(__ldg(src + 0));
    x1 = bf16x8_to_f16x8(__ldg(src + 1));
    x2 = bf16x8_to_f16x8(__ldg(src + 2));
    x3 = bf16x8_to_f16x8(__ldg(src + 3));
  }
}

// Compute dot(w_q4[row, g], x0..x3) for one group of 32 columns.
template <bool L2_LAST>
__device__ __forceinline__ float dot32_w4_row_group(
    const uint32_t *__restrict__ q_words,   // [768, 640] (160 groups * 4 u32)
    const uint16_t *__restrict__ scales_f16,// [768, 160]
    int row,
    int g,
    uint4 x0, uint4 x1, uint4 x2, uint4 x3,
    __half2 h2_neg1032)
{
  const uint4 *w_row = reinterpret_cast<const uint4 *>(q_words + size_t(row) * (kDraftRnnGroups * 4));
  const uint4 w4 = ld_w_v4<L2_LAST>(w_row + g);
  const uint16_t sc_bits = ld_w_u16<L2_LAST>(scales_f16 + size_t(row) * kDraftRnnGroups + g);
  const float sc = __half2float(*reinterpret_cast<const __half *>(&sc_bits));
  __half2 h = __float2half2_rn(0.0f);
  h = dot8_q4_h2(w4.x, x0, h2_neg1032, h);
  h = dot8_q4_h2(w4.y, x1, h2_neg1032, h);
  h = dot8_q4_h2(w4.z, x2, h2_neg1032, h);
  h = dot8_q4_h2(w4.w, x3, h2_neg1032, h);
  const float2 f = __half22float2(h);
  return (f.x + f.y) * sc;
}

// Exact Inkling2MTPHead._rnn_step gate update (BF16-rounded to match Triton _rnn_gates bit-for-bit).
__device__ __forceinline__ void eval_rnn_gates_bf16(
    float s_gate, float s_cand, float s_out,
    float st_old,
    uint16_t &out_new_state,
    uint16_t &out_latent)
{
  const float gate_r = bf16_round_f32(s_gate);
  const float cand_r = bf16_round_f32(s_cand);
  const float out_r  = bf16_round_f32(s_out);
  const float gate   = bf16_round_f32(1.0f / (1.0f + expf(-gate_r)));
  const float kept   = bf16_round_f32(gate * st_old);
  const float blend  = bf16_round_f32(bf16_round_f32(1.0f - gate) * bf16_round_f32(tanhf(cand_r)));
  out_new_state = f32_to_bf16(kept + blend);
  out_latent    = f32_to_bf16(tanhf(out_r));
}

// 1-Launch Fused W4-g32 RNN Step (`2.21 MB` L2-pinned weights -> ~2 us/step!).
// Grid: (256, B), Block: 160 threads (5 warps).
template <bool L2_LAST = true>
__global__ __launch_bounds__(160, 4) void draft_rnn_step_fused_w4_kernel(
    const uint32_t *__restrict__ rnn_q_words,    // [768, 640] (packed with draft_w4_pack_bf16_kernel)
    const uint16_t *__restrict__ rnn_scales_f16, // [768, 160]
    const uint16_t *__restrict__ rnn_bias_bf16,  // [768] (nullable)
    const uint16_t *__restrict__ state_bf16,     // [B, state_stride]
    const int64_t *__restrict__ prev_tokens,     // [B] (strided by token_stride)
    const uint16_t *__restrict__ markov_w1_bf16, // [vocab, 256]
    const uint16_t *__restrict__ hidden_bf16,    // [B, hidden_stride]
    const uint16_t *__restrict__ f_rnn_bf16,     // [B, 2304]
    uint16_t *__restrict__ new_state_bf16,       // [B, 256]
    uint16_t *__restrict__ latent_bf16,          // [B, 256]
    int state_stride,
    int token_stride,
    int hidden_stride)
{
  __shared__ float s_red[5][3]; // 60 B: 5 warps x (gate, cand, out)

  const int r = int(blockIdx.x); // 0..255
  const int b = int(blockIdx.y);
  const int g = threadIdx.x;     // 0..159
  const int warp = g >> 5;
  const int lane = g & 31;

  pdl_wait();
  pdl_launch_dependents();

  const int64_t tok = __ldg(prev_tokens + size_t(b) * token_stride);
  const uint16_t *state_row = state_bf16 + size_t(b) * state_stride;
  const uint16_t *w1_row = markov_w1_bf16 + size_t(tok) * kDraftMarkovRank;
  const uint16_t *hidden_row = hidden_bf16 + size_t(b) * hidden_stride;
  const uint16_t *frnn_row = f_rnn_bf16 + size_t(b) * kDraftHiddenSize;

  uint4 x0, x1, x2, x3;
  load_rnn_input_group32_f16<false>(g, false, state_row, w1_row, hidden_row, frnn_row, x0, x1, x2, x3);

  const __half2 h2_neg1032 = __float2half2_rn(-1032.0f);
  float v_gate = dot32_w4_row_group<L2_LAST>(rnn_q_words, rnn_scales_f16, r + 0,   g, x0, x1, x2, x3, h2_neg1032);
  float v_cand = dot32_w4_row_group<L2_LAST>(rnn_q_words, rnn_scales_f16, r + 256, g, x0, x1, x2, x3, h2_neg1032);
  float v_out  = dot32_w4_row_group<L2_LAST>(rnn_q_words, rnn_scales_f16, r + 512, g, x0, x1, x2, x3, h2_neg1032);

  v_gate = warp_sum32(v_gate);
  v_cand = warp_sum32(v_cand);
  v_out  = warp_sum32(v_out);

  if (lane == 0) {
    s_red[warp][0] = v_gate;
    s_red[warp][1] = v_cand;
    s_red[warp][2] = v_out;
  }
  __syncthreads();

  if (g == 0) {
    float sg = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0] + s_red[4][0];
    float sc = s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1] + s_red[4][1];
    float so = s_red[0][2] + s_red[1][2] + s_red[2][2] + s_red[3][2] + s_red[4][2];
    if (rnn_bias_bf16 != nullptr) {
      sg += bf16_to_f32(rnn_bias_bf16[r + 0]);
      sc += bf16_to_f32(rnn_bias_bf16[r + 256]);
      so += bf16_to_f32(rnn_bias_bf16[r + 512]);
    }
    const float st_old = bf16_to_f32(state_row[r]);
    uint16_t ns_b, lat_b;
    eval_rnn_gates_bf16(sg, sc, so, st_old, ns_b, lat_b);
    new_state_bf16[size_t(b) * kDraftMarkovRank + r] = ns_b;
    latent_bf16[size_t(b) * kDraftMarkovRank + r] = lat_b;
  }
}

// Helper: dot 8 BF16 pairs in FP32 (`uint4` x `uint4` = 8 elements).
__device__ __forceinline__ float dot8_bf16_f32(uint4 a, uint4 b, float acc) {
  const float2 fa0 = bf16x2_to_f32x2(a.x), fb0 = bf16x2_to_f32x2(b.x);
  const float2 fa1 = bf16x2_to_f32x2(a.y), fb1 = bf16x2_to_f32x2(b.y);
  const float2 fa2 = bf16x2_to_f32x2(a.z), fb2 = bf16x2_to_f32x2(b.z);
  const float2 fa3 = bf16x2_to_f32x2(a.w), fb3 = bf16x2_to_f32x2(b.w);
  acc = fmaf(fa0.x, fb0.x, acc); acc = fmaf(fa0.y, fb0.y, acc);
  acc = fmaf(fa1.x, fb1.x, acc); acc = fmaf(fa1.y, fb1.y, acc);
  acc = fmaf(fa2.x, fb2.x, acc); acc = fmaf(fa2.y, fb2.y, acc);
  acc = fmaf(fa3.x, fb3.x, acc); acc = fmaf(fa3.y, fb3.y, acc);
  return acc;
}

// 1-Launch Fused Exact-BF16 RNN Step (`7.86 MB` L2-pinned weights, 0% quantization error).
// Grid: (256, B), Block: 160 threads (5 warps).
template <bool L2_LAST = true>
__global__ __launch_bounds__(160, 4) void draft_rnn_step_fused_bf16_kernel(
    const uint16_t *__restrict__ rnn_w_bf16,     // [768, 5120]
    const uint16_t *__restrict__ rnn_bias_bf16,  // [768] (nullable)
    const uint16_t *__restrict__ state_bf16,     // [B, state_stride]
    const int64_t *__restrict__ prev_tokens,     // [B] (strided by token_stride)
    const uint16_t *__restrict__ markov_w1_bf16, // [vocab, 256]
    const uint16_t *__restrict__ hidden_bf16,    // [B, hidden_stride]
    const uint16_t *__restrict__ f_rnn_bf16,     // [B, 2304]
    uint16_t *__restrict__ new_state_bf16,       // [B, 256]
    uint16_t *__restrict__ latent_bf16,          // [B, 256]
    int state_stride,
    int token_stride,
    int hidden_stride)
{
  __shared__ float s_red[5][3];

  const int r = int(blockIdx.x);
  const int b = int(blockIdx.y);
  const int g = threadIdx.x;
  const int warp = g >> 5;
  const int lane = g & 31;

  pdl_wait();
  pdl_launch_dependents();

  const int64_t tok = __ldg(prev_tokens + size_t(b) * token_stride);
  const uint16_t *state_row = state_bf16 + size_t(b) * state_stride;
  const uint4 *src = nullptr;
  if (g < 8)       src = reinterpret_cast<const uint4 *>(state_row) + g * 4;
  else if (g < 16) src = reinterpret_cast<const uint4 *>(markov_w1_bf16 + size_t(tok) * kDraftMarkovRank) + (g - 8) * 4;
  else if (g < 88) src = reinterpret_cast<const uint4 *>(hidden_bf16 + size_t(b) * hidden_stride) + (g - 16) * 4;
  else             src = reinterpret_cast<const uint4 *>(f_rnn_bf16 + size_t(b) * kDraftHiddenSize) + (g - 88) * 4;

  const uint4 x0 = __ldg(src + 0);
  const uint4 x1 = __ldg(src + 1);
  const uint4 x2 = __ldg(src + 2);
  const uint4 x3 = __ldg(src + 3);

  constexpr int kRowU4 = kDraftRnnInCols >> 3; // 640 uint4 per row
  const uint4 *wg = reinterpret_cast<const uint4 *>(rnn_w_bf16) + size_t(r + 0) * kRowU4 + g * 4;
  const uint4 *wc = reinterpret_cast<const uint4 *>(rnn_w_bf16) + size_t(r + 256) * kRowU4 + g * 4;
  const uint4 *wo = reinterpret_cast<const uint4 *>(rnn_w_bf16) + size_t(r + 512) * kRowU4 + g * 4;

  float v_gate = 0.0f, v_cand = 0.0f, v_out = 0.0f;
  v_gate = dot8_bf16_f32(ld_w_v4<L2_LAST>(wg + 0), x0, v_gate);
  v_gate = dot8_bf16_f32(ld_w_v4<L2_LAST>(wg + 1), x1, v_gate);
  v_gate = dot8_bf16_f32(ld_w_v4<L2_LAST>(wg + 2), x2, v_gate);
  v_gate = dot8_bf16_f32(ld_w_v4<L2_LAST>(wg + 3), x3, v_gate);

  v_cand = dot8_bf16_f32(ld_w_v4<L2_LAST>(wc + 0), x0, v_cand);
  v_cand = dot8_bf16_f32(ld_w_v4<L2_LAST>(wc + 1), x1, v_cand);
  v_cand = dot8_bf16_f32(ld_w_v4<L2_LAST>(wc + 2), x2, v_cand);
  v_cand = dot8_bf16_f32(ld_w_v4<L2_LAST>(wc + 3), x3, v_cand);

  v_out = dot8_bf16_f32(ld_w_v4<L2_LAST>(wo + 0), x0, v_out);
  v_out = dot8_bf16_f32(ld_w_v4<L2_LAST>(wo + 1), x1, v_out);
  v_out = dot8_bf16_f32(ld_w_v4<L2_LAST>(wo + 2), x2, v_out);
  v_out = dot8_bf16_f32(ld_w_v4<L2_LAST>(wo + 3), x3, v_out);

  v_gate = warp_sum32(v_gate);
  v_cand = warp_sum32(v_cand);
  v_out  = warp_sum32(v_out);

  if (lane == 0) {
    s_red[warp][0] = v_gate;
    s_red[warp][1] = v_cand;
    s_red[warp][2] = v_out;
  }
  __syncthreads();

  if (g == 0) {
    float sg = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0] + s_red[4][0];
    float sc = s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1] + s_red[4][1];
    float so = s_red[0][2] + s_red[1][2] + s_red[2][2] + s_red[3][2] + s_red[4][2];
    if (rnn_bias_bf16 != nullptr) {
      sg += bf16_to_f32(rnn_bias_bf16[r + 0]);
      sc += bf16_to_f32(rnn_bias_bf16[r + 256]);
      so += bf16_to_f32(rnn_bias_bf16[r + 512]);
    }
    const float st_old = bf16_to_f32(state_row[r]);
    uint16_t ns_b, lat_b;
    eval_rnn_gates_bf16(sg, sc, so, st_old, ns_b, lat_b);
    new_state_bf16[size_t(b) * kDraftMarkovRank + r] = ns_b;
    latent_bf16[size_t(b) * kDraftMarkovRank + r] = lat_b;
  }
}

// ---------------------------------------------------------------------------
// 6. L2-Aware K=256 Markov Bias Step (for non-greedy sampling steps)
// ---------------------------------------------------------------------------
// Legacy Markov words are row-major: each uint4 is 32 weights, each
// component carries four even/odd nibble pairs. Broadcast the group to
// four lanes and select their K pair, rather than repacking the checkpoint.
// Four warps cover 64 vocab rows x 32 tokens. FP32 accumulation is NOT
// bit-identical to the low-M half2 path; keep it opt-in for acceptance A/B.
__global__ __launch_bounds__(128, 3) void draft_w4_markov_hmma_kernel(
    const uint32_t *__restrict__ words, const uint16_t *__restrict__ scales,
    const uint16_t *__restrict__ x, const uint16_t *__restrict__ bias,
    const uint16_t *__restrict__ base, uint16_t *__restrict__ out,
    int B, int rows, int stride)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ uint4 w[64][8];
  __shared__ uint16_t sc[64][8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int row0 = int(blockIdx.x) * 64;
  const int token0 = int(blockIdx.y) * 32;
  pdl_wait();
  pdl_launch_dependents();
  #pragma unroll
  for (int i = tid; i < 64 * 8; i += 128) {
    const int r = i / 8;
    const int g = i % 8;
    const bool valid = row0 + r < rows;
    const size_t off = size_t(row0 + r) * 8 + g;
    w[r][g ^ (r & 7)] = valid ? __ldg(reinterpret_cast<const uint4 *>(words) + off) : uint4{};
    sc[r][g] = valid ? scales[off] : 0;
  }
  __syncthreads();
  const int r = (tid / 32) * 16 + lane / 4;
  const int shift = (lane & 3) * 4;
  float4 acc[4] = {};
  #pragma unroll 1
  for (int g = 0; g < 8; ++g) {
    const uint4 u = w[r][g ^ (r & 7)];
    const uint4 v = w[r + 8][g ^ (r & 7)];
    const uint4 a0 = make_uint4(u4_dual_to_bf16x2(u.x >> shift), u4_dual_to_bf16x2(v.x >> shift),
                                u4_dual_to_bf16x2(u.y >> shift), u4_dual_to_bf16x2(v.y >> shift));
    const uint4 a1 = make_uint4(u4_dual_to_bf16x2(u.z >> shift), u4_dual_to_bf16x2(v.z >> shift),
                                u4_dual_to_bf16x2(u.w >> shift), u4_dual_to_bf16x2(v.w >> shift));
    const uint32_t pair = uint32_t(sc[r][g]) | (uint32_t(sc[r + 8][g]) << 16);
    hmma_1chunk_l1x<4>(a0, a1, pair, 0, x, token0, B, 256, g, acc);
  }
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int row = row0 + r + h * 8;
    if (row >= rows) continue;
    const float add = bias ? bf16_to_f32(bias[row]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float4 z = acc[m];
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int tok = token0 + m * 8 + (lane & 3) * 2 + j;
        if (tok < B) {
          float y = (h ? (j ? z.w : z.z) : (j ? z.y : z.x)) + add;
          if (base) y += bf16_to_f32(base[size_t(tok) * stride + row]);
          out[size_t(tok) * rows + row] = f32_to_bf16(y);
        }
      }
    }
  }
#endif
}

// Identical to draft_w4_markov_k256_kernel but templated on L2_LAST: use L2_LAST=true on
// steps 0..gamma-2 so the 28.95 MB folded Markov head stays 100% resident in Blackwell's
// 128 MB L2 cache across all 7 steps, and L2_LAST=false on the final step to release L2.
template <bool ADD_BASE, bool L2_LAST>
__global__ __launch_bounds__(256, 4) void draft_w4_markov_k256_l2_kernel(
    const uint32_t *__restrict__ q_words,     // [rows, 32]
    const uint16_t *__restrict__ scales_f16,  // [rows, 8]
    const uint16_t *__restrict__ latent_bf16, // [B, 256]
    const uint16_t *__restrict__ bias_bf16,   // [rows] (nullable)
    const uint16_t *__restrict__ base_bf16,   // [B, base_stride]
    uint16_t *__restrict__ out_bf16,          // [B, rows]
    int rows,
    int base_stride)
{
  __shared__ uint4 s_x[32]; // 512 B
  const int b = int(blockIdx.y);
  const int tid = threadIdx.x;
  const int row = int(blockIdx.x) * 32 + (tid >> 3);
  const int g = tid & 7;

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
    const uint4 *w_row = reinterpret_cast<const uint4 *>(q_words + size_t(row) * 32);
    const uint4 w4 = ld_w_v4<L2_LAST>(w_row + g);
    const uint16_t sc_bits = ld_w_u16<L2_LAST>(scales_f16 + size_t(row) * 8 + g);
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

  // Run full-warp shuffles unconditionally across all 32 lanes (avoids SM120 deadlock when rows % 4 != 0).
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

// Deadlock-free, L2-aware 2-stage K=256 Markov greedy argmax fallback (for B > 1 or non-persistent).
// Guards only loads & epilogue with `row_ok` so vocab_limit % 4 != 0 (200058) never splits a warp!
template <bool L2_LAST>
__global__ __launch_bounds__(256, 4) void draft_w4_markov_k256_argmax_stage1_l2_kernel(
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
      const uint4 w4 = ld_w_v4<L2_LAST>(w_row + g);
      const uint16_t sc_bits = ld_w_u16<L2_LAST>(scales_f16 + size_t(row) * 8 + g);
      const float sc = __half2float(*reinterpret_cast<const __half *>(&sc_bits));
      __half2 h = __float2half2_rn(0.0f);
      h = dot8_q4_h2(w4.x, s_x[g * 4 + 0], h2_neg1032, h);
      h = dot8_q4_h2(w4.y, s_x[g * 4 + 1], h2_neg1032, h);
      h = dot8_q4_h2(w4.z, s_x[g * 4 + 2], h2_neg1032, h);
      h = dot8_q4_h2(w4.w, s_x[g * 4 + 3], h2_neg1032, h);
      const float2 f = __half22float2(h);
      s = (f.x + f.y) * sc;
    }
    // Unconditional full-warp shuffles across all 32 lanes (zero SM120 warp-split deadlock).
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    if (row_ok && g == 0) {
      if (bias_bf16 != nullptr) s += bf16_to_f32(bias_bf16[row]);
      s += bf16_to_f32(base_bf16[size_t(b) * base_stride + row]);
      if (s > best_v || (s == best_v && row < best_i)) {
        best_v = s;
        best_i = row;
      }
    }
  }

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

// ---------------------------------------------------------------------------
// 7. 1-Launch Persistent Full gamma-Step Greedy Markov Walk (`21 -> 1 launch!`)
// ---------------------------------------------------------------------------
// Executes ALL `gamma` sequential Markov steps (RNN step + K=256 folded Markov GEMV +
// base_logits add + greedy argmax + optional online acceptance estimation and
// verify_ids [anchor | draft] write) in ONE single persistent launch!
//
// L2 cache behavior:
//   - rnn_proj W4 (2.21 MB): L2::evict_last on steps 0..gamma-2, evict_first on final step.
//   - _fold_weight W4 (28.95 MB): L2::evict_last on steps 0..gamma-2 -> read ONCE from GDDR7
//     on step 0 (~20 us), then served 100% from 128 MB L2 on steps 1..gamma-1 (~7 us/step!).
//
// CUDA-Graph-safe self-resetting barrier protocol:
//   - `barrier[2]` = {arrived, epoch}, zero-initialized ONCE at scratch allocation.
//   - Every CTA snapshots `local_epoch = ld_global_acq_u32(&barrier[1])` at kernel entry
//     (before any CTA can finish Barrier 1), then uses wrap-safe monotonic epoch spins.
//   - Requires `gridDim.x <= sm_count * max_active_blocks_per_sm` (enforced by launcher!).

struct MarkovWalkArgs {
  // W4-g32 RNN weights ([768, 5120] packed with draft_w4_pack_bf16_kernel)
  const uint32_t *rnn_q_words;     // [768, 640]
  const uint16_t *rnn_scales_f16;  // [768, 160]
  const uint16_t *rnn_bias_bf16;   // [768] (nullable)
  const uint16_t *markov_w1_bf16;  // [vocab, 256]

  // W4-g32 folded Markov head ([rows, 256] packed with draft_w4_pack_bf16_kernel)
  const uint32_t *fold_q_words;    // [rows, 32]
  const uint16_t *fold_scales_f16; // [rows, 8]
  const uint16_t *fold_bias_bf16;  // [rows] (nullable)

  // Per-call draft activations (B requests x gamma steps)
  const int64_t *anchor_tokens;    // [B]
  const uint16_t *draft_hidden;    // [B, gamma, 2304] (or strided by hidden_step_stride)
  const uint16_t *f_rnn_bf16;      // [B, 2304]
  const uint16_t *base_logits;     // [B, gamma, base_stride]

  // Persistent scratch (allocated once; barrier[0..1] initialized to 0 once, never reset on host)
  uint16_t *state_buf;             // [512] BF16 (2 x 256 ping-pong across steps s & 1)
  uint16_t *latent_buf;            // [256] BF16
  float *part_val;                 // [gridDim.x]
  float *part_rest;                // [gridDim.x] sum(exp(z - max)) excluding the winning row
  int32_t *part_idx;               // [gridDim.x]
  uint32_t *barrier;               // [2] {arrived, epoch}

  // Outputs
  int64_t *out_tokens;             // [B, gamma]
  int64_t *out_verify_ids;         // [B, gamma + 1] (nullable; writes [anchor, tok_0..tok_{g-1}])
  float *out_log_odds;             // [B, gamma] (nullable; T=1 features for estimator refits)
  const float *est_slope;          // [1] live device coefficients, required only for predictions
  const float *est_intercepts;     // [gamma]
  float *out_predictions;          // [B, gamma] (nullable)

  int B;
  int gamma;
  int vocab_limit;
  int base_stride;
  int hidden_step_stride;          // elements between step s and s+1 (typically 2304)
  float step_softcap;              // adaptive BF16 step logits: cap * tanh(z / cap), 0 disables
};
static_assert(sizeof(MarkovWalkArgs) == 208, "update the MarkovWalkArgs ctypes layout");

__device__ __forceinline__ int64_t ld_global_cg_i64(const int64_t *p) {
#if defined(__CUDA_ARCH__)
  int64_t v;
  asm volatile("ld.global.cg.s64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ void st_global_cg_i64(int64_t *p, int64_t v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.cg.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
  *p = v;
#endif
}

// Store the mass *excluding* the winner. Subtracting 1 from a full softmax
// denominator loses the tail (and the refit feature) for confident steps.
template<bool ESTIMATE>
struct WalkTop {
  float val;
  int32_t idx;
  float rest;

  // A single row is a partial with zero rest. When the winner changes, the
  // old winner joins its tail before we rescale it to the new maximum.
  __device__ __forceinline__ void merge(float v, int32_t i, float tail = 0.0f) {
    const bool wins = v > val || (v == val && i < idx);
    if constexpr (ESTIMATE) {
      if (v == -INFINITY) return;  // empty lane or masked row
      const float scale = __expf(-fabsf(v - val));  // zero if this was empty
      rest = wins ? tail + (rest + 1.0f) * scale : rest + (tail + 1.0f) * scale;
    }
    if (wins) {
      val = v;
      idx = i;
    }
  }

  __device__ __forceinline__ void reduce(unsigned mask, int first, int last) {
    #pragma unroll
    for (int off = first; off >= last; off >>= 1) {
      const float v = __shfl_xor_sync(mask, val, off);
      const int32_t i = __shfl_xor_sync(mask, idx, off);
      const float tail = ESTIMATE ? __shfl_xor_sync(mask, rest, off) : 0.0f;
      merge(v, i, tail);
    }
  }
};

__device__ __forceinline__ void grid_barrier_epoch(
    uint32_t *barrier, uint32_t num_ctas, uint32_t &local_epoch)
{
  __syncthreads();
  const uint32_t next_epoch = local_epoch + 1u;
  if (threadIdx.x == 0) {
    fence_acq_rel_gpu();
    const uint32_t prev = atom_acq_rel_add_u32(&barrier[0], 1u);
    if (prev + 1u == num_ctas) {
      st_global_rel_u32(&barrier[0], 0u);
      st_global_rel_u32(&barrier[1], next_epoch);
    } else {
      while (int32_t(ld_global_acq_u32(&barrier[1]) - next_epoch) < 0) {}
    }
  }
  __syncthreads();
  local_epoch = next_epoch;
}

template<bool ESTIMATE>
__global__ __launch_bounds__(256, 3) void draft_markov_walk_fused_w4_kernel(
    MarkovWalkArgs args)
{
  __shared__ uint4 s_x[32];       // 512 B: latent[256] in FP16
  __shared__ float s_rnn[5][3];   //  60 B: 5-warp RNN reduction
  __shared__ float s_max_v[8];    //  32 B: 8-warp top-1 value
  __shared__ float s_rest[8];     //  32 B: 8-warp tail mass (estimator only)
  __shared__ int32_t s_max_i[8];  //  32 B: 8-warp top-1 index
  __shared__ int s_is_last;       //   4 B: last-CTA arrival flag

  const int bid = int(blockIdx.x);
  const uint32_t num_ctas = uint32_t(gridDim.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g8 = tid & 7;

  pdl_wait();
  pdl_launch_dependents();

  // Snapshot barrier epoch before any CTA can enter Barrier 1 (100% CUDA-Graph safe!).
  uint32_t local_epoch = ld_global_acq_u32(&args.barrier[1]);
  const __half2 h2_neg1032 = __float2half2_rn(-1032.0f);
  const uint64_t pol_pin = make_l2_policy<true>();
  const uint64_t pol_evict = make_l2_policy<false>();

  for (int b = 0; b < args.B; ++b) {
    const uint16_t *frnn_row = args.f_rnn_bf16 + size_t(b) * kDraftHiddenSize;
    int64_t anchor_tok = __ldg(args.anchor_tokens + b);
    if (args.out_verify_ids != nullptr && bid == 0 && tid == 0) {
      args.out_verify_ids[size_t(b) * (args.gamma + 1) + 0] = anchor_tok;
    }

    for (int s = 0; s < args.gamma; ++s) {
      const bool pin_l2 = (b + 1 < args.B) || (s + 1 < args.gamma);
      const uint64_t fold_pol = pin_l2 ? pol_pin : pol_evict;

      // ----- Phase 1: Fused W4 RNN step (CTAs cover r = 0..255, threads 0..159 = 160 groups) -----
      const int64_t prev_tok = (s == 0)
          ? anchor_tok
          : ld_global_cg_i64(args.out_tokens + size_t(b) * args.gamma + (s - 1));
      const uint16_t *w1_row = args.markov_w1_bf16 + size_t(prev_tok) * kDraftMarkovRank;
      const uint16_t *hid_row = args.draft_hidden + (size_t(b) * args.gamma + s) * args.hidden_step_stride;
      const uint16_t *st_cur = args.state_buf + (s & 1) * kDraftMarkovRank;
      uint16_t *st_nxt = args.state_buf + ((s + 1) & 1) * kDraftMarkovRank;

      #pragma unroll 1
      for (int r = bid; r < kDraftMarkovRank; r += int(num_ctas)) {
        if (tid < kDraftRnnGroups) {
          uint4 x0, x1, x2, x3;
          load_rnn_input_group32_f16<true>(tid, s == 0, st_cur, w1_row, hid_row, frnn_row, x0, x1, x2, x3);
          // rnn_proj W4 is only 2.21 MB -> keep hot in L2 across all gamma steps.
          float vg = dot32_w4_row_group<true>(args.rnn_q_words, args.rnn_scales_f16, r + 0,   tid, x0, x1, x2, x3, h2_neg1032);
          float vc = dot32_w4_row_group<true>(args.rnn_q_words, args.rnn_scales_f16, r + 256, tid, x0, x1, x2, x3, h2_neg1032);
          float vo = dot32_w4_row_group<true>(args.rnn_q_words, args.rnn_scales_f16, r + 512, tid, x0, x1, x2, x3, h2_neg1032);
          vg = warp_sum32(vg);
          vc = warp_sum32(vc);
          vo = warp_sum32(vo);
          if (lane == 0) {
            s_rnn[warp][0] = vg;
            s_rnn[warp][1] = vc;
            s_rnn[warp][2] = vo;
          }
        }
        __syncthreads();
        if (tid == 0) {
          float sg = s_rnn[0][0] + s_rnn[1][0] + s_rnn[2][0] + s_rnn[3][0] + s_rnn[4][0];
          float sc = s_rnn[0][1] + s_rnn[1][1] + s_rnn[2][1] + s_rnn[3][1] + s_rnn[4][1];
          float so = s_rnn[0][2] + s_rnn[1][2] + s_rnn[2][2] + s_rnn[3][2] + s_rnn[4][2];
          if (args.rnn_bias_bf16 != nullptr) {
            sg += bf16_to_f32(args.rnn_bias_bf16[r + 0]);
            sc += bf16_to_f32(args.rnn_bias_bf16[r + 256]);
            so += bf16_to_f32(args.rnn_bias_bf16[r + 512]);
          }
          const float st_old = (s == 0) ? 0.0f : bf16_to_f32(ld_global_cg_u16(st_cur + r));
          uint16_t ns_b, lat_b;
          eval_rnn_gates_bf16(sg, sc, so, st_old, ns_b, lat_b);
          st_global_cg_u16(args.latent_buf + r, lat_b);
          st_global_cg_u16(st_nxt + r, ns_b);
        }
        __syncthreads();
      }

      // Barrier 1: ensures all 256 elements of latent_buf & next state_buf are globally visible.
      grid_barrier_epoch(args.barrier, num_ctas, local_epoch);

      // ----- Phase 2: Persistent K=256 Markov Head + base_logits + block argmax and optional tail mass -----
      if (tid < 32) {
        const uint4 *lat_u4 = reinterpret_cast<const uint4 *>(args.latent_buf);
        s_x[tid] = bf16x8_to_f16x8(ld_global_cg_v4(lat_u4 + tid));
      }
      __syncthreads();

      const uint16_t *base_row = args.base_logits + size_t(b * args.gamma + s) * args.base_stride;
      WalkTop<ESTIMATE> top{-INFINITY, 0, 0.0f};

      #pragma unroll 1
      for (int tile_row = bid * 32; tile_row < args.vocab_limit; tile_row += int(num_ctas) * 32) {
        const int row = tile_row + (tid >> 3);
        const bool row_ok = (row < args.vocab_limit);
        float val = 0.0f;
        if (row_ok) {
          const uint4 *w_row = reinterpret_cast<const uint4 *>(args.fold_q_words + size_t(row) * 32);
          const uint4 w4 = ld_w_v4_pol(w_row + g8, fold_pol);
          const uint16_t sc_bits = ld_w_u16_pol(args.fold_scales_f16 + size_t(row) * 8 + g8, fold_pol);
          const float sc = __half2float(*reinterpret_cast<const __half *>(&sc_bits));

          __half2 h = __float2half2_rn(0.0f);
          h = dot8_q4_h2(w4.x, s_x[g8 * 4 + 0], h2_neg1032, h);
          h = dot8_q4_h2(w4.y, s_x[g8 * 4 + 1], h2_neg1032, h);
          h = dot8_q4_h2(w4.z, s_x[g8 * 4 + 2], h2_neg1032, h);
          h = dot8_q4_h2(w4.w, s_x[g8 * 4 + 3], h2_neg1032, h);
          const float2 f = __half22float2(h);
          val = (f.x + f.y) * sc;
        }
        // Full-warp shuffles run unconditionally so vocab_limit % 4 != 0 (200058) never splits a warp!
        val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
        val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
        val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);

        if (row_ok && g8 == 0) {
          if (args.fold_bias_bf16 != nullptr) val += bf16_to_f32(args.fold_bias_bf16[row]);
          // In adaptive mode score the BF16 values MarkovSampleStep would
          // have stored, including the folded bias and post-softcap rounding.
          if constexpr (ESTIMATE) val = bf16_round_f32(val);
          val += bf16_to_f32(base_row[row]);
          if constexpr (ESTIMATE) {
            val = bf16_round_f32(val);
            const float cap = args.step_softcap;
            if (cap > 0.0f) val = bf16_round_f32(tanhf(val / cap) * cap);
          }
          top.merge(val, row);
        }
      }

      // Only lanes 0, 8, 16, 24 have rows, but all lanes do the shuffles.
      top.reduce(0xFFFFFFFFu, 16, 8);
      if (lane == 0) {
        s_max_v[warp] = top.val;
        s_max_i[warp] = top.idx;
        if constexpr (ESTIMATE) s_rest[warp] = top.rest;
      }
      __syncthreads();

      if (tid < 8) {
        WalkTop<ESTIMATE> block{s_max_v[tid], s_max_i[tid], ESTIMATE ? s_rest[tid] : 0.0f};
        block.reduce(0xFFu, 4, 1);
        if (tid == 0) {
          st_global_cg_f32(args.part_val + bid, block.val);
          st_global_cg_i32(args.part_idx + bid, block.idx);
          if constexpr (ESTIMATE) st_global_cg_f32(args.part_rest + bid, block.rest);
        }
      }

      // ----- Phase 3: Fused Barrier 2 + Last-CTA Stage-2 Argmax & Token Commit -----
      __syncthreads();
      if (tid == 0) {
        fence_acq_rel_gpu();
        const uint32_t prev = atom_acq_rel_add_u32(&args.barrier[0], 1u);
        s_is_last = (prev + 1u == num_ctas) ? 1 : 0;
      }
      __syncthreads();

      const uint32_t next_epoch = local_epoch + 1u;
      if (s_is_last) {
        WalkTop<ESTIMATE> partial{-INFINITY, 0, 0.0f};
        for (int p = tid; p < int(num_ctas); p += 256) {
          const float pv = ld_global_cg_f32(args.part_val + p);
          const int32_t pi = ld_global_cg_i32(args.part_idx + p);
          const float tail = ESTIMATE ? ld_global_cg_f32(args.part_rest + p) : 0.0f;
          partial.merge(pv, pi, tail);
        }
        partial.reduce(0xFFFFFFFFu, 16, 1);
        if (lane == 0) {
          s_max_v[warp] = partial.val;
          s_max_i[warp] = partial.idx;
          if constexpr (ESTIMATE) s_rest[warp] = partial.rest;
        }
        __syncthreads();
        if (tid < 8) {
          WalkTop<ESTIMATE> result{s_max_v[tid], s_max_i[tid], ESTIMATE ? s_rest[tid] : 0.0f};
          result.reduce(0xFFu, 4, 1);
          if (tid == 0) {
            const int64_t tok_out = static_cast<int64_t>(result.idx);
            // Coherent store so next step's Phase 1 observes tok_out immediately after release.
            st_global_cg_i64(args.out_tokens + size_t(b) * args.gamma + s, tok_out);
            if (args.out_verify_ids != nullptr) {
              args.out_verify_ids[size_t(b) * (args.gamma + 1) + s + 1] = tok_out;
            }
            if constexpr (ESTIMATE) {
              // PredictAcceptance scores greedy rows at T=1 with MAX_LOG_ODDS=40.
              constexpr float limit = 40.0f;
              const float feature = result.rest > 0.0f
                  ? fminf(limit, fmaxf(-limit, -__logf(result.rest))) : limit;
              const size_t pos = size_t(b) * args.gamma + s;
              if (args.out_log_odds) args.out_log_odds[pos] = feature;
              if (args.out_predictions) {
                const float z = args.est_slope[0] * feature + args.est_intercepts[s];
                args.out_predictions[pos] = 1.0f / (1.0f + __expf(-z));
              }
            }
            fence_acq_rel_gpu();
            st_global_rel_u32(&args.barrier[0], 0u);
            st_global_rel_u32(&args.barrier[1], next_epoch);
          }
        }
      } else if (tid == 0) {
        while (int32_t(ld_global_acq_u32(&args.barrier[1]) - next_epoch) < 0) {}
      }
      __syncthreads();
      local_epoch = next_epoch;
    }
  }
}

// ---------------------------------------------------------------------------
// 8. Host Dispatch Helpers (for sglang_trellis_ops.cu integration)
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)

inline cudaError_t launch_draft_w4_pack_bf16_hmma(
    const uint16_t *w_bf16, uint32_t *out_words, uint32_t *out_scales,
    int rows, int cols, float scale_mul, cudaStream_t stream)
{
  const int rg16 = (rows + 15) / 16;
  const int cc4 = ((cols / 32) + 3) / 4;
  draft_w4_pack_bf16_hmma_kernel<<<dim3(rg16, cc4), 128, 0, stream>>>(
      w_bf16, out_words, out_scales, rows, cols, scale_mul);
  return cudaGetLastError();
}

inline cudaError_t launch_draft_w3_pack_bf16_hmma(
    const uint16_t *w_bf16, uint32_t *out_words, uint32_t *out_scales,
    int rows, int cols, float clip_ratio, float scale_mul, cudaStream_t stream)
{
  const int rg16 = (rows + 15) / 16;
  const int cc4 = ((cols / 32) + 3) / 4;
  draft_w3_pack_bf16_hmma_kernel<<<dim3(rg16, cc4), 128, 0, stream>>>(
      w_bf16, out_words, out_scales, rows, cols, clip_ratio, scale_mul);
  return cudaGetLastError();
}

inline cudaError_t launch_draft_pack_from_b5c_hmma(
    const uint32_t *b5c_words, const uint32_t *b5c_scales,
    uint32_t *out_words, uint32_t *out_scales,
    int rows, int cols, bool is_w3, float clip_ratio, float scale_mul, cudaStream_t stream)
{
  const int rg16 = (rows + 15) / 16;
  const int cc4 = ((cols / 32) + 3) / 4;
  if (is_w3) {
    draft_pack_from_b5c_hmma_kernel<true><<<dim3(rg16, cc4), 32, 0, stream>>>(
        b5c_words, b5c_scales, out_words, out_scales, cc4, clip_ratio, scale_mul);
  } else {
    draft_pack_from_b5c_hmma_kernel<false><<<dim3(rg16, cc4), 32, 0, stream>>>(
        b5c_words, b5c_scales, out_words, out_scales, cc4, clip_ratio, scale_mul);
  }
  return cudaGetLastError();
}

inline cudaError_t launch_draft_w4_hmma_linear(
    const uint32_t *words, const uint32_t *scales,
    const uint16_t *x_bf16, const uint16_t *bias_bf16,
    uint16_t *out_bf16, float *out_f32,
    int B, int rows, int cols, int out_stride,
    float logit_scale, int vocab_mask_from,
    bool l2_pin, bool enable_pdl, cudaStream_t stream)
{
  const int rg16 = (rows + 15) / 16;
  const int cc4 = ((cols / 32) + 3) / 4;
  const bool has_bias = (bias_bf16 != nullptr);
  // Small-N layers (o_proj/down_proj: rg16=144 < 188 SMs) run 1 CTA/SM, so use 8 warps/CTA
  // when cc4 >= 24 to keep 2 warps per scheduler active; medium-N uses 6 warps; large-N uses 3.
  const int k_warps = (rg16 < 188 && cc4 >= 24) ? 8 : ((rg16 <= 512 && cols >= 2048) ? 6 : 3);

  // Fast specialized path for K=2304 draft lm_head (no bias, bf16 output, no mask).
  if (!has_bias && !l2_pin && out_f32 == nullptr && vocab_mask_from == 0 && cols == 2304 && rows >= 65536) {
    if (B <= 8) {
      return launch_kernel_pdl(
          draft_w4_lmhead_k2304_kernel<1, 3>, dim3(rg16, 1), dim3(96), 0, stream, enable_pdl,
          words, scales, x_bf16, out_bf16, B, rows, out_stride, logit_scale);
    }
    const int mt = (B + 15) / 16;
    return launch_kernel_pdl(
        draft_w4_lmhead_k2304_kernel<2, 3>, dim3(rg16, mt), dim3(96), 0, stream, enable_pdl,
        words, scales, x_bf16, out_bf16, B, rows, out_stride, logit_scale);
  }

  if (B == 1 && !l2_pin) {
    if (k_warps == 6) {
      return has_bias
          ? launch_kernel_pdl(draft_w4_hmma_linear_kernel<1, 6, false, true, true>, dim3(rg16, 1), dim3(192), 0, stream, enable_pdl,
                              words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from)
          : launch_kernel_pdl(draft_w4_hmma_linear_kernel<1, 6, false, false, true>, dim3(rg16, 1), dim3(192), 0, stream, enable_pdl,
                              words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from);
    }
    return has_bias
        ? launch_kernel_pdl(draft_w4_hmma_linear_kernel<1, 3, false, true, true>, dim3(rg16, 1), dim3(96), 0, stream, enable_pdl,
                            words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from)
        : launch_kernel_pdl(draft_w4_hmma_linear_kernel<1, 3, false, false, true>, dim3(rg16, 1), dim3(96), 0, stream, enable_pdl,
                            words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from);
  }

  if (B <= 8) {
    if (k_warps == 8) {
      return has_bias
          ? launch_kernel_pdl(draft_w4_hmma_linear_kernel<1, 8, false, true, false>, dim3(rg16, 1), dim3(256), 0, stream, enable_pdl,
                              words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from)
          : launch_kernel_pdl(draft_w4_hmma_linear_kernel<1, 8, false, false, false>, dim3(rg16, 1), dim3(256), 0, stream, enable_pdl,
                              words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from);
    }
    if (k_warps == 6) {
      return has_bias
          ? launch_kernel_pdl(draft_w4_hmma_linear_kernel<1, 6, false, true, false>, dim3(rg16, 1), dim3(192), 0, stream, enable_pdl,
                              words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from)
          : launch_kernel_pdl(draft_w4_hmma_linear_kernel<1, 6, false, false, false>, dim3(rg16, 1), dim3(192), 0, stream, enable_pdl,
                              words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from);
    }
    return has_bias
        ? launch_kernel_pdl(draft_w4_hmma_linear_kernel<1, 3, false, true, false>, dim3(rg16, 1), dim3(96), 0, stream, enable_pdl,
                            words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from)
        : launch_kernel_pdl(draft_w4_hmma_linear_kernel<1, 3, false, false, false>, dim3(rg16, 1), dim3(96), 0, stream, enable_pdl,
                            words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from);
  }

  const int mt = (B + 15) / 16;
  if (k_warps == 8) {
    return has_bias
        ? launch_kernel_pdl(draft_w4_hmma_linear_kernel<2, 8, false, true, false>, dim3(rg16, mt), dim3(256), 0, stream, enable_pdl,
                            words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from)
        : launch_kernel_pdl(draft_w4_hmma_linear_kernel<2, 8, false, false, false>, dim3(rg16, mt), dim3(256), 0, stream, enable_pdl,
                            words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from);
  }
  if (k_warps == 6) {
    return has_bias
        ? launch_kernel_pdl(draft_w4_hmma_linear_kernel<2, 6, false, true, false>, dim3(rg16, mt), dim3(192), 0, stream, enable_pdl,
                            words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from)
        : launch_kernel_pdl(draft_w4_hmma_linear_kernel<2, 6, false, false, false>, dim3(rg16, mt), dim3(192), 0, stream, enable_pdl,
                            words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from);
  }
  return has_bias
      ? launch_kernel_pdl(draft_w4_hmma_linear_kernel<2, 3, false, true, false>, dim3(rg16, mt), dim3(96), 0, stream, enable_pdl,
                          words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from)
      : launch_kernel_pdl(draft_w4_hmma_linear_kernel<2, 3, false, false, false>, dim3(rg16, mt), dim3(96), 0, stream, enable_pdl,
                          words, scales, x_bf16, bias_bf16, out_bf16, out_f32, B, rows, cols, out_stride, logit_scale, vocab_mask_from);
}

inline cudaError_t launch_draft_w3_lmhead_k2304(
    const uint32_t *words, const uint32_t *scales,
    const uint16_t *x_bf16, uint16_t *out_bf16,
    int B, int rows, int out_stride, float logit_scale,
    bool enable_pdl, cudaStream_t stream)
{
  const int rg16 = (rows + 15) / 16;
  if (B <= 8) {
    return launch_kernel_pdl(
        draft_w3_lmhead_k2304_kernel<1, 3>, dim3(rg16, 1), dim3(96), 0, stream, enable_pdl,
        words, scales, x_bf16, out_bf16, B, rows, out_stride, logit_scale);
  }
  const int mt = (B + 15) / 16;
  return launch_kernel_pdl(
      draft_w3_lmhead_k2304_kernel<2, 3>, dim3(rg16, mt), dim3(96), 0, stream, enable_pdl,
      words, scales, x_bf16, out_bf16, B, rows, out_stride, logit_scale);
}

inline cudaError_t launch_draft_rnn_step_fused_w4(
    const uint32_t *rnn_q_words, const uint16_t *rnn_scales_f16, const uint16_t *rnn_bias_bf16,
    const uint16_t *state_bf16, const int64_t *prev_tokens, const uint16_t *markov_w1_bf16,
    const uint16_t *hidden_bf16, const uint16_t *f_rnn_bf16,
    uint16_t *new_state_bf16, uint16_t *latent_bf16,
    int B, int state_stride, int token_stride, int hidden_stride,
    bool l2_pin, bool enable_pdl, cudaStream_t stream)
{
  if (l2_pin) {
    return launch_kernel_pdl(
        draft_rnn_step_fused_w4_kernel<true>, dim3(kDraftMarkovRank, B), dim3(kDraftRnnGroups), 0, stream, enable_pdl,
        rnn_q_words, rnn_scales_f16, rnn_bias_bf16, state_bf16, prev_tokens, markov_w1_bf16,
        hidden_bf16, f_rnn_bf16, new_state_bf16, latent_bf16, state_stride, token_stride, hidden_stride);
  }
  return launch_kernel_pdl(
      draft_rnn_step_fused_w4_kernel<false>, dim3(kDraftMarkovRank, B), dim3(kDraftRnnGroups), 0, stream, enable_pdl,
      rnn_q_words, rnn_scales_f16, rnn_bias_bf16, state_bf16, prev_tokens, markov_w1_bf16,
      hidden_bf16, f_rnn_bf16, new_state_bf16, latent_bf16, state_stride, token_stride, hidden_stride);
}

inline cudaError_t launch_draft_rnn_step_fused_bf16(
    const uint16_t *rnn_w_bf16, const uint16_t *rnn_bias_bf16,
    const uint16_t *state_bf16, const int64_t *prev_tokens, const uint16_t *markov_w1_bf16,
    const uint16_t *hidden_bf16, const uint16_t *f_rnn_bf16,
    uint16_t *new_state_bf16, uint16_t *latent_bf16,
    int B, int state_stride, int token_stride, int hidden_stride,
    bool l2_pin, bool enable_pdl, cudaStream_t stream)
{
  if (l2_pin) {
    return launch_kernel_pdl(
        draft_rnn_step_fused_bf16_kernel<true>, dim3(kDraftMarkovRank, B), dim3(kDraftRnnGroups), 0, stream, enable_pdl,
        rnn_w_bf16, rnn_bias_bf16, state_bf16, prev_tokens, markov_w1_bf16,
        hidden_bf16, f_rnn_bf16, new_state_bf16, latent_bf16, state_stride, token_stride, hidden_stride);
  }
  return launch_kernel_pdl(
      draft_rnn_step_fused_bf16_kernel<false>, dim3(kDraftMarkovRank, B), dim3(kDraftRnnGroups), 0, stream, enable_pdl,
      rnn_w_bf16, rnn_bias_bf16, state_bf16, prev_tokens, markov_w1_bf16,
      hidden_bf16, f_rnn_bf16, new_state_bf16, latent_bf16, state_stride, token_stride, hidden_stride);
}

// Co-resident persistent launcher: queries exact device SM count & occupancy so it never deadlocks.
inline cudaError_t launch_draft_markov_walk_fused_w4(
    const MarkovWalkArgs &args,
    int max_part_slots,
    bool enable_pdl,
    cudaStream_t stream)
{
  if (args.out_predictions && (!args.est_slope || !args.est_intercepts)) return cudaErrorInvalidValue;
  const bool estimate = args.out_log_odds || args.out_predictions;
  if (estimate && !args.part_rest) return cudaErrorInvalidValue;
  const auto kernel = estimate ? draft_markov_walk_fused_w4_kernel<true>
                               : draft_markov_walk_fused_w4_kernel<false>;
  int dev = 0;
  int sm_count = 1;
  int blocks_per_sm = 1;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, 256, 0);
  const int per_sm = (blocks_per_sm > 3) ? 3 : ((blocks_per_sm < 1) ? 1 : blocks_per_sm);
  int num_ctas = sm_count * per_sm;
  if (num_ctas > max_part_slots) num_ctas = max_part_slots;
  if (num_ctas < 1) num_ctas = 1;
  return launch_kernel_pdl(
      kernel, dim3(num_ctas), dim3(256), 0, stream, enable_pdl, args);
}

#endif // __CUDACC__

} // namespace draft_engine
} // namespace sglang_trellis
