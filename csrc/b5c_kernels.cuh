// SPDX-License-Identifier: FSL-1.1-ALv2
// Standalone Blackwell/Hopper/Ampere (sm_80..sm_120) zero-extra-error CUDA kernels for
// 5-bit `block5/g32` (`b5c`) dense weights — dedicated per-regime kernels (zero shared compromises):
//   1. `unembed` / generic `B<=32` (`[rg16, cc4]`): zero-SMEM register-direct HMMA (1,323 GB/s at B=1).
//   2. `wo_ud` (`[rg8, cc4]`): genuine 8-row packed layout (0 extra VRAM bytes, 288 CTAs -> lights all
//      188 SMs, zero SHFL, zero atomics) with `m16n8k16` (`A=X[16], B=W[8]`) for B<=16 + fused
//      `wo_ud + attn_sconv`; non-fused large batches can use BM=256 instead of BM=64.
//   3. `kvqr` (`[rg16, cc4]` + vectorized 4-row/CTA BF16 sink): splits 24 sink rows across 6 coalesced
//      LDG.128 CTAs so the 110 KB sink never stalls the 536 packed CTAs.
//   4. Batched `B>32` (`unembed` / `kvqr`): M-parallel BM=128/256/512 GEMM. Each CTA
//      unpacks its weights once per M tile and double-buffers X in 32-token warp tiles.
//   5. Fused 1-launch `Inkling2Gate` (`router_linear + sigmoid + bias + top-8 + logsigmoid_renorm8`).
#pragma once

#include "trellis_common.cuh"
#include "trellis_moe_kernels.cuh"
#include <cstdlib>
#include <cstring>

namespace sglang_trellis {
namespace b5c {

// Per-(rg16, cc4) block sizes (16 output rows x 128 input cols = 4 chunks of 32 cols, 1,408 B):
constexpr int kB5cWordsPerBlock = 320;
constexpr int kB5cScalesPerBlock = 32;

// Per-(rg8, cc4) block sizes (8 output rows x 128 input cols = 4 chunks of 32 cols, 704 B exact!):
//   words:  [rg8_count, cc4_count, 160] uint32 (+0..127: 32 x uint4 w0..w3, +128..159: 32 x u32 w4)
//   scales: [rg8_count, cc4_count,  16] uint32 (tg*4 + c_sub -> half2(scale(2*tg, c), scale(2*tg+1, c)))
constexpr int kB5cRg8WordsPerBlock = 160;
constexpr int kB5cRg8ScalesPerBlock = 16;

// ---------------------------------------------------------------------------
// 1. Load-time OpenMP Swizzlers (`[rg16, cc4]` & `[rg8, cc4]`, 0 extra bytes)
// ---------------------------------------------------------------------------
inline void swizzle_b5c_hmma(
    const int8_t *numbers,
    const uint16_t *scales_f16,
    int rows,
    int cols,
    uint32_t *out_words,
    uint32_t *out_scales)
{
  const int rg16_count = (rows + 15) / 16;
  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;

  memset(out_words, 0, size_t(rg16_count) * cc4_count * kB5cWordsPerBlock * sizeof(uint32_t));
  memset(out_scales, 0, size_t(rg16_count) * cc4_count * kB5cScalesPerBlock * sizeof(uint32_t));

  auto pack_two_chunks_dual = [&](int r_lo, int r_hi, int tg, int c0, uint32_t out5[5]) {
    uint32_t w[5] = {0u, 0u, 0u, 0u, 0u};
    int bitpos = 0;
    for (int sub = 0; sub < 2; ++sub) {
      const int cc = c0 + sub;
      for (int kh = 0; kh < 2; ++kh) {
        const int k_base = cc * 32 + kh * 16;
        for (int p = 0; p < 4; ++p) {
          const int r = (p & 1) ? r_hi : r_lo;
          const int k = k_base + ((p >> 1) * 8) + 2 * tg;
          uint32_t u_ev = 16u;
          uint32_t u_od = 16u;
          if (r < rows && cc < chunks) {
            u_ev = static_cast<uint32_t>(static_cast<int>(numbers[size_t(r) * cols + k]) + 16) & 31u;
            u_od = static_cast<uint32_t>(static_cast<int>(numbers[size_t(r) * cols + k + 1]) + 16) & 31u;
          }
          const int wi = bitpos >> 4;
          const int bo = bitpos & 15;
          w[wi] |= ((u_ev << bo) & 0xFFFFu) | (((u_od << bo) & 0xFFFFu) << 16);
          if (bo + 5 > 16) {
            const int sh = 16 - bo;
            w[wi + 1] |= (u_ev >> sh) | ((u_od >> sh) << 16);
          }
          bitpos += 5;
        }
      }
    }
    for (int i = 0; i < 5; ++i) out5[i] = w[i];
  };

  #pragma omp parallel for schedule(static)
  for (int rg = 0; rg < rg16_count; ++rg) {
    for (int cc4 = 0; cc4 < cc4_count; ++cc4) {
      uint32_t *w_blk = out_words + (size_t(rg) * cc4_count + cc4) * kB5cWordsPerBlock;
      uint32_t *s_blk = out_scales + (size_t(rg) * cc4_count + cc4) * kB5cScalesPerBlock;
      for (int lane = 0; lane < 32; ++lane) {
        const int grp = lane >> 2;
        const int tg = lane & 3;
        const int r_lo = rg * 16 + grp;
        const int r_hi = r_lo + 8;

        const int c_sc = cc4 * 4 + tg;
        const uint16_t s_lo = (r_lo < rows && c_sc < chunks) ? scales_f16[size_t(r_lo) * chunks + c_sc] : 0u;
        const uint16_t s_hi = (r_hi < rows && c_sc < chunks) ? scales_f16[size_t(r_hi) * chunks + c_sc] : 0u;
        s_blk[lane] = uint32_t(s_lo) | (uint32_t(s_hi) << 16);

        uint32_t p01[5], p23[5];
        pack_two_chunks_dual(r_lo, r_hi, tg, cc4 * 4 + 0, p01);
        pack_two_chunks_dual(r_lo, r_hi, tg, cc4 * 4 + 2, p23);

        uint32_t *dst01 = w_blk + lane * 4;
        dst01[0] = p01[0]; dst01[1] = p01[1]; dst01[2] = p01[2]; dst01[3] = p01[3];
        uint32_t *dst23 = w_blk + 128 + lane * 4;
        dst23[0] = p23[0]; dst23[1] = p23[1]; dst23[2] = p23[2]; dst23[3] = p23[3];
        uint32_t *dst4 = w_blk + 256 + lane * 2;
        dst4[0] = p01[4]; dst4[1] = p23[4];
      }
    }
  }
}

// Genuine 8-row `[rg8, cc4]` swizzler for small-N projections (`wo_ud`: 288 CTAs > 188 SMs).
// Matches `m16n8k16.row.col` B-operand layout directly (`B = W[8 rows, 16 cols]`, `A = X[16 tok, 16 cols]`).
inline void swizzle_b5c_rg8(
    const int8_t *numbers,
    const uint16_t *scales_f16,
    int rows,
    int cols,
    uint32_t *out_words,
    uint32_t *out_scales)
{
  const int rg8_count = (rows + 7) / 8;
  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;

  memset(out_words, 0, size_t(rg8_count) * cc4_count * kB5cRg8WordsPerBlock * sizeof(uint32_t));
  memset(out_scales, 0, size_t(rg8_count) * cc4_count * kB5cRg8ScalesPerBlock * sizeof(uint32_t));

  #pragma omp parallel for schedule(static)
  for (int rg = 0; rg < rg8_count; ++rg) {
    for (int cc4 = 0; cc4 < cc4_count; ++cc4) {
      uint32_t *w_blk = out_words + (size_t(rg) * cc4_count + cc4) * kB5cRg8WordsPerBlock;
      uint32_t *s_blk = out_scales + (size_t(rg) * cc4_count + cc4) * kB5cRg8ScalesPerBlock;

      // Scales indexed by [tg * 4 + c_sub] -> half2(scale(2*tg, c_sub), scale(2*tg+1, c_sub)).
      for (int tg = 0; tg < 4; ++tg) {
        const int r0 = rg * 8 + 2 * tg;
        const int r1 = r0 + 1;
        for (int sub = 0; sub < 4; ++sub) {
          const int cc = cc4 * 4 + sub;
          const uint16_t s0 = (r0 < rows && cc < chunks) ? scales_f16[size_t(r0) * chunks + cc] : 0u;
          const uint16_t s1 = (r1 < rows && cc < chunks) ? scales_f16[size_t(r1) * chunks + cc] : 0u;
          s_blk[tg * 4 + sub] = uint32_t(s0) | (uint32_t(s1) << 16);
        }
      }

      // Weights: lane = (grp << 2) | tg, grp = row_in_8 (0..7), tg = col_pair (0..3).
      // 16 dual-half pairs per lane across 4 chunks x 2 kh x 2 k8 -> 5 uint32 words exact!
      for (int lane = 0; lane < 32; ++lane) {
        const int grp = lane >> 2;
        const int tg = lane & 3;
        const int r = rg * 8 + grp;
        uint32_t w[5] = {0u, 0u, 0u, 0u, 0u};
        int bitpos = 0;
        for (int sub = 0; sub < 4; ++sub) {
          const int cc = cc4 * 4 + sub;
          for (int kh = 0; kh < 2; ++kh) {
            for (int k8 = 0; k8 < 2; ++k8) {
              const int k = cc * 32 + kh * 16 + k8 * 8 + 2 * tg;
              uint32_t u_ev = 16u, u_od = 16u;
              if (r < rows && cc < chunks) {
                u_ev = static_cast<uint32_t>(static_cast<int>(numbers[size_t(r) * cols + k]) + 16) & 31u;
                u_od = static_cast<uint32_t>(static_cast<int>(numbers[size_t(r) * cols + k + 1]) + 16) & 31u;
              }
              const int wi = bitpos >> 4;
              const int bo = bitpos & 15;
              w[wi] |= ((u_ev << bo) & 0xFFFFu) | (((u_od << bo) & 0xFFFFu) << 16);
              if (bo + 5 > 16) {
                const int sh = 16 - bo;
                w[wi + 1] |= (u_ev >> sh) | ((u_od >> sh) << 16);
              }
              bitpos += 5;
            }
          }
        }
        uint32_t *d0 = w_blk + lane * 4;
        d0[0] = w[0]; d0[1] = w[1]; d0[2] = w[2]; d0[3] = w[3];
        w_blk[128 + lane] = w[4];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Register-Direct Dual-Half SIMD Unpack + SMEM Tile / LDMATRIX / HMMA Helpers
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

__device__ __forceinline__ void mma_bf16_m16n8k16(float4 &d, uint4 a, uint32_t b0, uint32_t b1) {
  mma_m16n8k16_bf16_portable(d.x, d.y, d.z, d.w, a.x, a.y, a.z, a.w, b0, b1);
}

__device__ __forceinline__ void b5c_cp_async_16b_zero(void *smem_dst, const void *gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(smem_addr), "l"(gmem_src), "r"(valid ? 16 : 0));
#else
  *static_cast<uint4 *>(smem_dst) = valid
      ? __ldg(static_cast<const uint4 *>(gmem_src))
      : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void b5c_ldmatrix_x4(uint4 &a, const void *smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
}

__device__ __forceinline__ void b5c_ldmatrix_x2(uint32_t &b0, uint32_t &b1, const void *smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(b0), "=r"(b1) : "r"(addr));
}

struct alignas(16) B5cTile32Swz {
  uint16_t data[32][32]; // 2,048 B
  __device__ __forceinline__ uint16_t *chunk8(int r, int c) {
    return &data[r][(c ^ ((r >> 1) & 3)) * 8];
  }
  __device__ __forceinline__ const uint16_t *chunk8(int r, int c) const {
    return &data[r][(c ^ ((r >> 1) & 3)) * 8];
  }
};

struct alignas(16) B5cTile16Swz {
  uint16_t data[16][32]; // 1,024 B
  __device__ __forceinline__ uint16_t *chunk8(int r, int c) {
    return &data[r][(c ^ ((r >> 1) & 3)) * 8];
  }
  __device__ __forceinline__ const uint16_t *chunk8(int r, int c) const {
    return &data[r][(c ^ ((r >> 1) & 3)) * 8];
  }
};

__device__ __forceinline__ void unpack_dual_chunk0(
    uint32_t w0, uint32_t w1, uint32_t w2, uint4 &a0, uint4 &a1)
{
  a0.x = u5_dual_to_bf16x2(w0);
  a0.y = u5_dual_to_bf16x2(w0 >> 5);
  a0.z = u5_dual_to_bf16x2(w0 >> 10);
  a0.w = u5_dual_to_bf16x2(__byte_perm(w0, w1, 0x6341u) >> 7);
  a1.x = u5_dual_to_bf16x2(w1 >> 4);
  a1.y = u5_dual_to_bf16x2(w1 >> 9);
  a1.z = u5_dual_to_bf16x2(__byte_perm(w1, w2, 0x6341u) >> 6);
  a1.w = u5_dual_to_bf16x2(w2 >> 3);
}

__device__ __forceinline__ void unpack_dual_chunk1(
    uint32_t w2, uint32_t w3, uint32_t w4, uint4 &a2, uint4 &a3)
{
  a2.x = u5_dual_to_bf16x2(w2 >> 8);
  a2.y = u5_dual_to_bf16x2(__byte_perm(w2, w3, 0x6341u) >> 5);
  a2.z = u5_dual_to_bf16x2(w3 >> 2);
  a2.w = u5_dual_to_bf16x2(w3 >> 7);
  a3.x = u5_dual_to_bf16x2(__byte_perm(w3, w4, 0x6341u) >> 4);
  a3.y = u5_dual_to_bf16x2(w4 >> 1);
  a3.z = u5_dual_to_bf16x2(w4 >> 6);
  a3.w = u5_dual_to_bf16x2(w4 >> 11);
}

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

template <int M_GROUPS, bool B1_ONLY = false>
__device__ __forceinline__ void hmma_2chunks_l1x(
    uint4 w0123, uint32_t w4,
    uint32_t sc_lane_pair, int c_sub_base,
    const uint16_t *__restrict__ x_bf16,
    int b_base, int B, int cols, int c0,
    float4 acc[M_GROUPS])
{
  uint4 a0, a1;
  unpack_dual_chunk0(w0123.x, w0123.y, w0123.z, a0, a1);
  hmma_1chunk_l1x<M_GROUPS, B1_ONLY>(a0, a1, sc_lane_pair, c_sub_base + 0, x_bf16, b_base, B, cols, c0, acc);
  unpack_dual_chunk1(w0123.z, w0123.w, w4, a0, a1);
  hmma_1chunk_l1x<M_GROUPS, B1_ONLY>(a0, a1, sc_lane_pair, c_sub_base + 1, x_bf16, b_base, B, cols, c0 + 1, acc);
}

// Prefetch one [32 tok, 32 cols] BF16 tile for 1 warp via 4 coalesced cp.async.16B / lane.
__device__ __forceinline__ void prefetch_tile32_warp(
    B5cTile32Swz &sx, const uint16_t *__restrict__ x_bf16,
    int m_warp, int B, int cols, int cc, int chunks, int lane)
{
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = i * 32 + lane;
    const int r = idx >> 2;
    const int c8 = idx & 3;
    const int tok = m_warp + r;
    const bool valid = (tok < B) && (cc < chunks);
    const uint16_t *src = x_bf16 + size_t(valid ? tok : 0) * cols + (valid ? (cc * 32 + c8 * 8) : 0);
    b5c_cp_async_16b_zero(sx.chunk8(r, c8), src, valid);
  }
}

// Prefetch one [16 tok, 32 cols] BF16 tile for 1 warp via 2 coalesced cp.async.16B / lane.
__device__ __forceinline__ void prefetch_tile16_warp(
    B5cTile16Swz &sx, const uint16_t *__restrict__ x_bf16,
    int m_warp, int B, int cols, int cc, int chunks, int lane)
{
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = i * 32 + lane;
    const int r = idx >> 2;
    const int c8 = idx & 3;
    const int tok = m_warp + r;
    const bool valid = (tok < B) && (cc < chunks);
    const uint16_t *src = x_bf16 + size_t(valid ? tok : 0) * cols + (valid ? (cc * 32 + c8 * 8) : 0);
    b5c_cp_async_16b_zero(sx.chunk8(r, c8), src, valid);
  }
}

#endif // __CUDA_ARCH__ >= 750

// RG16 MMA returns two rows and two tokens per lane. Without a swizzle,
// the four lanes within a group write 32 words apart (one bank). Fold
// token-pair bits into bank bits 3:4. Reads still span 32 distinct banks.
__device__ __forceinline__ int rg16_red_index(int tok, int row)
{
  return (tok * 16 + row) ^ ((tok & 6) << 2);
}

// ---------------------------------------------------------------------------
// 3. Low-M / Mid-M `rg16` b5c Linear Kernel (B <= 32; unembed B=1 hits 1,323 GB/s!)
// ---------------------------------------------------------------------------
template <int M_GROUPS, int K_WARPS, bool L2_LAST, bool B1_ONLY = false>
__global__ __launch_bounds__(K_WARPS * 32, (M_GROUPS > 1 ? (K_WARPS > 3 ? 2 : 4) : (K_WARPS >= 6 ? 4 : 8)))
void b5c_hmma_linear_kernel(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    uint16_t *__restrict__ out_bf16,
    float *__restrict__ out_f32,
    int B, int rows, int cols, float softcap_val, int vocab_mask_from)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int rg = blockIdx.x;
  const int mt = blockIdx.y;
  const int m0 = mt * (M_GROUPS * 8);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;
  const uint32_t *w_rg = words + size_t(rg) * cc4_count * kB5cWordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * cc4_count * kB5cScalesPerBlock;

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

  float4 acc[M_GROUPS];
  #pragma unroll
  for (int mg = 0; mg < M_GROUPS; ++mg) acc[mg] = {0.0f, 0.0f, 0.0f, 0.0f};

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
    hmma_2chunks_l1x<M_GROUPS, B1_ONLY>(w01, w4p.x, sc_p, 0, x_bf16, m0, B, cols, c4 * 4 + 0, acc);
    if (c4 * 4 + 2 < chunks) {
      hmma_2chunks_l1x<M_GROUPS, B1_ONLY>(w23, w4p.y, sc_p, 2, x_bf16, m0, B, cols, c4 * 4 + 2, acc);
    }
    w01 = nw01; w23 = nw23; w4p = nw4p; sc_p = nsc_p;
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
        if (softcap_val > 0.0f) s = tanhf(s / softcap_val) * softcap_val;
        if (vocab_mask_from > 0 && gr >= vocab_mask_from) s = -INFINITY;
        if (out_f32) out_f32[gr] = s;
        else         out_bf16[gr] = f32_to_bf16(s);
      }
    }
  } else {
    __shared__ float s_red[K_WARPS][M_GROUPS * 8 * 16];
    #pragma unroll
    for (int mg = 0; mg < M_GROUPS; ++mg) {
      const int t0 = mg * 8 + 2 * tg;
      s_red[warp][rg16_red_index(t0, grp)]         = acc[mg].x;
      s_red[warp][rg16_red_index(t0 + 1, grp)]     = acc[mg].y;
      s_red[warp][rg16_red_index(t0, grp + 8)]     = acc[mg].z;
      s_red[warp][rg16_red_index(t0 + 1, grp + 8)] = acc[mg].w;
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
      for (int w = 0; w < K_WARPS; ++w) s += s_red[w][rg16_red_index(tok_local, r_local)];
      if (softcap_val > 0.0f) s = tanhf(s / softcap_val) * softcap_val;
      if (vocab_mask_from > 0 && gr >= vocab_mask_from) s = -INFINITY;
      const int gm = m0 + tok_local;
      if (out_f32) out_f32[size_t(gm) * rows + gr] = s;
      else         out_bf16[size_t(gm) * rows + gr] = f32_to_bf16(s);
    }
  }
#endif
}

// 3B. Low-M `rg16` b5c Linear + Fused Static sconv4 Decode (`wo_ud` 1.44x-1.53x faster than rg8!).
template <int M_GROUPS, int K_WARPS, bool L2_LAST, bool B1_ONLY = false>
__global__ __launch_bounds__(K_WARPS * 32, (M_GROUPS > 1 ? (K_WARPS > 3 ? 2 : 4) : (K_WARPS >= 6 ? 4 : 8)))
void b5c_hmma_linear_sconv4_kernel(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    Sconv4DecodeArgs sconv,
    uint16_t *__restrict__ out_bf16,
    int B, int rows, int cols)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int rg = blockIdx.x;
  const int mt = blockIdx.y;
  const int m0 = mt * (M_GROUPS * 8);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;
  const uint32_t *w_rg = words + size_t(rg) * cc4_count * kB5cWordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * cc4_count * kB5cScalesPerBlock;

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

  float4 acc[M_GROUPS];
  #pragma unroll
  for (int mg = 0; mg < M_GROUPS; ++mg) acc[mg] = {0.0f, 0.0f, 0.0f, 0.0f};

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
    hmma_2chunks_l1x<M_GROUPS, B1_ONLY>(w01, w4p.x, sc_p, 0, x_bf16, m0, B, cols, c4 * 4 + 0, acc);
    if (c4 * 4 + 2 < chunks) {
      hmma_2chunks_l1x<M_GROUPS, B1_ONLY>(w23, w4p.y, sc_p, 2, x_bf16, m0, B, cols, c4 * 4 + 2, acc);
    }
    w01 = nw01; w23 = nw23; w4p = nw4p; sc_p = nsc_p;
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
        const float conv_v = apply_static_sconv4_decode(sconv, 0, gr, f32_to_bf16(s));
        out_bf16[gr] = f32_to_bf16(conv_v);
      }
    }
  } else {
    __shared__ float s_red[K_WARPS][M_GROUPS * 8 * 16];
    #pragma unroll
    for (int mg = 0; mg < M_GROUPS; ++mg) {
      const int t0 = mg * 8 + 2 * tg;
      s_red[warp][rg16_red_index(t0, grp)]         = acc[mg].x;
      s_red[warp][rg16_red_index(t0 + 1, grp)]     = acc[mg].y;
      s_red[warp][rg16_red_index(t0, grp + 8)]     = acc[mg].z;
      s_red[warp][rg16_red_index(t0 + 1, grp + 8)] = acc[mg].w;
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
      for (int w = 0; w < K_WARPS; ++w) s += s_red[w][rg16_red_index(tok_local, r_local)];
      const int gm = m0 + tok_local;
      const float conv_v = apply_static_sconv4_decode(sconv, gm, gr, f32_to_bf16(s));
      out_bf16[size_t(gm) * rows + gr] = f32_to_bf16(conv_v);
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 4. M-parallel RG16 GEMM (B > 32).
// ---------------------------------------------------------------------------
// Each warp owns both X buffers. With two parts the pipeline runs
// (cc, first) -> (cc, second) -> (cc+1, first), keeping W in registers.
// The caller syncs the warp after ldmatrix before we reuse that buffer.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
template <int PARTS, class Tile, int WARPS>
__device__ __forceinline__ const Tile &mpar_x_stage(
    Tile (&sx)[2][WARPS], const uint16_t *x, int m_warp, int B, int cols,
    int cc, int chunks, int part, int warp, int lane)
{
  constexpr int TILE_M = sizeof(Tile) == sizeof(B5cTile32Swz) ? 32 : 16;
  const int cur = (cc * PARTS + part) & 1;
  const int next_cc = cc + (part + 1 == PARTS);
  if (next_cc < chunks) {
    const int next_m = (part + 1 == PARTS) ? m_warp : m_warp + TILE_M;
    if constexpr (TILE_M == 32)
      prefetch_tile32_warp(sx[cur ^ 1][warp], x, next_m, B, cols, next_cc, chunks, lane);
    else
      prefetch_tile16_warp(sx[cur ^ 1][warp], x, next_m, B, cols, next_cc, chunks, lane);
    cp_async_commit_portable();
    cp_async_wait_portable<1>();
  } else {
    cp_async_wait_portable<0>();
  }
  __syncwarp();
  return sx[cur][warp];
}
#endif

// Keep the accumulator at most 32 floats/lane. BN4 trades half the
// tokens per warp for twice as many output rows, reusing each X fragment.
template <int BN_RG16, int BM>
constexpr int kMparThreads = BN_RG16 == 4 ? 2 * BM : (BM == 128 ? 128 : 256);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
template <int BN_RG16, bool L2_LAST, int BM, bool KVQR, class Tile, int WARPS>
__device__ __forceinline__ void mpar_rg16(
    Tile (&s_x)[2][WARPS], int packed_rg16,
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    uint16_t *__restrict__ out_bf16,
    float *__restrict__ out_f32,
    int B, int rows, int cols, float softcap_val, int vocab_mask_from)
{
  constexpr int TILE_M = BN_RG16 == 4 ? 16 : 32;
  constexpr int MG = TILE_M / 8;
  constexpr int PARTS = BM / (TILE_M * WARPS);
  static_assert(BM == TILE_M * WARPS * PARTS && WARPS >= 2 * BN_RG16);
  __shared__ uint4 s_a0[BN_RG16][4][32];           //  2,048 * BN_RG16 B (0-conflict lane-indexed)
  __shared__ uint4 s_a1[BN_RG16][4][32];           //  2,048 * BN_RG16 B
  // BM256 x BN4 uses exactly 48 KiB for X + weights. Only the scale
  // table needs the per-block dynamic shared memory opt-in.
  uint32_t (*s_sc)[4][8];
  if constexpr (BN_RG16 == 4 && BM == 256) {
    extern __shared__ uint32_t b5c_dyn_sc[][4][8];
    s_sc = b5c_dyn_sc;
  } else {
    __shared__ uint32_t scales_smem[BN_RG16][4][8];
    s_sc = scales_smem;
  }

  const int rg_base = int(blockIdx.x) * BN_RG16;
  const int mt = int(blockIdx.y);
  const int m0 = mt * BM;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int tg = lane & 3;
  const int m_warp = m0 + warp * (TILE_M * PARTS);

  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;
  const int rg16_total = KVQR ? packed_rg16 : (rows + 15) / 16;

  // Early-prologue PDL: prefetch chunk 0 of W before pdl_wait().
  auto load_half_cc4 = [&](int n_sub, int half_idx, int c4, uint4 &w_out, uint32_t &w4_out, uint32_t &sc_out) {
    const int rg = rg_base + n_sub;
    if ((KVQR || rg < rg16_total) && c4 < cc4_count) {
      const uint32_t *wb = words + (size_t(rg) * cc4_count + c4) * kB5cWordsPerBlock;
      w_out = ld_w_v4<L2_LAST>(wb + half_idx * 128 + lane * 4);
      const uint2 w4p = ld_w_v2<L2_LAST>(wb + 256 + lane * 2);
      w4_out = (half_idx == 0) ? w4p.x : w4p.y;
      if (half_idx == 0) {
        sc_out = ld_w_u32<L2_LAST>(scales + (size_t(rg) * cc4_count + c4) * kB5cScalesPerBlock + lane);
      }
    }
  };

  // Each pair of warps unpacks one RG16. All eight warps unpack at BM128 x BN4.
  const int my_nsub = warp >> 1;
  const int my_half = warp & 1;
  const bool do_unpack = (my_nsub < BN_RG16);

  uint4 w_cur{};
  uint32_t w4_cur = 0u, sc_cur = 0u;
  if (do_unpack && cc4_count > 0) load_half_cc4(my_nsub, my_half, 0, w_cur, w4_cur, sc_cur);

  pdl_wait();
  pdl_launch_dependents();

  float4 acc[BN_RG16][MG * PARTS];
  #pragma unroll
  for (int n = 0; n < BN_RG16; ++n)
    #pragma unroll
    for (int mg = 0; mg < MG * PARTS; ++mg) acc[n][mg] = {0.0f, 0.0f, 0.0f, 0.0f};

  // Prime X tile 0 (`cc = 0`).
  if (cc4_count > 0) {
    if constexpr (TILE_M == 16)
      prefetch_tile16_warp(s_x[0][warp], x_bf16, m_warp, B, cols, 0, chunks, lane);
    else
      prefetch_tile32_warp(s_x[0][warp], x_bf16, m_warp, B, cols, 0, chunks, lane);
    cp_async_commit_portable();
  }

  #pragma unroll 1
  for (int c4 = 0; c4 < cc4_count; ++c4) {
    // Unpack current cc4's 4 chunks into s_a0/s_a1/s_sc across warps in parallel!
    if (do_unpack) {
      uint4 a0, a1;
      unpack_dual_chunk0(w_cur.x, w_cur.y, w_cur.z, a0, a1);
      s_a0[my_nsub][my_half * 2 + 0][lane] = a0;
      s_a1[my_nsub][my_half * 2 + 0][lane] = a1;
      unpack_dual_chunk1(w_cur.z, w_cur.w, w4_cur, a0, a1);
      s_a0[my_nsub][my_half * 2 + 1][lane] = a0;
      s_a1[my_nsub][my_half * 2 + 1][lane] = a1;
      if (my_half == 0) s_sc[my_nsub][tg][grp] = sc_cur;
    }
    // Prefetch next cc4's weights while warps sync.
    uint4 w_nxt{};
    uint32_t w4_nxt = 0u, sc_nxt = 0u;
    if (do_unpack && c4 + 1 < cc4_count) load_half_cc4(my_nsub, my_half, c4 + 1, w_nxt, w4_nxt, sc_nxt);
    __syncthreads();

    #pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
      const int cc = c4 * 4 + sub;
      if (cc >= chunks) break;
      uint4 a0_v[BN_RG16], a1_v[BN_RG16];
      float2 sc_v[BN_RG16];
      #pragma unroll
      for (int n = 0; n < BN_RG16; ++n) {
        a0_v[n] = s_a0[n][sub][lane];
        a1_v[n] = s_a1[n][sub][lane];
        sc_v[n] = f16x2_to_f32x2(s_sc[n][sub][grp]);
      }
      #pragma unroll
      for (int part = 0; part < PARTS; ++part) {
        const auto &sx = mpar_x_stage<PARTS>(s_x, x_bf16, m_warp, B, cols, cc, chunks, part, warp, lane);
        const int r_b = lane & 7;
        const int c8_b = lane >> 3;
        #pragma unroll
        for (int mg = 0; mg < MG; ++mg) {
          uint4 bx;
          b5c_ldmatrix_x4(bx, sx.chunk8(mg * 8 + r_b, c8_b));
          #pragma unroll
          for (int n = 0; n < BN_RG16; ++n) {
            float4 t = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_bf16_m16n8k16(t, a0_v[n], bx.x, bx.y);
            mma_bf16_m16n8k16(t, a1_v[n], bx.z, bx.w);
            acc[n][part * MG + mg].x = fmaf(t.x, sc_v[n].x, acc[n][part * MG + mg].x);
            acc[n][part * MG + mg].y = fmaf(t.y, sc_v[n].x, acc[n][part * MG + mg].y);
            acc[n][part * MG + mg].z = fmaf(t.z, sc_v[n].y, acc[n][part * MG + mg].z);
            acc[n][part * MG + mg].w = fmaf(t.w, sc_v[n].y, acc[n][part * MG + mg].w);
          }
        }
        __syncwarp();
      }
    }
    w_cur = w_nxt; w4_cur = w4_nxt; sc_cur = sc_nxt;
    if (c4 + 1 < cc4_count) __syncthreads();
  }

  // Each X buffer fits TILE_M x 16 floats, one transposed RG16 at a time.
  unsigned store_grp = grp;
  if constexpr (KVQR && BM == 512) {
    // Don't carry grp across the whole kernel under the two-CTA register cap.
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(store_grp));
    store_grp >>= 2;
  }
  #pragma unroll
  for (int part = 0; part < PARTS; ++part) {
    const int m_part = m_warp + part * TILE_M;
    const int left_m = (B - m_part < TILE_M) ? (B - m_part) : TILE_M;
    if (left_m <= 0) return;
    float (*s_epi)[16] = reinterpret_cast<float (*)[16]>(&s_x[0][warp]);
    #pragma unroll
    for (int n = 0; n < BN_RG16; ++n) {
      const int rg = rg_base + n;
      if (!KVQR && rg >= rg16_total) break;
      #pragma unroll
      for (int mg = 0; mg < MG; ++mg) {
        const int t0 = mg * 8 + 2 * tg;
        s_epi[t0][store_grp]     = acc[n][part * MG + mg].x;
        s_epi[t0 + 1][store_grp] = acc[n][part * MG + mg].y;
        s_epi[t0][store_grp + 8] = acc[n][part * MG + mg].z;
        s_epi[t0 + 1][store_grp + 8] = acc[n][part * MG + mg].w;
      }
      __syncwarp();
      const int total_elems = left_m * 16;
      for (int idx = lane; idx < total_elems; idx += 32) {
        const int tl = idx >> 4;
        const int rl = idx & 15;
        const int gr = rg * 16 + rl;
        if (!KVQR && gr >= rows) continue;
        float v = s_epi[tl][rl];
        if (softcap_val > 0.0f) v = tanhf(v / softcap_val) * softcap_val;
        if (vocab_mask_from > 0 && gr >= vocab_mask_from) v = -INFINITY;
        const int gm = m_part + tl;
        if (out_f32) out_f32[size_t(gm) * rows + gr] = v;
        else         out_bf16[size_t(gm) * rows + gr] = f32_to_bf16(v);
      }
      __syncwarp();
    }
  }
}
#endif

template <int BN_RG16, bool L2_LAST, int BM>
__global__ __launch_bounds__((kMparThreads<BN_RG16, BM>), (512 / kMparThreads<BN_RG16, BM>))
void b5c_hmma_mpar_linear_kernel(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    uint16_t *__restrict__ out_bf16,
    float *__restrict__ out_f32,
    int B, int rows, int cols, float softcap_val, int vocab_mask_from)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int WARPS = kMparThreads<BN_RG16, BM> / 32;
  if constexpr (BN_RG16 == 4) {
    __shared__ B5cTile16Swz s_x[2][WARPS];
    mpar_rg16<BN_RG16, L2_LAST, BM, false>(s_x, 0, words, scales, x_bf16,
        out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
  } else {
    __shared__ B5cTile32Swz s_x[2][WARPS];
    mpar_rg16<BN_RG16, L2_LAST, BM, false>(s_x, 0, words, scales, x_bf16,
        out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
  }
#endif
}

// ---------------------------------------------------------------------------
// 5. Dedicated `RG8` Kernels for `wo_ud` (288 CTAs > 188 SMs, 0 SHFL, 0 Atomics!)
// ---------------------------------------------------------------------------
// 5A. Low-M B <= 16 (`A = X[16, 16]`, `B = W[8, 16]`, K_WARPS=6, optional fused static sconv4!).
template <bool FUSED_SCONV, int K_WARPS, bool L2_LAST, bool B1_ONLY = false>
__global__ __launch_bounds__(K_WARPS * 32, 6) void b5c_rg8_lowm_kernel(
    const uint32_t *__restrict__ words,   // [rg8_count, cc4_count, 160]
    const uint32_t *__restrict__ scales,  // [rg8_count, cc4_count, 16]
    const uint16_t *__restrict__ x_bf16,  // [B, cols]
    Sconv4DecodeArgs sconv,               // used when FUSED_SCONV
    uint16_t *__restrict__ out_bf16,      // [B, rows]
    float *__restrict__ out_f32,          // [B, rows] (used when !FUSED_SCONV)
    int B, int rows, int cols, float softcap_val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int rg = int(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2; // 0..7
  const int tg = lane & 3;   // 0..3

  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;
  const uint32_t *w_rg = words + size_t(rg) * cc4_count * kB5cRg8WordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * cc4_count * kB5cRg8ScalesPerBlock;

  // Early-prologue weight prefetch BEFORE pdl_wait().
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

  float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  const bool v_lo = B1_ONLY ? (grp == 0) : (grp < B);
  const bool v_hi = B1_ONLY ? false : (grp + 8 < B);
  const uint16_t *x_lo = x_bf16 + (B1_ONLY ? size_t(0) : (size_t(v_lo ? grp : 0) * cols));
  const uint16_t *x_hi = x_bf16 + (B1_ONLY ? size_t(0) : (size_t(v_hi ? (grp + 8) : 0) * cols));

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
    if constexpr (!B1_ONLY) {
      if (v_hi) {
        a0.y = __ldg(reinterpret_cast<const uint32_t *>(x_hi + col + 0));
        a0.w = __ldg(reinterpret_cast<const uint32_t *>(x_hi + col + 8));
        a1.y = __ldg(reinterpret_cast<const uint32_t *>(x_hi + col + 16));
        a1.w = __ldg(reinterpret_cast<const uint32_t *>(x_hi + col + 24));
      }
    }
    float4 t = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_bf16_m16n8k16(t, a0, b_q.x, b_q.y);
    mma_bf16_m16n8k16(t, a1, b_q.z, b_q.w);
    acc.x = fmaf(t.x, sc.x, acc.x);
    acc.y = fmaf(t.y, sc.y, acc.y);
    if constexpr (!B1_ONLY) {
      acc.z = fmaf(t.z, sc.x, acc.z);
      acc.w = fmaf(t.w, sc.y, acc.w);
    }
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

  if constexpr (B1_ONLY) {
    __shared__ float s_red1[K_WARPS][8];
    if (grp == 0) {
      s_red1[warp][2 * tg]     = acc.x;
      s_red1[warp][2 * tg + 1] = acc.y;
    }
    __syncthreads();
    if (tid < 8) {
      const int gr = rg * 8 + tid;
      if (gr < rows) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < K_WARPS; ++w) s += s_red1[w][tid];
        if constexpr (FUSED_SCONV) {
          const float conv_v = apply_static_sconv4_decode(sconv, 0, gr, f32_to_bf16(s));
          out_bf16[gr] = f32_to_bf16(conv_v);
        } else {
          if (softcap_val > 0.0f) s = tanhf(s / softcap_val) * softcap_val;
          if (out_f32) out_f32[gr] = s;
          else         out_bf16[gr] = f32_to_bf16(s);
        }
      }
    }
  } else {
    __shared__ float s_red[K_WARPS][16][8]; // 3,072 B
    s_red[warp][grp][2 * tg]         = acc.x;
    s_red[warp][grp][2 * tg + 1]     = acc.y;
    s_red[warp][grp + 8][2 * tg]     = acc.z;
    s_red[warp][grp + 8][2 * tg + 1] = acc.w;
    __syncthreads();

    const int total_elems = B * 8;
    for (int idx = tid; idx < total_elems; idx += K_WARPS * 32) {
      const int tok = idx >> 3;
      const int rl = idx & 7;
      const int gr = rg * 8 + rl;
      if (gr >= rows) continue;
      float s = 0.0f;
      #pragma unroll
      for (int w = 0; w < K_WARPS; ++w) s += s_red[w][tok][rl];
      if constexpr (FUSED_SCONV) {
        const float conv_v = apply_static_sconv4_decode(sconv, tok, gr, f32_to_bf16(s));
        out_bf16[size_t(tok) * rows + gr] = f32_to_bf16(conv_v);
      } else {
        if (softcap_val > 0.0f) s = tanhf(s / softcap_val) * softcap_val;
        if (out_f32) out_f32[size_t(tok) * rows + gr] = s;
        else         out_bf16[size_t(tok) * rows + gr] = f32_to_bf16(s);
      }
    }
  }
#endif
}

// 5B. Batched B > 16 M-Parallel `RG8` GEMM (BM=64, 4 warps x 16 tok, 576 CTAs at B=128, 1x W pass!).
template <bool FUSED_SCONV, bool L2_LAST>
__global__ __launch_bounds__(128, 6) void b5c_rg8_mpar_kernel(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    Sconv4DecodeArgs sconv,
    uint16_t *__restrict__ out_bf16,
    float *__restrict__ out_f32,
    int B, int rows, int cols, float softcap_val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  __shared__ B5cTile16Swz s_x[2][4];    // 8,192 B (double-buffered per warp)
  __shared__ uint4 s_b[4][32];          // 2,048 B (4 chunks of rg8 unpacked B operands)
  __shared__ uint32_t s_sc[4][4];       //    64 B ([sub][tg])

  const int rg = int(blockIdx.x);
  const int mt = int(blockIdx.y);
  const int m0 = mt * 64;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int tg = lane & 3;
  const int m_warp = m0 + warp * 16;

  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;
  const uint32_t *w_rg = words + size_t(rg) * cc4_count * kB5cRg8WordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * cc4_count * kB5cRg8ScalesPerBlock;

  uint4 w_cur{};
  uint32_t w4_cur = 0u, sc_cur = 0u;
  if (warp < 2 && cc4_count > 0) {
    const uint32_t *wb = w_rg;
    w_cur = ld_w_v4<L2_LAST>(wb + lane * 4);
    if (warp == 1) w4_cur = ld_w_u32<L2_LAST>(wb + 128 + lane);
    if (warp == 0 && lane < 16) sc_cur = ld_w_u32<L2_LAST>(s_rg + lane);
  }

  pdl_wait();
  pdl_launch_dependents();

  float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  if (cc4_count > 0) {
    prefetch_tile16_warp(s_x[0][warp], x_bf16, m_warp, B, cols, 0, chunks, lane);
    cp_async_commit_portable();
  }

  #pragma unroll 1
  for (int c4 = 0; c4 < cc4_count; ++c4) {
    if (warp == 0) {
      uint4 b0, b1;
      unpack_dual_chunk0(w_cur.x, w_cur.y, w_cur.z, b0, b1);
      s_b[0][lane] = b0;
      s_b[1][lane] = b1;
      if (lane < 16) s_sc[lane & 3][lane >> 2] = sc_cur;
    } else if (warp == 1) {
      uint4 b2, b3;
      unpack_dual_chunk1(w_cur.z, w_cur.w, w4_cur, b2, b3);
      s_b[2][lane] = b2;
      s_b[3][lane] = b3;
    }
    uint4 w_nxt{};
    uint32_t w4_nxt = 0u, sc_nxt = 0u;
    if (warp < 2 && c4 + 1 < cc4_count) {
      const uint32_t *nwb = w_rg + size_t(c4 + 1) * kB5cRg8WordsPerBlock;
      w_nxt = ld_w_v4<L2_LAST>(nwb + lane * 4);
      if (warp == 1) w4_nxt = ld_w_u32<L2_LAST>(nwb + 128 + lane);
      if (warp == 0 && lane < 16) sc_nxt = ld_w_u32<L2_LAST>(s_rg + size_t(c4 + 1) * kB5cRg8ScalesPerBlock + lane);
    }
    __syncthreads();

    #pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
      const int cc = c4 * 4 + sub;
      const int buf_cur = sub & 1;
      const int buf_nxt = buf_cur ^ 1;
      if (cc + 1 < chunks) {
        prefetch_tile16_warp(s_x[buf_nxt][warp], x_bf16, m_warp, B, cols, cc + 1, chunks, lane);
        cp_async_commit_portable();
        cp_async_wait_portable<1>();
      } else {
        cp_async_wait_portable<0>();
      }
      __syncwarp();

      if (cc < chunks) {
        const uint4 b_q = s_b[sub][lane];
        const float2 sc = f16x2_to_f32x2(s_sc[sub][tg]);
        const B5cTile16Swz &sx = s_x[buf_cur][warp];
        const int r_a = lane & 15;
        const int c_a = lane >> 4;
        uint4 a0, a1;
        b5c_ldmatrix_x4(a0, sx.chunk8(r_a, 0 + c_a));
        b5c_ldmatrix_x4(a1, sx.chunk8(r_a, 2 + c_a));
        float4 t = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_bf16_m16n8k16(t, a0, b_q.x, b_q.y);
        mma_bf16_m16n8k16(t, a1, b_q.z, b_q.w);
        acc.x = fmaf(t.x, sc.x, acc.x);
        acc.y = fmaf(t.y, sc.y, acc.y);
        acc.z = fmaf(t.z, sc.x, acc.z);
        acc.w = fmaf(t.w, sc.y, acc.w);
      }
      __syncwarp();
    }
    w_cur = w_nxt; w4_cur = w4_nxt; sc_cur = sc_nxt;
    if (c4 + 1 < cc4_count) __syncthreads();
  }

  const int left_m = (B - m_warp < 16) ? (B - m_warp) : 16;
  if (left_m <= 0) return;
  float (*s_epi)[8] = reinterpret_cast<float (*)[8]>(&s_x[0][warp]);
  s_epi[grp][2 * tg]         = acc.x;
  s_epi[grp][2 * tg + 1]     = acc.y;
  s_epi[grp + 8][2 * tg]     = acc.z;
  s_epi[grp + 8][2 * tg + 1] = acc.w;
  __syncwarp();

  const int total_elems = left_m * 8;
  for (int idx = lane; idx < total_elems; idx += 32) {
    const int tl = idx >> 3;
    const int rl = idx & 7;
    const int gr = rg * 8 + rl;
    if (gr >= rows) continue;
    const int gm = m_warp + tl;
    float v = s_epi[tl][rl];
    if constexpr (FUSED_SCONV) {
      const float conv_v = apply_static_sconv4_decode(sconv, gm, gr, f32_to_bf16(v));
      out_bf16[size_t(gm) * rows + gr] = f32_to_bf16(conv_v);
    } else {
      if (softcap_val > 0.0f) v = tanhf(v / softcap_val) * softcap_val;
      if (out_f32) out_f32[size_t(gm) * rows + gr] = v;
      else         out_bf16[size_t(gm) * rows + gr] = f32_to_bf16(v);
    }
  }
#endif
}

// Keep BM64 (also used at 17..32 tokens) separate. Large non-sconv batches
// reuse each RG8 fragment across two 16-token X tiles per warp.
template <bool L2_LAST>
__global__ __launch_bounds__(256, 4) void b5c_rg8_mpar_256_kernel(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    uint16_t *__restrict__ out_bf16,
    float *__restrict__ out_f32,
    int B, int rows, int cols, float softcap_val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int WARPS = 8, PARTS = 2;
  __shared__ B5cTile16Swz s_x[2][WARPS];
  __shared__ uint4 s_b[4][32];          // 2,048 B (4 chunks of rg8 unpacked B operands)
  __shared__ uint32_t s_sc[4][4];       //    64 B ([sub][tg])

  const int rg = int(blockIdx.x);
  const int mt = int(blockIdx.y);
  const int m0 = mt * 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int tg = lane & 3;
  const int m_warp = m0 + warp * (16 * PARTS);

  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;
  const uint32_t *w_rg = words + size_t(rg) * cc4_count * kB5cRg8WordsPerBlock;
  const uint32_t *s_rg = scales + size_t(rg) * cc4_count * kB5cRg8ScalesPerBlock;

  uint4 w_cur{};
  uint32_t w4_cur = 0u, sc_cur = 0u;
  if (warp < 2 && cc4_count > 0) {
    const uint32_t *wb = w_rg;
    w_cur = ld_w_v4<L2_LAST>(wb + lane * 4);
    if (warp == 1) w4_cur = ld_w_u32<L2_LAST>(wb + 128 + lane);
    if (warp == 0 && lane < 16) sc_cur = ld_w_u32<L2_LAST>(s_rg + lane);
  }

  pdl_wait();
  pdl_launch_dependents();

  float4 acc[PARTS]{};
  if (cc4_count > 0) {
    prefetch_tile16_warp(s_x[0][warp], x_bf16, m_warp, B, cols, 0, chunks, lane);
    cp_async_commit_portable();
  }

  #pragma unroll 1
  for (int c4 = 0; c4 < cc4_count; ++c4) {
    if (warp == 0) {
      uint4 b0, b1;
      unpack_dual_chunk0(w_cur.x, w_cur.y, w_cur.z, b0, b1);
      s_b[0][lane] = b0;
      s_b[1][lane] = b1;
      if (lane < 16) s_sc[lane & 3][lane >> 2] = sc_cur;
    } else if (warp == 1) {
      uint4 b2, b3;
      unpack_dual_chunk1(w_cur.z, w_cur.w, w4_cur, b2, b3);
      s_b[2][lane] = b2;
      s_b[3][lane] = b3;
    }
    uint4 w_nxt{};
    uint32_t w4_nxt = 0u, sc_nxt = 0u;
    if (warp < 2 && c4 + 1 < cc4_count) {
      const uint32_t *nwb = w_rg + size_t(c4 + 1) * kB5cRg8WordsPerBlock;
      w_nxt = ld_w_v4<L2_LAST>(nwb + lane * 4);
      if (warp == 1) w4_nxt = ld_w_u32<L2_LAST>(nwb + 128 + lane);
      if (warp == 0 && lane < 16) sc_nxt = ld_w_u32<L2_LAST>(s_rg + size_t(c4 + 1) * kB5cRg8ScalesPerBlock + lane);
    }
    __syncthreads();

    #pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
      const int cc = c4 * 4 + sub;
      if (cc >= chunks) break;
      const uint4 b_q = s_b[sub][lane];
      const float2 sc = f16x2_to_f32x2(s_sc[sub][tg]);
      #pragma unroll
      for (int part = 0; part < PARTS; ++part) {
        const auto &sx = mpar_x_stage<PARTS>(s_x, x_bf16, m_warp, B, cols, cc, chunks, part, warp, lane);
        const int r_a = lane & 15;
        const int c_a = lane >> 4;
        uint4 a0, a1;
        b5c_ldmatrix_x4(a0, sx.chunk8(r_a, 0 + c_a));
        b5c_ldmatrix_x4(a1, sx.chunk8(r_a, 2 + c_a));
        float4 t = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_bf16_m16n8k16(t, a0, b_q.x, b_q.y);
        mma_bf16_m16n8k16(t, a1, b_q.z, b_q.w);
        acc[part].x = fmaf(t.x, sc.x, acc[part].x);
        acc[part].y = fmaf(t.y, sc.y, acc[part].y);
        acc[part].z = fmaf(t.z, sc.x, acc[part].z);
        acc[part].w = fmaf(t.w, sc.y, acc[part].w);
        __syncwarp();
      }
    }
    w_cur = w_nxt; w4_cur = w4_nxt; sc_cur = sc_nxt;
    if (c4 + 1 < cc4_count) __syncthreads();
  }

  #pragma unroll
  for (int part = 0; part < PARTS; ++part) {
    const int m_part = m_warp + part * 16;
    const int left_m = (B - m_part < 16) ? (B - m_part) : 16;
    if (left_m <= 0) return;
    float (*s_epi)[8] = reinterpret_cast<float (*)[8]>(&s_x[0][warp]);
    s_epi[grp][2 * tg]         = acc[part].x;
    s_epi[grp][2 * tg + 1]     = acc[part].y;
    s_epi[grp + 8][2 * tg]     = acc[part].z;
    s_epi[grp + 8][2 * tg + 1] = acc[part].w;
    __syncwarp();

    const int total_elems = left_m * 8;
    for (int idx = lane; idx < total_elems; idx += 32) {
      const int tl = idx >> 3;
      const int rl = idx & 7;
      const int gr = rg * 8 + rl;
      if (gr >= rows) continue;
      const int gm = m_part + tl;
      float v = s_epi[tl][rl];
      if (softcap_val > 0.0f) v = tanhf(v / softcap_val) * softcap_val;
      if (out_f32) out_f32[size_t(gm) * rows + gr] = v;
      else         out_bf16[size_t(gm) * rows + gr] = f32_to_bf16(v);
    }
    if (part + 1 < PARTS) __syncwarp();
  }
#endif
}

// ---------------------------------------------------------------------------
// 6. 1-Launch 3-Source KVQR + Vectorized 4-Row/CTA BF16 Sink (`B<=32` & `B>32` M-Parallel)
// ---------------------------------------------------------------------------
// Splitting 24 BF16 sink rows into 6 coalesced LDG.128 CTAs (4 rows/CTA) eliminates the
// 2-CTA scalar sink tail that previously stalled all 536 packed KVQR CTAs!
constexpr int kSinkRowsPerCta = 4;
constexpr int kLowmSinkRowsPerCta = 16;

template <int M_GROUPS, int K_WARPS, bool L2_LAST>
__global__ __launch_bounds__(K_WARPS * 32, (M_GROUPS > 1 ? 4 : (K_WARPS >= 6 ? 4 : 8)))
void b5c_hmma_kvqr_3src_kernel(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ sink_w,
    const uint16_t *__restrict__ x_k,
    const uint16_t *__restrict__ x_v,
    const uint16_t *__restrict__ x_q,
    uint16_t *__restrict__ out_bf16,
    int B, int cols,
    int k_rg16, int v_rg16, int b5c_rg16, int sink_rows)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int sink_ctas = (sink_rows > 0 && sink_w != nullptr)
                      ? ((sink_rows + kLowmSinkRowsPerCta - 1) / kLowmSinkRowsPerCta) : 0;
  const int bid = int(blockIdx.x);
  const int mt = int(blockIdx.y);
  const int m0 = mt * (M_GROUPS * 8);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int chunks = cols / 32;
  const int cc4_count = (chunks + 3) / 4;
  const int total_rows = b5c_rg16 * 16 + sink_rows;

  __shared__ float s_red[K_WARPS][M_GROUPS * 8 * 16];

  if (bid >= sink_ctas) {
    const int rg = bid - sink_ctas;
    const uint16_t *x_src = (rg < k_rg16) ? x_k : (rg < k_rg16 + v_rg16) ? x_v : x_q;
    const uint32_t *w_rg = words + size_t(rg) * cc4_count * kB5cWordsPerBlock;
    const uint32_t *s_rg = scales + size_t(rg) * cc4_count * kB5cScalesPerBlock;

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

    float4 acc[M_GROUPS];
    #pragma unroll
    for (int mg = 0; mg < M_GROUPS; ++mg) acc[mg] = {0.0f, 0.0f, 0.0f, 0.0f};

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
      hmma_2chunks_l1x<M_GROUPS>(w01, w4p.x, sc_p, 0, x_src, m0, B, cols, c4 * 4 + 0, acc);
      if (c4 * 4 + 2 < chunks) {
        hmma_2chunks_l1x<M_GROUPS>(w23, w4p.y, sc_p, 2, x_src, m0, B, cols, c4 * 4 + 2, acc);
      }
      w01 = nw01; w23 = nw23; w4p = nw4p; sc_p = nsc_p;
    }

    const int grp = lane >> 2;
    const int tg = lane & 3;
    #pragma unroll
    for (int mg = 0; mg < M_GROUPS; ++mg) {
      const int t0 = mg * 8 + 2 * tg;
      s_red[warp][rg16_red_index(t0, grp)]         = acc[mg].x;
      s_red[warp][rg16_red_index(t0 + 1, grp)]     = acc[mg].y;
      s_red[warp][rg16_red_index(t0, grp + 8)]     = acc[mg].z;
      s_red[warp][rg16_red_index(t0 + 1, grp + 8)] = acc[mg].w;
    }
    __syncthreads();

    constexpr int kTileM = M_GROUPS * 8;
    const int left_m = (B - m0 < kTileM) ? (B - m0) : kTileM;
    const int total_elems = left_m * 16;
    for (int idx = tid; idx < total_elems; idx += K_WARPS * 32) {
      const int tl = idx >> 4;
      const int rl = idx & 15;
      float s = 0.0f;
      #pragma unroll
      for (int w = 0; w < K_WARPS; ++w) s += s_red[w][rg16_red_index(tl, rl)];
      out_bf16[size_t(m0 + tl) * total_rows + rg * 16 + rl] = f32_to_bf16(s);
    }
  } else {
    // Head-of-wave-1 Tensor-Core BF16 sink path (16 rows/CTA = 2 CTAs for 24 sinks,
    // overlapped 100% with wave 1 of b5c!).
    const int s_base = bid * kLowmSinkRowsPerCta;
    const int grp = lane >> 2; // 0..7
    const int tg = lane & 3;   // 0..3
    const int sr_lo = s_base + grp;
    const int sr_hi = s_base + grp + 8;
    const bool valid_lo = (sr_lo < sink_rows);
    const bool valid_hi = (sr_hi < sink_rows);
    const uint16_t *w_lo = valid_lo ? (sink_w + size_t(sr_lo) * cols) : nullptr;
    const uint16_t *w_hi = valid_hi ? (sink_w + size_t(sr_hi) * cols) : nullptr;
    const int k32_total = cols >> 5; // 2304 / 32 = 72

    int k32 = warp;
    uint4 vlo = {0u, 0u, 0u, 0u}, vhi = {0u, 0u, 0u, 0u};
    if (k32 < k32_total) {
      const int col0 = k32 * 32 + 2 * tg;
      if (valid_lo) {
        vlo.x = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_lo + col0 + 0));
        vlo.y = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_lo + col0 + 8));
        vlo.z = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_lo + col0 + 16));
        vlo.w = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_lo + col0 + 24));
      }
      if (valid_hi) {
        vhi.x = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_hi + col0 + 0));
        vhi.y = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_hi + col0 + 8));
        vhi.z = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_hi + col0 + 16));
        vhi.w = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_hi + col0 + 24));
      }
    }

    pdl_wait();
    pdl_launch_dependents();

    float4 acc[M_GROUPS];
    #pragma unroll
    for (int mg = 0; mg < M_GROUPS; ++mg) acc[mg] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (; k32 < k32_total; k32 += K_WARPS) {
      const int nk32 = k32 + K_WARPS;
      uint4 nvlo = {0u, 0u, 0u, 0u}, nvhi = {0u, 0u, 0u, 0u};
      if (nk32 < k32_total) {
        const int ncol = nk32 * 32 + 2 * tg;
        if (valid_lo) {
          nvlo.x = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_lo + ncol + 0));
          nvlo.y = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_lo + ncol + 8));
          nvlo.z = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_lo + ncol + 16));
          nvlo.w = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_lo + ncol + 24));
        }
        if (valid_hi) {
          nvhi.x = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_hi + ncol + 0));
          nvhi.y = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_hi + ncol + 8));
          nvhi.z = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_hi + ncol + 16));
          nvhi.w = ld_w_u32<L2_LAST>(reinterpret_cast<const uint32_t *>(w_hi + ncol + 24));
        }
      }
      const uint4 a0 = {vlo.x, vhi.x, vlo.y, vhi.y};
      const uint4 a1 = {vlo.z, vhi.z, vlo.w, vhi.w};
      const int col = k32 * 32 + 2 * tg;
      #pragma unroll
      for (int mg = 0; mg < M_GROUPS; ++mg) {
        const int tok = m0 + mg * 8 + grp;
        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        if (tok < B) {
          const uint16_t *xrow = x_q + size_t(tok) * cols + col;
          b0 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 0));
          b1 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 8));
          b2 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 16));
          b3 = __ldg(reinterpret_cast<const uint32_t *>(xrow + 24));
        }
        mma_bf16_m16n8k16(acc[mg], a0, b0, b1);
        mma_bf16_m16n8k16(acc[mg], a1, b2, b3);
      }
      vlo = nvlo; vhi = nvhi;
    }

    #pragma unroll
    for (int mg = 0; mg < M_GROUPS; ++mg) {
      const int t0 = mg * 8 + 2 * tg;
      s_red[warp][rg16_red_index(t0, grp)]         = acc[mg].x;
      s_red[warp][rg16_red_index(t0 + 1, grp)]     = acc[mg].y;
      s_red[warp][rg16_red_index(t0, grp + 8)]     = acc[mg].z;
      s_red[warp][rg16_red_index(t0 + 1, grp + 8)] = acc[mg].w;
    }
    __syncthreads();

    constexpr int kTileM = M_GROUPS * 8;
    const int left_m = (B - m0 < kTileM) ? (B - m0) : kTileM;
    for (int idx = tid; idx < left_m * kLowmSinkRowsPerCta; idx += K_WARPS * 32) {
      const int tl = idx >> 4;
      const int r = idx & 15;
      const int sr = s_base + r;
      if (sr >= sink_rows) continue;
      float s = 0.0f;
      #pragma unroll
      for (int w = 0; w < K_WARPS; ++w) s += s_red[w][rg16_red_index(tl, r)];
      out_bf16[size_t(m0 + tl) * total_rows + b5c_rg16 * 16 + sr] = f32_to_bf16(s);
    }
  }
#endif
}

// 6B. M-parallel 3-source KVQR + BF16 sink. Both paths cover BM tokens.
template <bool L2_LAST, int BM, int BN_RG16>
__global__ __launch_bounds__((BM == 128 ? 128 : 256), (BM == 128 ? 4 : 2))
void b5c_hmma_mpar_kvqr_3src_kernel(
    const uint32_t *__restrict__ words,
    const uint32_t *__restrict__ scales,
    const uint16_t *__restrict__ sink_w,
    const uint16_t *__restrict__ x_k,
    const uint16_t *__restrict__ x_v,
    const uint16_t *__restrict__ x_q,
    uint16_t *__restrict__ out_bf16,
    int B, int cols,
    int k_rg16, int v_rg16, int b5c_rg16, int sink_rows)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int WARPS = BM == 128 ? 4 : 8;
  constexpr int PARTS = BM / (32 * WARPS);
  __shared__ B5cTile32Swz s_x[2][WARPS];
  // The host pairs groups only when no pair straddles a source boundary.
  const int packed_ctas = b5c_rg16 / BN_RG16;
  const int cta = int(blockIdx.x);
  const int total_rows = b5c_rg16 * 16 + sink_rows;
  if (cta < packed_ctas) {
    const int rg = cta * BN_RG16;
    const uint16_t *x_src = (rg < k_rg16) ? x_k : (rg < k_rg16 + v_rg16) ? x_v : x_q;
    mpar_rg16<BN_RG16, L2_LAST, BM, true>(s_x, b5c_rg16, words, scales, x_src,
        out_bf16, nullptr, B, total_rows, cols, 0.0f, 0);
    return;
  }

  const int mt = int(blockIdx.y);
  const int m0 = mt * BM;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int tg = lane & 3;
  const int m_warp = m0 + warp * (32 * PARTS);
  const int chunks = cols / 32;
  {
    // Tensor Core sink: four rows per CTA, same X pipeline as the packed path.
    pdl_wait();
    pdl_launch_dependents();
    if (sink_w == nullptr) return;
    const int s_base = (cta - packed_ctas) * kSinkRowsPerCta;
    const int sr = s_base + grp;
    const bool row_ok = (grp < kSinkRowsPerCta) && (sr < sink_rows);
    const uint16_t *sink_row = row_ok ? (sink_w + size_t(sr) * cols) : nullptr;

    float4 acc[4 * PARTS]{};
    if (chunks > 0) {
      prefetch_tile32_warp(s_x[0][warp], x_q, m_warp, B, cols, 0, chunks, lane);
      cp_async_commit_portable();
    }

    const int r_b = lane & 7;
    const int c8_b = lane >> 3;
    #pragma unroll 1
    for (int cc = 0; cc < chunks; ++cc) {
      uint4 a0 = {0u, 0u, 0u, 0u};
      uint4 a1 = {0u, 0u, 0u, 0u};
      if (row_ok) {
        const uint32_t *sw32 = reinterpret_cast<const uint32_t *>(sink_row + cc * 32);
        a0.x = ld_w_u32<L2_LAST>(sw32 + tg);
        a0.z = ld_w_u32<L2_LAST>(sw32 + 4 + tg);
        a1.x = ld_w_u32<L2_LAST>(sw32 + 8 + tg);
        a1.z = ld_w_u32<L2_LAST>(sw32 + 12 + tg);
      }

      #pragma unroll
      for (int part = 0; part < PARTS; ++part) {
        const auto &sx = mpar_x_stage<PARTS>(s_x, x_q, m_warp, B, cols, cc, chunks, part, warp, lane);
        #pragma unroll
        for (int mg = 0; mg < 4; ++mg) {
          uint4 bx;
          b5c_ldmatrix_x4(bx, sx.chunk8(mg * 8 + r_b, c8_b));
          mma_bf16_m16n8k16(acc[part * 4 + mg], a0, bx.x, bx.y);
          mma_bf16_m16n8k16(acc[part * 4 + mg], a1, bx.z, bx.w);
        }
        __syncwarp();
      }
    }

    #pragma unroll
    for (int part = 0; part < PARTS; ++part) {
      const int m_part = m_warp + part * 32;
      const int left_m = (B - m_part < 32) ? (B - m_part) : 32;
      if (left_m <= 0) return;
      float (*s_epi)[kSinkRowsPerCta] = reinterpret_cast<float (*)[kSinkRowsPerCta]>(&s_x[0][warp]);
      if (grp < kSinkRowsPerCta) {
        #pragma unroll
        for (int mg = 0; mg < 4; ++mg) {
          const int t0 = mg * 8 + 2 * tg;
          s_epi[t0][grp]     = acc[part * 4 + mg].x;
          s_epi[t0 + 1][grp] = acc[part * 4 + mg].y;
        }
      }
      __syncwarp();
      for (int idx = lane; idx < left_m * kSinkRowsPerCta; idx += 32) {
        const int tl = idx >> 2;
        const int r = idx & 3;
        const int out_sr = s_base + r;
        if (out_sr < sink_rows) {
          out_bf16[size_t(m_part + tl) * total_rows + b5c_rg16 * 16 + out_sr] = f32_to_bf16(s_epi[tl][r]);
        }
      }
      if (part + 1 < PARTS) __syncwarp();
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 7. Fused 1-Launch Inkling2Gate (`router_linear + sigmoid + bias + top-8 + logsigmoid_renorm8`)
// ---------------------------------------------------------------------------
template<bool REDUX>
__device__ __forceinline__ void gate_select8(
    const float *gate_logits, const float *bias_f32, int32_t *out_ids,
    float *out_weights, float route_scale, int b, int lane, int32_t *shared_ids = nullptr) {
  const float *row_logits = gate_logits + size_t(b) * 128;
  float raw0 = ld_global_cg_f32(row_logits + lane + 0);
  float raw1 = ld_global_cg_f32(row_logits + lane + 32);
  float raw2 = ld_global_cg_f32(row_logits + lane + 64);
  float raw3 = ld_global_cg_f32(row_logits + lane + 96);

  auto sel_score = [&](float lg, int eid) -> float {
    float s = 1.0f / (1.0f + expf(-lg));
    if (bias_f32 != nullptr) s += __ldg(bias_f32 + eid);
    return s;
  };
  float s0 = sel_score(raw0, lane + 0);
  float s1 = sel_score(raw1, lane + 32);
  float s2 = sel_score(raw2, lane + 64);
  float s3 = sel_score(raw3, lane + 96);

  int32_t my_top_id = 0;
  float my_top_logit = 0.0f;

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = s0;
    int32_t be = lane + 0;
    if (s1 > bv || (s1 == bv && (lane + 32) < be)) { bv = s1; be = lane + 32; }
    if (s2 > bv || (s2 == bv && (lane + 64) < be)) { bv = s2; be = lane + 64; }
    if (s3 > bv || (s3 == bv && (lane + 96) < be)) { bv = s3; be = lane + 96; }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (REDUX) {
      // Sort finite FP32 scores as unsigned integers, folding +/-0. A second
      // warp reduction breaks ties on the smallest expert ID, not lane ID.
      uint32_t bits = bv == 0.f ? 0u : __float_as_uint(bv);
      uint32_t key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
      uint32_t best;
      asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(best) : "r"(key));
      uint32_t id = key == best ? uint32_t(be) : 128u;
      asm("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(be) : "r"(id));
    } else
#endif
    {
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
        const int32_t pe = __shfl_xor_sync(0xFFFFFFFFu, be, mask);
        if (pv > bv || (pv == bv && pe < be)) { bv = pv; be = pe; }
      }
    }

    if (be == lane + 0)       s0 = -INFINITY;
    else if (be == lane + 32) s1 = -INFINITY;
    else if (be == lane + 64) s2 = -INFINITY;
    else if (be == lane + 96) s3 = -INFINITY;

    if (lane == k) {
      my_top_id = be;
      if constexpr (!REDUX) my_top_logit = ld_global_cg_f32(row_logits + be);
    }
  }

  if (lane < 8) {
    if constexpr (REDUX) my_top_logit = ld_global_cg_f32(row_logits + my_top_id);
    const float lp = fminf(my_top_logit, 0.0f) - log1pf(expf(-fabsf(my_top_logit)));
    float max_lp = lp;
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 4));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 2));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 1));
    const float sh = expf(lp - max_lp);
    float tot = sh + __shfl_xor_sync(0xFFu, sh, 2);
    tot = tot + __shfl_xor_sync(0xFFu, tot, 1);
    tot = tot + __shfl_xor_sync(0xFFu, tot, 4);
    const float w = expf(lp - (max_lp + logf(tot))) * route_scale;
    if (shared_ids) shared_ids[b * 8 + lane] = my_top_id;
    out_ids[size_t(b) * 8 + lane] = my_top_id;
    out_weights[size_t(b) * 8 + lane] = w;
  }
}

__global__ __launch_bounds__(256) void inkling2_fused_gate_topk_kernel(
    const uint16_t *__restrict__ x_bf16,      // [B, 2304] bf16
    const uint16_t *__restrict__ w_bf16,      // [128, 2304] bf16
    const float *__restrict__ bias_f32,       // [128] f32 (nullable)
    float *__restrict__ gate_logits,          // [B, 128] f32 workspace
    uint32_t *__restrict__ gate_cnt,          // [B] zero-init self-resetting
    int32_t *__restrict__ out_ids,            // [B, 8] int32
    float *__restrict__ out_weights,          // [B, 8] f32
    float route_scale,
    int B)
{
  constexpr int kH = 2304;
  constexpr int kVecPerLane = kH / (32 * 8); // 9 uint4 (72 bf16) per lane exact!

  const int b = blockIdx.x;
  const int grp16 = blockIdx.y; // 0..15
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int e = grp16 * 8 + warp; // 0..127

  pdl_wait();
  pdl_launch_dependents();

  const uint4 *xw = reinterpret_cast<const uint4 *>(x_bf16 + size_t(b) * kH);
  const uint4 *ww = reinterpret_cast<const uint4 *>(w_bf16 + size_t(e) * kH);

  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < kVecPerLane; ++i) {
    const int idx = i * 32 + lane;
    const uint4 xv = __ldg(xw + idx);
    const uint4 wv = __ldg(ww + idx);
    const float2 x0 = bf16x2_to_f32x2(xv.x), w0 = bf16x2_to_f32x2(wv.x);
    const float2 x1 = bf16x2_to_f32x2(xv.y), w1 = bf16x2_to_f32x2(wv.y);
    const float2 x2 = bf16x2_to_f32x2(xv.z), w2 = bf16x2_to_f32x2(wv.z);
    const float2 x3 = bf16x2_to_f32x2(xv.w), w3 = bf16x2_to_f32x2(wv.w);
    acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc));
    acc = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc));
    acc = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc));
    acc = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc));
  }
  const float logit = warp_sum32(acc);
  if (lane == 0) {
    st_global_cg_f32(gate_logits + size_t(b) * 128 + e, logit);
    fence_acq_rel_gpu();
  }
  __syncthreads();

  if (warp != 0) return;

  uint32_t is_last = 0u;
  if (lane == 0) {
    uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(gate_cnt + b) : "memory");
#else
    __threadfence();
    prev = atomicAdd(gate_cnt + b, 1u);
#endif
    if (prev == 15u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
      asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(gate_cnt + b) : "memory");
#else
      gate_cnt[b] = 0u;
#endif
      is_last = 1u;
    }
  }
  is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
  if (!is_last) return;
  fence_acq_rel_gpu();

  gate_select8<false>(gate_logits, bias_f32, out_ids, out_weights, route_scale, b, lane);
}

// A warp owns one token. Keep the per-lane fma order and XOR tree of
// the scalar router: even a one-ulp difference can break a routing tie.
__device__ __forceinline__ float gate_dot8(float s, uint4 x, uint4 w) {
  auto pair = [](float a, uint32_t p, uint32_t q) {
    const float2 u = bf16x2_to_f32x2(p), v = bf16x2_to_f32x2(q);
    return fmaf(u.x, v.x, fmaf(u.y, v.y, a));
  };
  s = pair(s, x.x, w.x);
  s = pair(s, x.y, w.y);
  s = pair(s, x.z, w.z);
  return pair(s, x.w, w.w);
}

// Every expert CTA sees the same input vectors. Give each a disjoint
// aligned run of them; convert directly from the register used by the dot.
__device__ __forceinline__ void gate_store_half(trellis::TrellisDedupPlan *plan, int idx, uint4 u) {
  using trellis::bf16x2_to_f16x2_clamped;
  reinterpret_cast<uint4 *>(plan->x_f16)[idx] = make_uint4(
      bf16x2_to_f16x2_clamped(u.x), bf16x2_to_f16x2_clamped(u.y),
      bf16x2_to_f16x2_clamped(u.z), bf16x2_to_f16x2_clamped(u.w));
}

template<bool HMMA, bool OCT>
__device__ __forceinline__ void gate_batch_body(
    const uint16_t *__restrict__ x, const uint16_t *__restrict__ w,
    const float *__restrict__ bias, float *__restrict__ logits, uint32_t *cnt,
    int32_t *__restrict__ ids, float *__restrict__ weights, float scale, int B,
    trellis::TrellisDedupPlan *plan) {
  constexpr int vectors = 2304 / 8;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const uint4 *xv = reinterpret_cast<const uint4 *>(x);
  const uint4 *wv = reinterpret_cast<const uint4 *>(w);
  if constexpr (!HMMA) {
    constexpr int experts = 4;
    __shared__ uint4 ws[experts * vectors];
    const int first = blockIdx.x * experts;
    #pragma unroll
    for (int i = tid; i < experts * vectors; i += 256)
      ws[i] = __ldg(wv + first * vectors + i);
    pdl_wait();
    pdl_launch_dependents();
    __syncthreads();
    if (warp < B) {
      float a[experts] = {};
      #pragma unroll 3
      for (int i = 0; i < vectors / 32; ++i) {
        const int col = 32 * i + lane;
        uint4 u = __ldg(xv + warp * vectors + col);
        if constexpr (OCT) {
          if (((col / 8) & 31) == blockIdx.x) gate_store_half(plan, warp * vectors + col, u);
        }
        #pragma unroll
        for (int r = 0; r < experts; ++r)
          a[r] = gate_dot8(a[r], u, ws[r * vectors + col]);
      }
      #pragma unroll
      for (int r = 0; r < experts; ++r) {
        const float s = warp_sum32(a[r]);
        if (lane == 0) st_global_cg_f32(logits + 128 * warp + first + r, s);
      }
    }
  } else {
    // Eight experts per CTA, eight K stripes. Each quad loads 32 consecutive
    // columns. Interleave the two K16s the same way on both operands.
    const int row = lane / 4, t = lane % 4, first = blockIdx.x * 8;
    const int b = row < B ? row : 0;
    float4 a = {};
    pdl_wait();
    pdl_launch_dependents();
    #pragma unroll
    for (int i = 0; i < vectors / 32; ++i) {
      const int j = i * 32 + warp * 4 + t;
      uint4 v = __ldg(wv + (first + row) * vectors + j);
      uint4 u = __ldg(xv + b * vectors + j);
      if constexpr (OCT) {
        // Padded HMMA rows also read token 0; only the real row may write it.
        if (row < B && ((j / 16) & 15) == blockIdx.x) gate_store_half(plan, b * vectors + j, u);
      }
      mma_m16n8k16_bf16_portable(a.x, a.y, a.z, a.w, v.x, 0, v.y, 0, u.x, u.y);
      mma_m16n8k16_bf16_portable(a.x, a.y, a.z, a.w, v.z, 0, v.w, 0, u.z, u.w);
    }
    __shared__ float partial[8][8][8];
    partial[warp][2*t][row] = a.x;
    partial[warp][2*t+1][row] = a.y;
    __syncthreads();
    if (tid < B * 8) {
      float s = 0;
      #pragma unroll
      for (int k = 0; k < 8; ++k) s += partial[k][tid / 8][tid % 8];
      st_global_cg_f32(logits + (tid / 8) * 128 + first + tid % 8, s);
    }
  }

  // Barrier publishes every warp's stores to the releasing thread. The last
  // arrival acquires the chain of RMWs and passes it to all selecting warps.
  __shared__ int last;
  __syncthreads();
  if (tid == 0) {
    last = atom_acq_rel_add_u32(cnt, 1) == gridDim.x - 1;
    if (last) st_global_rel_u32(cnt, 0);
  }
  __syncthreads();
  if (!last) return;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if constexpr (OCT) {
    __shared__ int32_t selected[trellis::kOctSlots];
    if (warp < B) gate_select8<true>(logits, bias, ids, weights, scale, warp, lane, selected);
    __syncthreads();
    trellis::build_sp72_oct_cta(selected, plan, B);
    return;
  }
#endif
  if (warp < B) gate_select8<true>(logits, bias, ids, weights, scale, warp, lane);
}

template<bool HMMA>
__global__ __launch_bounds__(256) void gate_batch_kernel(
    const uint16_t *__restrict__ x, const uint16_t *__restrict__ w,
    const float *__restrict__ bias, float *__restrict__ logits, uint32_t *cnt,
    int32_t *__restrict__ ids, float *__restrict__ weights, float scale, int B) {
  gate_batch_body<HMMA, false>(x, w, bias, logits, cnt, ids, weights, scale, B, nullptr);
}

template<bool HMMA>
__global__ __launch_bounds__(256) void gate_topk_and_build_oct_plan_kernel(
    const uint16_t *__restrict__ x, const uint16_t *__restrict__ w,
    const float *__restrict__ bias, float *__restrict__ logits, uint32_t *cnt,
    int32_t *__restrict__ ids, float *__restrict__ weights, float scale, int B,
    trellis::TrellisDedupPlan *plan) {
  gate_batch_body<HMMA, true>(x, w, bias, logits, cnt, ids, weights, scale, B, plan);
}

#if defined(__CUDACC__)
inline cudaError_t launch_gate_topk(cudaStream_t stream, bool pdl,
    const uint16_t *x, const uint16_t *w, const float *bias, float *logits,
    uint32_t *cnt, int32_t *ids, float *weights, float scale, int B) {
  auto kernel = inkling2_fused_gate_topk_kernel;
  dim3 grid(B, 16);
  if (B >= 2 && B <= 8) {
    // 0: legacy; 1: exact; 2 (default): HMMA batched gate+topk.
    const char *mode = std::getenv("SGLANG_TRELLIS_GATE_BATCH");
    if (!mode || std::strcmp(mode, "0") != 0) {
      const bool mma = !mode || std::strcmp(mode, "2") == 0;
      kernel = mma ? gate_batch_kernel<true> : gate_batch_kernel<false>;
      grid = dim3(mma ? 16 : 32);
    }
  }
  return launch_kernel_pdl(kernel, grid, dim3(256), 0, stream, pdl,
      x, w, bias, logits, cnt, ids, weights, scale, B);
}
#endif

// FlashInfer CuTe (H=2304) gives one warp a row. Spread the three streams
// over 8 warps but keep the 72 FMA chain per logical lane, then XOR 1..16.
// Reducing 8 partial sums instead can change the rounded BF16 output.
__global__ __launch_bounds__(256) void fused_add_rmsnorm_bf16_kernel(
    uint4 *__restrict__ x, uint4 *__restrict__ residual,
    const uint4 *__restrict__ weight, float eps) {
  constexpr int H = 2304, vectors = H / 8;
  __shared__ float sums[H / 32][32];
  __shared__ float inv;
  const int tid = threadIdx.x, lane = tid % 32;
  const int row = blockIdx.x * vectors;
  uint4 w[2];
  float h[2][8];
  pdl_wait();
  pdl_launch_dependents();
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = tid + i * 256;
    if (col < vectors) {
      w[i] = weight[col];
      const uint4 a = x[row + col], b = residual[row + col];
      const unsigned u[] = {a.x, a.y, a.z, a.w}, v[] = {b.x, b.y, b.z, b.w};
      unsigned r[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 p = bf16x2_to_f32x2(u[j]), q = bf16x2_to_f32x2(v[j]);
        const float lo = p.x + q.x, hi = p.y + q.y;
        h[i][2*j] = sums[(col / 32) * 8 + 2*j][lane] = lo;
        h[i][2*j+1] = sums[(col / 32) * 8 + 2*j+1][lane] = hi;
        r[j] = pack_bf16x2_f32(lo, hi);
      }
      residual[row + col] = make_uint4(r[0], r[1], r[2], r[3]);
    }
  }
  __syncthreads();
  if (tid < 32) {
    float ss = 0.f;
    #pragma unroll
    for (int j = 0; j < H / 32; ++j) {
      const float v = sums[j][lane];
      ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int mask = 1; mask < 32; mask *= 2) ss += __shfl_xor_sync(0xffffffffu, ss, mask);
    if (!lane) {
      float r;
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(__fdiv_rn(ss, float(H)) + eps));
      inv = r;
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = tid + i * 256;
    if (col < vectors) {
      const unsigned u[] = {w[i].x, w[i].y, w[i].z, w[i].w};
      unsigned out[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 p = bf16x2_to_f32x2(u[j]);
        out[j] = pack_bf16x2_f32(h[i][2*j] * inv * p.x, h[i][2*j+1] * inv * p.y);
      }
      x[row + col] = make_uint4(out[0], out[1], out[2], out[3]);
    }
  }
}

} // namespace b5c
} // namespace sglang_trellis
