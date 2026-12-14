// SPDX-License-Identifier: FSL-1.1-ALv2
// RDNA4 Wave32 primitives and the checkpoint/plan ABI. Include in one HIP TU.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

namespace sglang_trellis::hip {
using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ f32x8 wmma_bf16_16x16x16(bf16x8 a, bf16x8 b, f32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
  return c;
#endif
}

// HIP supplies __shfl_xor and __shfl_down. Explicit widths also work for subwaves.
template<int Width = 32, class T>
__device__ __forceinline__ T wave_sum(T x) {
  #pragma unroll
  for (int d = Width / 2; d; d >>= 1) x += __shfl_xor(x, d, Width);
  return x;
}
template<int Width = 32, class T>
__device__ __forceinline__ T wave_sum_to_first(T x) {
  #pragma unroll
  for (int d = Width / 2; d; d >>= 1) x += __shfl_down(x, d, Width);
  return x;
}
__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  uint32_t u = __float_as_uint(x);
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t bias = 0x7FFFu + lsb;
  return static_cast<uint16_t>((u + bias) >> 16);
}


__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
  return __half2float(__ushort_as_half(bits));
}
__device__ __forceinline__ float2 f16x2_to_f32x2(uint32_t pair) {
  return __half22float2(__builtin_bit_cast(__half2, pair));
}
__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t pair) {
  return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}
__device__ __forceinline__ uint32_t pack_bf16x2_f32(float x, float y) {
  return uint32_t(f32_to_bf16(x)) | (uint32_t(f32_to_bf16(y)) << 16);
}
__device__ __forceinline__ uint32_t pack_f16x2_f32(float x, float y) {
  return __builtin_bit_cast(uint32_t, __floats2half2_rn(x, y));
}
__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t bp) {
  const float2 f = bf16x2_to_f32x2(bp);
  const float fx = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
  const float fy = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
  return pack_f16x2_f32(fx, fy);
}
struct DeviceCaps {
  int sm_count;
  int cc_major;
  int cc_minor;
  int l2_bytes;
  bool supports_pdl;
};

inline DeviceCaps query_current_device_caps() {
  int dev;
  hipDeviceProp_t p{};
  if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&p, dev) != hipSuccess) return {};
  return {p.multiProcessorCount, p.major, p.minor, p.l2CacheSize, false};
}

constexpr int kH = 2304;
constexpr int kInter = 1152;
constexpr int kExperts = 128;
constexpr int kTopK = 8;
constexpr int kLowMMaxTokens = 16;
constexpr int kLowMMaxSlots = kLowMMaxTokens * kTopK; // 128 (covers B=9 DSPARK verify & B=16!)
constexpr int kMaxChunkTokens = 1024;
constexpr int kMaxChunkSlots = kMaxChunkTokens * kTopK;
// At most one partial tile per expert; BM16 bounds every specialization.
constexpr int kMaxBM16Tiles = kExperts + kMaxChunkSlots / 16;
constexpr int kMaxBM32Tiles = kExperts + kMaxChunkSlots / 32;
constexpr int kMaxBM64Tiles = kExperts + kMaxChunkSlots / 64;
static_assert(kMaxChunkSlots < 65536 && kMaxBM16Tiles < 65536 && kExperts <= 128);
// SP72 only: at most 8 tokens x 8 distinct top-k choices per token. Store
// slots 4..7 in the unused second half of quad_s. Old quad plans still work.
constexpr int kOctSlots = 8 * kTopK;
static_assert(2 * kOctSlots <= kLowMMaxSlots);
// Ungerboeck K=9 rate-1/2 convolutional generators of t3_qah_p3_final.
constexpr uint32_t kH4G1 = 0x14Du; // bits {0, 2, 3, 6, 8}
constexpr uint32_t kH4G2 = 0x0F2u; // bits {1, 4, 5, 6, 7}
constexpr float kB3InvHalfSpan = 2.0f / 15.0f;

// Per-expert packed descriptor (24 bytes, ABI-checked against loader.py).
struct TrellisExpertMeta {
  const uint32_t *words;  // cc2 vectorized [rows/32, cols/64, bits * 64] uint32
  const uint8_t *starts;  // [rows] uint8
  float scale;
  int bits;               // 2, 3, 4, or 5
};

// Duplicated fp16x2 constants for zero-MIO b=3 H4+u8x2 decode (32 bytes, 6 uniform regs).
struct B3H4Params {
  uint32_t c1_h2;
  uint32_t c3_h2;
  uint32_t c5_h2;
  uint32_t tail_shift_h2;
  uint32_t sc_int_h2;
  uint32_t sc_diff_h2;
  uint32_t _pad[2];
};

// Precomputed L2-resident tables (188,448 B total, built once from exact f32 tables at load time).
struct TrellisH4Tables {
  // Low-M fp16 tables (b=2 pair, b=3 direct 64 KiB pair, b=3 zero-MIO H4 u8 pair, b=3/4/5 direct scalar):
  uint32_t b2_f16_pair[4096];   // 16 KiB: (s10 << 2) | lo01 -> half2(w0, w1)
  uint32_t b3_f16_pair[16384];  // 64 KiB: (s10 << 4) | lo01 -> half2(w0, w1) exact FP16 pair!
  uint16_t b3_q8_pair[16384];   // 32 KiB: (s10 << 4) | (lo1 << 2) | lo0 -> q0 | (q1 << 8)
  uint16_t b3_f16[2048];        //  4 KiB: direct fp16 scalar b=3 (A/B control)
  uint16_t b4_f16[4096];        //  8 KiB: direct fp16 scalar b=4
  uint16_t b5_f16[8192];        // 16 KiB: direct fp16 scalar b=5
  // Batched BM=16 MMA bf16 tables:
  uint32_t b2_bf16_pair[4096];  // 16 KiB: (s10 << 2) | lo01 -> bf16x2(w0, w1)
  uint16_t b3_bf16[2048];       //  4 KiB: direct bf16 scalar b=3 (A/B control)
  uint16_t b4_bf16[4096];       //  8 KiB: direct bf16 scalar b=4
  uint16_t b5_bf16[8192];       // 16 KiB: direct bf16 scalar b=5
  // Zero-MIO b=3 H4 polynomial + 2-scale parameters (fitted from tbl3_f32):
  B3H4Params b3_h4;             // 32 B
};

// The low-M x_f16 buffer is dead when the batched planner runs. Overlay
// it rather than growing the scratch allocation or moving any low-M fields.
struct TrellisBatchPlan {
  int32_t slots[kMaxChunkSlots];
  uint32_t tiles[kMaxBM16Tiles]; // [expert:8 | live rows:8 | first slot:16]
};
static_assert(sizeof(TrellisBatchPlan) <= kLowMMaxTokens * kH * sizeof(uint16_t));

struct TrellisDedupPlan {
  int num_unique;
  int tile_count;
  int pair_cnt;
  int _pad;
  int32_t unique_expert[kExperts];
  int32_t offset[kExperts];
  int32_t count[kExperts];
  int32_t slot_idx[kLowMMaxSlots];
  int32_t _reserved[1024 + 2 * 192 - kLowMMaxSlots]; // legacy slot and tile arrays
  int32_t pair_s0[kLowMMaxSlots];
  int32_t pair_s1[kLowMMaxSlots];
  int32_t pair_exp[kLowMMaxSlots];
  // SM-resident / Quad-H2 dispatch (B=1..16):
  int quad_cnt;
  int _qpad[3];
  int32_t quad_exp[kLowMMaxSlots];
  int32_t quad_n[kLowMMaxSlots];
  int32_t quad_s[kLowMMaxSlots][4];
  union {
    alignas(16) uint16_t x_f16[kLowMMaxTokens * kH];
    TrellisBatchPlan batch;
  };
};

// ---------------------------------------------------------------------------
// 0. Host Precomputation of `TrellisH4Tables` (exact IEEE fp16/bf16 + 3x3 fit)
// ---------------------------------------------------------------------------
inline uint16_t host_f32_to_bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline uint16_t host_f32_to_f16(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    if ((mant & 0x1000u) && ((mant & 0x2FFFu) != 0x1000u)) mant += 0x2000u;
    return static_cast<uint16_t>(sign | (mant >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  uint32_t round_bit = mant & 0x1000u;
  uint32_t sticky = mant & 0x0FFFu;
  uint32_t lsb = (mant >> 13) & 1u;
  uint32_t h = (uint32_t(exp) << 10) | (mant >> 13);
  if (round_bit && (sticky || lsb)) h += 1u;
  return static_cast<uint16_t>(sign | h);
}

inline float host_f16_to_f32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant != 0) {
      exp = 1;
      while ((mant & 0x400u) == 0) { mant <<= 1; exp -= 1; }
      mant &= 0x3FFu;
      u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    } else {
      u = sign;
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float out;
  memcpy(&out, &u, sizeof(out));
  return out;
}

inline uint32_t host_dup_h2(uint16_t h) {
  return uint32_t(h) | (uint32_t(h) << 16);
}

// Exact fused FP16 multiply-add matching GPU `fma.rn.f16` bit-for-bit.
inline float host_f16_fma(float a, float b, float c) {
  return host_f16_to_f32(host_f32_to_f16(float(double(a) * double(b) + double(c))));
}

inline float host_f16_mul(float a, float b) {
  return host_f16_to_f32(host_f32_to_f16(float(double(a) * double(b))));
}

inline uint32_t host_h4_coset(uint32_t s) {
  auto parity = [](uint32_t x) -> uint32_t {
    x ^= x >> 8; x ^= x >> 4; x ^= x >> 2; x ^= x >> 1;
    return x & 1u;
  };
  return (parity(s & kH4G1) << 1) | parity(s & kH4G2);
}

inline void solve_3x3_double(double M[3][3], double rhs[3], double x[3]) {
  double a[3][4];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) a[i][j] = M[i][j];
    a[i][3] = rhs[i];
  }
  for (int col = 0; col < 3; ++col) {
    int piv = col;
    for (int r = col + 1; r < 3; ++r) {
      if (fabs(a[r][col]) > fabs(a[piv][col])) piv = r;
    }
    if (piv != col) {
      for (int c = col; c < 4; ++c) {
        double tmp = a[col][c]; a[col][c] = a[piv][c]; a[piv][c] = tmp;
      }
    }
    const double diag = a[col][col];
    for (int r = col + 1; r < 3; ++r) {
      const double f = a[r][col] / diag;
      for (int c = col; c < 4; ++c) a[r][c] -= f * a[col][c];
    }
  }
  for (int i = 2; i >= 0; --i) {
    double s = a[i][3];
    for (int j = i + 1; j < 3; ++j) s -= a[i][j] * x[j];
    x[i] = s / a[i][i];
  }
}

inline void prepare_trellis_h4_tables_host(
    const float *tbl2_f32,
    const float *tbl3_f32,
    const float *tbl4_f32,
    const float *tbl5_f32,
    TrellisH4Tables *out)
{
  memset(out, 0, sizeof(TrellisH4Tables));

  // 1. Direct b=2 fp16x2 & bf16x2 pair-tables (16 KiB each) + b=3 fp16x2 pair-table (64 KiB).
  for (int s10 = 0; s10 < 1024; ++s10) {
    const int s0 = s10 >> 1;
    const int s1 = s10 & 511;
    for (int lo01 = 0; lo01 < 4; ++lo01) {
      const int lo0 = (lo01 >> 1) & 1;
      const int lo1 = lo01 & 1;
      const float v0 = tbl2_f32[(s0 << 1) | lo0];
      const float v1 = tbl2_f32[(s1 << 1) | lo1];
      out->b2_f16_pair[(s10 << 2) | lo01] =
          uint32_t(host_f32_to_f16(v0)) | (uint32_t(host_f32_to_f16(v1)) << 16);
      out->b2_bf16_pair[(s10 << 2) | lo01] =
          uint32_t(host_f32_to_bf16(v0)) | (uint32_t(host_f32_to_bf16(v1)) << 16);
    }
    for (int lo01 = 0; lo01 < 16; ++lo01) {
      const float v0 = tbl3_f32[(s0 << 2) | (lo01 & 3)];
      const float v1 = tbl3_f32[(s1 << 2) | (lo01 >> 2)];
      out->b3_f16_pair[(s10 << 4) | lo01] =
          uint32_t(host_f32_to_f16(v0)) | (uint32_t(host_f32_to_f16(v1)) << 16);
    }
  }

  // 2. Direct scalar fp16 & bf16 tables for b=3 (A/B control), b=4, b=5.
  for (int i = 0; i < 2048; ++i) {
    out->b3_f16[i]  = host_f32_to_f16(tbl3_f32[i]);
    out->b3_bf16[i] = host_f32_to_bf16(tbl3_f32[i]);
  }
  for (int i = 0; i < 4096; ++i) {
    out->b4_f16[i]  = host_f32_to_f16(tbl4_f32[i]);
    out->b4_bf16[i] = host_f32_to_bf16(tbl4_f32[i]);
  }
  for (int i = 0; i < 8192; ++i) {
    out->b5_f16[i]  = host_f32_to_f16(tbl5_f32[i]);
    out->b5_bf16[i] = host_f32_to_bf16(tbl5_f32[i]);
  }

  // 3. Zero-MIO b=3 H4+u8x2 pair-table (32 KiB) fitted directly from tbl3_f32.
  uint32_t coset[512];
  for (int s = 0; s < 512; ++s) coset[s] = host_h4_coset(uint32_t(s));

  double mids[16];
  for (int r = 0; r < 16; ++r) {
    const int lo = r >> 2;
    const uint32_t c = uint32_t(r & 3);
    float mn = 1e30f, mx = -1e30f;
    for (int s = 0; s < 512; ++s) {
      if (coset[s] != c) continue;
      const float v = tbl3_f32[(s << 2) | lo];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    mids[r] = 0.5 * (double(mn) + double(mx));
  }

  // Fit odd degree-5 polynomial c1*t + c3*t^3 + c5*t^5 on interior buckets r=1..14.
  double ATA[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  double ATy[3] = {0, 0, 0};
  for (int r = 1; r <= 14; ++r) {
    const double t = (double(r) - 7.5) / 7.5;
    const double phi[3] = {t, t * t * t, t * t * t * t * t};
    for (int i = 0; i < 3; ++i) {
      ATy[i] += phi[i] * mids[r];
      for (int j = 0; j < 3; ++j) ATA[i][j] += phi[i] * phi[j];
    }
  }
  double co[3] = {0, 0, 0};
  solve_3x3_double(ATA, ATy, co);

  const uint16_t c1_h = host_f32_to_f16(float(co[0]));
  const uint16_t c3_h = host_f32_to_f16(float(co[1]));
  const uint16_t c5_h = host_f32_to_f16(float(co[2]));
  const float c1_f = host_f16_to_f32(c1_h);
  const float c3_f = host_f16_to_f32(c3_h);
  const float c5_f = host_f16_to_f32(c5_h);
  const float inv75_f = host_f16_to_f32(host_f32_to_f16(kB3InvHalfSpan));

  float t_f[16], poly_f[16], base_notail_f[16];
  for (int r = 0; r < 16; ++r) {
    t_f[r] = host_f16_fma(float(r), inv75_f, -1.0f);
    const float t2 = host_f16_mul(t_f[r], t_f[r]);
    float p = host_f16_fma(t2, c5_f, c3_f);
    p = host_f16_fma(t2, p, c1_f);
    poly_f[r] = p;
    base_notail_f[r] = host_f16_mul(t_f[r], p);
  }
  const float sh_pos = float(mids[15]) - base_notail_f[15];
  const float sh_neg = float(mids[0])  - base_notail_f[0];
  const uint16_t ts_h = host_f32_to_f16(0.5f * (sh_pos - sh_neg));
  const float ts_f = host_f16_to_f32(ts_h);

  float base16_f[16];
  for (int r = 0; r < 16; ++r) {
    const float is_tail = (fabsf(t_f[r]) >= 0.95f) ? 1.0f : 0.0f;
    const float pt = host_f16_fma(is_tail, ts_f, poly_f[r]);
    base16_f[r] = host_f16_mul(t_f[r], pt);
  }

  float max_int = 0.0f, max_tail = 0.0f;
  for (int s = 0; s < 512; ++s) {
    for (int lo = 0; lo < 4; ++lo) {
      const int r = (lo << 2) | int(coset[s]);
      const float err = fabsf(tbl3_f32[(s << 2) | lo] - base16_f[r]);
      if (r == 0 || r == 15) {
        if (err > max_tail) max_tail = err;
      } else {
        if (err > max_int) max_int = err;
      }
    }
  }
  const float raw_sc_int = (max_int > 0.0f) ? (max_int / 127.0f) : 0.0f;
  const float raw_sc_tail = (max_tail > 0.0f) ? (max_tail / 127.0f) : 0.0f;
  const uint16_t si_h = host_f32_to_f16(raw_sc_int);
  const uint16_t sd_h = host_f32_to_f16(raw_sc_tail - raw_sc_int);
  const float si_f = host_f16_to_f32(si_h);
  const float sd_f = host_f16_to_f32(sd_h);

  float sc16_f[16];
  for (int r = 0; r < 16; ++r) {
    const float is_tail = (fabsf(t_f[r]) >= 0.95f) ? 1.0f : 0.0f;
    sc16_f[r] = host_f16_fma(is_tail, sd_f, si_f);
  }

  out->b3_h4.c1_h2 = host_dup_h2(c1_h);
  out->b3_h4.c3_h2 = host_dup_h2(c3_h);
  out->b3_h4.c5_h2 = host_dup_h2(c5_h);
  out->b3_h4.tail_shift_h2 = host_dup_h2(ts_h);
  out->b3_h4.sc_int_h2 = host_dup_h2(si_h);
  out->b3_h4.sc_diff_h2 = host_dup_h2(sd_h);

  uint8_t b3_q8[2048];
  for (int s = 0; s < 512; ++s) {
    for (int lo = 0; lo < 4; ++lo) {
      const int r = (lo << 2) | int(coset[s]);
      const float sc = sc16_f[r];
      const float res = tbl3_f32[(s << 2) | lo] - base16_f[r];
      int q = (sc > 0.0f) ? int(nearbyintf(res / sc)) : 0;
      if (q < -127) q = -127;
      if (q > 127) q = 127;
      b3_q8[(s << 2) | lo] = static_cast<uint8_t>(q + 128);
    }
  }
  for (int s10 = 0; s10 < 1024; ++s10) {
    const int s0 = s10 >> 1;
    const int s1 = s10 & 511;
    for (int lo1 = 0; lo1 < 4; ++lo1) {
      for (int lo0 = 0; lo0 < 4; ++lo0) {
        const uint8_t q0 = b3_q8[(s0 << 2) | lo0];
        const uint8_t q1 = b3_q8[(s1 << 2) | lo1];
        out->b3_q8_pair[(s10 << 4) | (lo1 << 2) | lo0] = uint16_t(q0) | (uint16_t(q1) << 8);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 1. Load-time OpenMP `cc2` Vectorized Trellis Swizzler (0 extra VRAM bytes)
// ---------------------------------------------------------------------------
inline void swizzle_trellis_packed(
    const uint8_t *planes_flat,
    int eb,
    int rows,
    int cols,
    int bits,
    uint32_t *out_words)
{
  const int row_bytes = cols / 8;
  const int cc2_count = cols / 64;
  const int row_groups = rows / 32;
  const size_t plane_stride = size_t(eb) * rows * row_bytes;
  const size_t blk_words = size_t(bits) * 64;
  const size_t exp_out_stride = size_t(row_groups) * cc2_count * blk_words;

  auto build_chunk_words = [&](int e, int r, int cc, uint32_t out_w[5]) {
    uint32_t pl[5] = {0, 0, 0, 0, 0};
    for (int p = 0; p < bits; ++p) {
      const uint8_t *b = planes_flat + size_t(p) * plane_stride
                       + (size_t(e) * rows + r) * row_bytes + cc * 4;
      pl[p] = (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16)
            | (uint32_t(b[2]) << 8)  | uint32_t(b[3]);
    }
    out_w[0] = pl[0];
    if (bits == 2) {
      out_w[1] = pl[1];
    } else if (bits == 3) {
      uint32_t c0 = 0, c1 = 0;
      for (int j = 0; j < 16; ++j) {
        const int s = 31 - j;
        const uint32_t ch = ((pl[1] >> s) & 1u) | (((pl[2] >> s) & 1u) << 1);
        c0 |= (ch << (2 * j));
      }
      for (int j = 0; j < 16; ++j) {
        const int s = 15 - j;
        const uint32_t ch = ((pl[1] >> s) & 1u) | (((pl[2] >> s) & 1u) << 1);
        c1 |= (ch << (2 * j));
      }
      out_w[1] = c0;
      out_w[2] = c1;
    } else if (bits == 4) {
      uint32_t ch[32];
      for (int j = 0; j < 32; ++j) {
        const int s = 31 - j;
        ch[j] = ((pl[1] >> s) & 1u) | (((pl[2] >> s) & 1u) << 1) | (((pl[3] >> s) & 1u) << 2);
      }
      uint32_t c0 = 0, c1 = 0, c2 = 0;
      for (int k = 0; k < 10; ++k) {
        c0 |= (ch[k] << (3 * k));
        c1 |= (ch[10 + k] << (3 * k));
        c2 |= (ch[20 + k] << (3 * k));
      }
      c0 |= ((ch[30] & 3u) << 30);
      c1 |= (((ch[30] >> 2) & 1u) << 30) | ((ch[31] & 1u) << 31);
      c2 |= (((ch[31] >> 1) & 3u) << 30);
      out_w[1] = c0;
      out_w[2] = c1;
      out_w[3] = c2;
    } else {
      for (int g = 0; g < 4; ++g) {
        uint32_t cg = 0;
        for (int k = 0; k < 8; ++k) {
          const int s = 31 - (g * 8 + k);
          const uint32_t ch = ((pl[1] >> s) & 1u) | (((pl[2] >> s) & 1u) << 1)
                            | (((pl[3] >> s) & 1u) << 2) | (((pl[4] >> s) & 1u) << 3);
          cg |= (ch << (4 * k));
        }
        out_w[1 + g] = cg;
      }
    }
  };

  #pragma omp parallel for schedule(static)
  for (int e = 0; e < eb; ++e) {
    uint32_t *dst_e = out_words + size_t(e) * exp_out_stride;
    for (int rg = 0; rg < row_groups; ++rg) {
      for (int cc2 = 0; cc2 < cc2_count; ++cc2) {
        uint32_t *blk = dst_e + (size_t(rg) * cc2_count + cc2) * blk_words;
        for (int lane = 0; lane < 32; ++lane) {
          const int r = rg * 32 + lane;
          uint32_t w0[5] = {0, 0, 0, 0, 0};
          uint32_t w1[5] = {0, 0, 0, 0, 0};
          build_chunk_words(e, r, cc2 * 2 + 0, w0);
          build_chunk_words(e, r, cc2 * 2 + 1, w1);
          if (bits == 2) {
            uint32_t *d = blk + lane * 4;
            d[0] = w0[0]; d[1] = w1[0]; d[2] = w0[1]; d[3] = w1[1];
          } else if (bits == 3) {
            uint32_t *d0 = blk + lane * 4;
            d0[0] = w0[0]; d0[1] = w1[0]; d0[2] = w0[1]; d0[3] = w1[1];
            uint32_t *d1 = blk + 128 + lane * 2;
            d1[0] = w0[2]; d1[1] = w1[2];
          } else if (bits == 4) {
            uint32_t *d = blk + lane * 8;
            d[0] = w0[0]; d[1] = w1[0]; d[2] = w0[1]; d[3] = w1[1];
            d[4] = w0[2]; d[5] = w1[2]; d[6] = w0[3]; d[7] = w1[3];
          } else {
            uint32_t *d0 = blk + lane * 4;
            d0[0] = w0[0]; d0[1] = w1[0]; d0[2] = w0[1]; d0[3] = w1[1];
            uint32_t *d1 = blk + 128 + lane * 4;
            d1[0] = w0[2]; d1[1] = w1[2]; d1[2] = w0[3]; d1[3] = w1[3];
            uint32_t *d2 = blk + 256 + lane * 2;
            d2[0] = w0[4]; d2[1] = w1[4];
          }
        }
      }
    }
  }
}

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
} // namespace b5c
struct Sconv4DecodeArgs {
  const uint16_t *weight_bf16;   // [D, 4] bf16 (null if weight_f32 != null)
  const float *weight_f32;       // [D, 4] f32  (null if weight_bf16 != null)
  int64_t sw0;                   // stride(0) in elements
  int64_t sw1;                   // stride(1) in elements
  uint16_t *cache_bf16;          // [num_slots, 3, D] bf16 (stride(-1) == 1)
  int64_t sc0;                   // cache stride(0) in elements
  int64_t sc1;                   // cache stride(1) in elements
  const int64_t *indices;        // [B] safe_idx
  const uint8_t *mask;           // [B] cache_mask (bool)
  const uint8_t *track_mask;     // [B] mamba_track_mask (nullable)
  const int64_t *track_indices;  // [B] track_cache_indices (nullable)
  float scale;                   // (W + 1)^(-0.5) = 0.4472135955f
};

__device__ __forceinline__ float sconv4_load_weight_bf16_rounded(
    const Sconv4DecodeArgs &sc, int ch, int tap)
{
  const int64_t off = int64_t(ch) * sc.sw0 + int64_t(tap) * sc.sw1;
  if (sc.weight_bf16 != nullptr) {
    return bf16_to_f32(sc.weight_bf16[off]);
  }
  return bf16_to_f32(f32_to_bf16(sc.weight_f32[off]));
}

// Applies static W=4 causal conv with residual to BF16-rounded `cur_bf16` for (tok, ch),
// shifts cache in-place (and mirrors to track_indices if track_mask[tok]), and returns
// the FP32 conv output (before rounding to BF16).
__device__ __forceinline__ float apply_static_sconv4_decode(
    const Sconv4DecodeArgs &sc,
    int tok,
    int ch,
    uint16_t cur_bf16)
{
  const int64_t slot = sc.indices[tok];
  const bool has_cache = (sc.mask[tok] != 0u) && (slot > 0);
  uint16_t c0_b = 0u, c1_b = 0u, c2_b = 0u;
  uint16_t *slot_cache = nullptr;
  if (has_cache) {
    slot_cache = sc.cache_bf16 + slot * sc.sc0 + ch;
    c0_b = slot_cache[0 * sc.sc1];
    c1_b = slot_cache[1 * sc.sc1];
    c2_b = slot_cache[2 * sc.sc1];
  }
  const float cur = bf16_to_f32(cur_bf16);
  const float w0 = sconv4_load_weight_bf16_rounded(sc, ch, 0);
  const float w1 = sconv4_load_weight_bf16_rounded(sc, ch, 1);
  const float w2 = sconv4_load_weight_bf16_rounded(sc, ch, 2);
  const float w3 = sconv4_load_weight_bf16_rounded(sc, ch, 3);

  float acc = __fmaf_rn(bf16_to_f32(c0_b), w0, 0.0f);
  acc = __fmaf_rn(bf16_to_f32(c1_b), w1, acc);
  acc = __fmaf_rn(bf16_to_f32(c2_b), w2, acc);
  acc = __fmaf_rn(cur, w3, acc);
  acc = __fmul_rn(__fadd_rn(acc, cur), sc.scale);

  if (has_cache) {
    slot_cache[0 * sc.sc1] = c1_b;
    slot_cache[1 * sc.sc1] = c2_b;
    slot_cache[2 * sc.sc1] = cur_bf16;
    if (sc.track_indices && sc.track_mask && sc.track_mask[tok] != 0u) {
      uint16_t *dst = sc.cache_bf16 + sc.track_indices[tok] * sc.sc0 + ch;
      dst[0 * sc.sc1] = c1_b;
      dst[1 * sc.sc1] = c2_b;
      dst[2 * sc.sc1] = cur_bf16;
    }
  }
  return acc;
}

struct Sconv4VerifyArgs {
  const uint16_t *weight_bf16; // [D, 4] bf16 (null if weight_f32 != null)
  const float *weight_f32;     // [D, 4] f32  (null if weight_bf16 != null)
  int64_t sw0;                 // weight stride(0) in elements
  int64_t sw1;                 // weight stride(1) in elements
  const uint16_t *cache_bf16;  // [num_slots, 3, D] bf16 (read-only during verify)
  int64_t sc0;                 // cache stride(0) in elements
  int64_t sc1;                 // cache stride(1) in elements
  const int64_t *indices;      // [1] safe_idx for seq 0
  const uint8_t *mask;         // [1] cache_mask (bool) for seq 0
  uint16_t *window_bf16;       // [num_win_rows, max_V, 3, D] bf16 (nullable)
  int64_t swb;                 // window stride(0) in elements
  int64_t swt;                 // window stride(1) in elements
  int64_t sww;                 // window stride(2) in elements
  const int32_t *window_rows;  // [1] optional window row index (nullable -> row 0)
  float scale;                 // (W + 1)^(-0.5) = 0.4472135955f
};

// ---------------------------------------------------------------------------
// 1. Exact Static W=4 Verify sconv4 Helpers (Bit-Exact to SGLang `sconv.cuh`)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float sconv4_verify_load_w_bf16_rounded(
    const Sconv4VerifyArgs &sc, int ch, int tap)
{
  const int64_t off = int64_t(ch) * sc.sw0 + int64_t(tap) * sc.sw1;
  if (sc.weight_bf16 != nullptr) {
    return bf16_to_f32(__ldg(sc.weight_bf16 + off));
  }
  return bf16_to_f32(f32_to_bf16(__ldg(sc.weight_f32 + off)));
}

// Per-channel causal register state for walking verify tokens `t = 0 .. B - 1`.
struct Sconv4VerifyChannelState {
  float w0, w1, w2, w3;
  float v0, v1, v2;
  uint16_t raw1, raw2;
  uint16_t *win_base;
  int64_t swt;
  int64_t sww;
  float scale;
  bool write_window;

  __device__ __forceinline__ void init(const Sconv4VerifyArgs &sc, int ch) {
    w0 = sconv4_verify_load_w_bf16_rounded(sc, ch, 0);
    w1 = sconv4_verify_load_w_bf16_rounded(sc, ch, 1);
    w2 = sconv4_verify_load_w_bf16_rounded(sc, ch, 2);
    w3 = sconv4_verify_load_w_bf16_rounded(sc, ch, 3);

    const int64_t slot = sc.indices[0];
    const bool in_pool = (sc.mask[0] != 0u);
    const bool has_cache = in_pool && (slot > 0);

    uint16_t raw0 = 0u;
    raw1 = 0u;
    raw2 = 0u;
    if (in_pool) {
      const uint16_t *slot_cache = sc.cache_bf16 + slot * sc.sc0 + ch;
      raw0 = __ldg(slot_cache + 0 * sc.sc1);
      raw1 = __ldg(slot_cache + 1 * sc.sc1);
      raw2 = __ldg(slot_cache + 2 * sc.sc1);
    }
    v0 = has_cache ? bf16_to_f32(raw0) : 0.0f;
    v1 = has_cache ? bf16_to_f32(raw1) : 0.0f;
    v2 = has_cache ? bf16_to_f32(raw2) : 0.0f;

    write_window = in_pool && (sc.window_bf16 != nullptr);
    const int64_t win_row = (sc.window_rows != nullptr) ? int64_t(sc.window_rows[0]) : 0;
    win_base = write_window ? (sc.window_bf16 + win_row * sc.swb + ch) : nullptr;
    swt = sc.swt;
    sww = sc.sww;
    scale = sc.scale;
  }

  // Advance one verify token `t`, save its 3-tap window `[lag2, lag1, lag0]` if `in_pool`,
  // and return the FP32 conv output (matching `sconv.cuh:233-268` FMA order bit-for-bit).
  __device__ __forceinline__ float step(int t, uint16_t cur_u16) {
    if (write_window) {
      uint16_t *wt = win_base + int64_t(t) * swt;
      wt[0 * sww] = raw1;
      wt[1 * sww] = raw2;
      wt[2 * sww] = cur_u16;
    }
    const float cur = bf16_to_f32(cur_u16);
    float acc = __fmaf_rn(v0, w0, 0.0f);
    acc = __fmaf_rn(v1, w1, acc);
    acc = __fmaf_rn(v2, w2, acc);
    acc = __fmaf_rn(cur, w3, acc);
    acc = __fmul_rn(__fadd_rn(acc, cur), scale);

    raw1 = raw2;
    raw2 = cur_u16;
    v0 = v1;
    v1 = v2;
    v2 = cur;
    return acc;
  }
};

static_assert(sizeof(TrellisH4Tables) == 188448 && sizeof(TrellisExpertMeta) == 24);
static_assert(offsetof(TrellisDedupPlan, batch) == 11808 && sizeof(TrellisDedupPlan) == 85536);
static_assert(sizeof(Sconv4DecodeArgs) == 96 && sizeof(Sconv4VerifyArgs) == 120);

extern "C" {
int st_query_device_caps(
    int *out_sm_count,
    int *out_cc_major,
    int *out_cc_minor,
    int *out_l2_bytes,
    int *out_supports_pdl,
    int *out_b5c_lowm_blocks_per_sm,
    int *out_trellis_lowm_blocks_per_sm,
    int *out_trellis_mma_blocks_per_sm)
{
  const DeviceCaps caps = query_current_device_caps();
  if (out_sm_count) *out_sm_count = caps.sm_count;
  if (out_cc_major) *out_cc_major = caps.cc_major;
  if (out_cc_minor) *out_cc_minor = caps.cc_minor;
  if (out_l2_bytes) *out_l2_bytes = caps.l2_bytes;
  if (out_supports_pdl) *out_supports_pdl = caps.supports_pdl ? 1 : 0;
  // CUDA-only occupancy estimates aren't meaningful for the HIP dispatch.
  if (out_b5c_lowm_blocks_per_sm) *out_b5c_lowm_blocks_per_sm = 0;
  if (out_trellis_lowm_blocks_per_sm) *out_trellis_lowm_blocks_per_sm = 0;
  if (out_trellis_mma_blocks_per_sm) *out_trellis_mma_blocks_per_sm = 0;
  return caps.sm_count > 0 ? 0 : -1;
}

void st_prepare_trellis_h4_tables(
    const float *tbl2_f32,
    const float *tbl3_f32,
    const float *tbl4_f32,
    const float *tbl5_f32,
    void *out_h4_host)
{
  prepare_trellis_h4_tables_host(
      tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32,
      reinterpret_cast<TrellisH4Tables *>(out_h4_host));
}

size_t st_trellis_h4_tables_bytes() {
  return sizeof(TrellisH4Tables);
}

// ---------------------------------------------------------------------------
// 1. CPU Load-Time OpenMP Swizzlers (`rg16`, `rg8`, and Trellis `cc2`)
// ---------------------------------------------------------------------------
void st_swizzle_b5c_hmma(
    const int8_t *numbers,
    const uint16_t *scales_f16,
    int rows,
    int cols,
    uint32_t *out_words,
    uint32_t *out_scales)
{
  b5c::swizzle_b5c_hmma(numbers, scales_f16, rows, cols, out_words, out_scales);
}

void st_swizzle_b5c_rg8(
    const int8_t *numbers,
    const uint16_t *scales_f16,
    int rows,
    int cols,
    uint32_t *out_words,
    uint32_t *out_scales)
{
  b5c::swizzle_b5c_rg8(numbers, scales_f16, rows, cols, out_words, out_scales);
}

void st_swizzle_trellis_packed(
    const uint8_t *planes_flat,
    int eb,
    int rows,
    int cols,
    int bits,
    uint32_t *out_words)
{
  swizzle_trellis_packed(planes_flat, eb, rows, cols, bits, out_words);
}

} // extern C
} // namespace sglang_trellis::hip
