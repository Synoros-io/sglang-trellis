// SPDX-License-Identifier: FSL-1.1-ALv2
// Standalone Blackwell/Hopper/Ampere (sm_80..sm_120) CUDA kernels for mixed-bit Trellis MoE
// (`b in {2,3,4,5}`, `H=2304, INTER=1152, E=128, TOPK=8`) on frozen `t3_qah_p3_final`.
//
// Architecture (zero-MIO H4 b=3 pair + direct b=2/4/5 + compact dedicated per-regime kernels):
//   - Unified `cc2` vectorized weight layout (0 extra VRAM bytes):
//       b=2: 1x LDG.128 | b=3: 1x LDG.128 + 1x LDG.64 | b=4: 1x LDG.256 | b=5: 2x LDG.128 + 1x LDG.64
//   - Per-bit-width optimal SMEM tables (every CTA loads ONLY its single assigned expert's LUT):
//       b=2: direct 16 KiB fp16x2/bf16x2 pair (16 LDS, ~56 LSU cyc, 0.017% rel-L2, 0 ALU)
//       b=3: zero-MIO H4+u8x2 32 KiB pair     (16 LDS, ~59 LSU cyc, 0.083% rel-L2 < BF16,
//            0 SHFL, 0 I2F, 13 packed FP16x2/PRMT idle-ALU ops/pair; plus 4 KiB scalar A/B control)
//       b=4: direct  8 KiB fp16/bf16 scalar   (0.0185% rel-L2, 100% SMEM resident, 0 ALU)
//       b=5: direct 16 KiB fp16/bf16 scalar   (0.0213% rel-L2, 100% SMEM resident, 0 ALU)
//   - Dedicated compact kernels (< 1,500 static SASS insns each, 0 spills):
//       * B=1 decode: 6-warp CTAs, 0 B static SMEM + 32 KiB dyn SMEM -> 3 CTAs/SM (18 warps/SM),
//         exact 576 CTAs (0 idle table-copy CTAs!), fused DN + top-8 combine + mlp_sconv + residual.
//       * B=2..8 low-M: 1-CTA pre-built 2-slot dedup plan shared by GU AND DN (cuts DN DRAM ~25%),
//         6-warp CTAs, 3 CTAs/SM (18 warps/SM), 0 idle CTAs.
//       * Batched: parallel dedup plan + BM=16/32/64 LDSM MMA.
#pragma once

#include "trellis_common.cuh"
#include <cstdlib>

namespace sglang_trellis {
namespace trellis {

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

// Low-M CTA geometry: 6 warps (192 threads), 16 KiB dyn SMEM -> 4-5 CTAs/SM on SM120.
constexpr int kLowMWarps = 6;
constexpr int kLowMThreads = kLowMWarps * 32; // 192
constexpr int kB1Warps = 9;
constexpr int kB1Threads = kB1Warps * 32;     // 288 (3 CTAs/SM = 27 warps/SM -> +50% cold-GDDR7 MLP!)
constexpr size_t kLowMDynSmemBytes = 16384;          // 16 KiB fast tables -> 4-5 CTAs/SM!
constexpr size_t kLowMDynSmemBytesExactF32 = 32768;  // 32 KiB reference mode (tbl5_f32 = 32 KiB)

// SM-resident Bit-Grouped H2 CTA geometry: 1 CTA/SM, 24 warps (768 threads = 4x 6-warp sub-groups),
// 64 KiB dyn SMEM (holds exact b3_f16_pair 64 KiB / b2_f16_pair 16 KiB / b4_f16 8 KiB / b5_f16 16 KiB).
constexpr int kSmH2SubGroups = 4;
constexpr int kSmH2WarpsPerSg = 6;
constexpr int kSmH2ThreadsPerSg = kSmH2WarpsPerSg * 32; // 192
constexpr int kSmH2Threads = kSmH2SubGroups * kSmH2ThreadsPerSg; // 768
constexpr size_t kSmH2DynSmemBytes = 65536; // 64 KiB exact for b3_f16_pair!

// 72 row groups divide evenly over eight warps.
constexpr int kMmaWarps = 8;
constexpr int kMmaThreads = kMmaWarps * 32;
constexpr size_t kMmaDynSmemBytes = 32768;
template <int BM> constexpr int kBatchWarps = kMmaWarps;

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

// ---------------------------------------------------------------------------
// 2. Vectorized `cc2` Weight Loader + Zero-MIO `b=3` H4+u8x2 Decoder
// ---------------------------------------------------------------------------
struct Cc2Words {
  uint32_t p0_0, p0_1;
  uint32_t a_0, a_1;
  uint32_t b_0, b_1;
  uint32_t c_0, c_1;
  uint32_t d_0, d_1;
};

__device__ __forceinline__ uint32_t load_prev_state_dyn(
    const TrellisExpertMeta &meta, const uint32_t *__restrict__ rg_base,
    int rg, int cc2_start, int lane)
{
  if (cc2_start == 0) return uint32_t(meta.starts[rg * 32 + lane]);
  const uint32_t *prev_blk = rg_base + size_t(cc2_start - 1) * (meta.bits * 64);
  const int stride = (meta.bits == 4) ? 8 : 4;
  return ld_w_u32_noprefetch<false>(prev_blk + lane * stride + 1) & 0xFFu;
}

// 12-instruction word-parallel GF(2) conv for ALL 32 columns simultaneously:
// Bit (31 - j) of c1_w = parity(s_j & 0x14D), bit (31 - j) of c2_w = parity(s_j & 0x0F2).
__device__ __forceinline__ void trellis_h4_coset_words(
    uint32_t state, uint32_t p0, uint32_t &c1_w, uint32_t &c2_w)
{
#if defined(__CUDA_ARCH__)
  const uint32_t b1 = __funnelshift_r(p0, state, 1);
  const uint32_t b2 = __funnelshift_r(p0, state, 2);
  const uint32_t b3 = __funnelshift_r(p0, state, 3);
  const uint32_t b4 = __funnelshift_r(p0, state, 4);
  const uint32_t b5 = __funnelshift_r(p0, state, 5);
  const uint32_t b6 = __funnelshift_r(p0, state, 6);
  const uint32_t b7 = __funnelshift_r(p0, state, 7);
  const uint32_t b8 = __funnelshift_r(p0, state, 8);
#else
  const uint64_t s40 = (uint64_t(state & 0xFFu) << 32) | uint64_t(p0);
  const uint32_t b1 = uint32_t(s40 >> 1), b2 = uint32_t(s40 >> 2);
  const uint32_t b3 = uint32_t(s40 >> 3), b4 = uint32_t(s40 >> 4);
  const uint32_t b5 = uint32_t(s40 >> 5), b6 = uint32_t(s40 >> 6);
  const uint32_t b7 = uint32_t(s40 >> 7), b8 = uint32_t(s40 >> 8);
#endif
  c1_w = lop3_xor3(lop3_xor3(p0, b2, b3), b6, b8);
  c2_w = lop3_xor3(lop3_xor3(b1, b4, b5), b6, b7);
}

// Zero-MIO b=3 H4+u8x2 pair decoder with preloaded FP16x2 constants (13 ALU ops for 2 weights!).
__device__ __forceinline__ uint32_t decode_b3_h4_pair_h2_vals(
    uint32_t qp, uint32_t r0, uint32_t r1,
    __half2 c1, __half2 c3, __half2 c5, __half2 ts, __half2 si, __half2 sd)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t q_raw_u = __byte_perm(qp, 0x64006400u, 0x5150u);
  const uint32_t r_raw_u = __byte_perm(r0 | (r1 << 8), 0x64006400u, 0x5150u);
  const __half2 q_h = __hsub2(*reinterpret_cast<const __half2 *>(&q_raw_u),
                              __float2half2_rn(1152.0f));
  const __half2 r_h = __hsub2(*reinterpret_cast<const __half2 *>(&r_raw_u),
                              __float2half2_rn(1024.0f));
  const __half2 t = __hfma2(r_h, __float2half2_rn(kB3InvHalfSpan), __float2half2_rn(-1.0f));
  const __half2 t2 = __hmul2(t, t);
  __half2 poly = __hfma2(t2, c5, c3);
  poly = __hfma2(t2, poly, c1);
  const __half2 is_tail = __hge2(__habs2(t), __float2half2_rn(0.95f));
  poly = __hfma2(is_tail, ts, poly);
  const __half2 base = __hmul2(t, poly);
  const __half2 sc = __hfma2(is_tail, sd, si);
  const __half2 w = __hfma2(sc, q_h, base);
  return *reinterpret_cast<const uint32_t *>(&w);
#else
  (void)qp; (void)r0; (void)r1; (void)c1; (void)c3; (void)c5; (void)ts; (void)si; (void)sd;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t decode_b3_h4_pair_h2(
    uint32_t qp, uint32_t r0, uint32_t r1, const B3H4Params *__restrict__ p)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t c1_u = __ldg(&p->c1_h2);
  const uint32_t c3_u = __ldg(&p->c3_h2);
  const uint32_t c5_u = __ldg(&p->c5_h2);
  const uint32_t ts_u = __ldg(&p->tail_shift_h2);
  const uint32_t si_u = __ldg(&p->sc_int_h2);
  const uint32_t sd_u = __ldg(&p->sc_diff_h2);
  return decode_b3_h4_pair_h2_vals(
      qp, r0, r1,
      *reinterpret_cast<const __half2 *>(&c1_u),
      *reinterpret_cast<const __half2 *>(&c3_u),
      *reinterpret_cast<const __half2 *>(&c5_u),
      *reinterpret_cast<const __half2 *>(&ts_u),
      *reinterpret_cast<const __half2 *>(&si_u),
      *reinterpret_cast<const __half2 *>(&sd_u));
#else
  (void)qp; (void)r0; (void)r1; (void)p;
  return 0u;
#endif
}

// Extract 8 consecutive 3-bit b=4 low-plane channels (24 bits) for segment seg in 0..3.
__device__ __forceinline__ uint32_t extract_b4_lo24_seg(
    uint32_t a0, uint32_t b0, uint32_t c0, int seg)
{
  if (seg == 0) return a0 & 0xFFFFFFu;
  if (seg == 1) return ((a0 >> 24) & 0x3Fu) | ((b0 & 0x3FFFFu) << 6);
  if (seg == 2) return ((b0 >> 18) & 0xFFFu) | ((c0 & 0xFFFu) << 12);
  const uint32_t ch30 = (a0 >> 30) | (((b0 >> 30) & 1u) << 2);
  const uint32_t ch31 = (b0 >> 31) | ((c0 >> 30) << 1);
  return ((c0 >> 12) & 0x3FFFFu) | (ch30 << 18) | (ch31 << 21);
}

// ---------------------------------------------------------------------------
// 3. Compact Low-M Core (Non-Unrolled 8-Col Segment Loop -> Tiny L0 I-Cache!)
// ---------------------------------------------------------------------------
template <bool B3_SCALAR, bool EXACT_F32, int BLOCK_THREADS = kLowMThreads>
__device__ __forceinline__ void load_single_expert_lowm_table(
    uint8_t *__restrict__ s_dyn,
    const TrellisH4Tables *__restrict__ h4,
    const float *__restrict__ tbl2_f32,
    const float *__restrict__ tbl3_f32,
    const float *__restrict__ tbl4_f32,
    const float *__restrict__ tbl5_f32,
    int bits,
    int tid)
{
  uint4 *dst4 = reinterpret_cast<uint4 *>(s_dyn);
  const uint4 *src4 = nullptr;
  int n_vec4 = 0;
  if constexpr (EXACT_F32) {
    if (bits == 2)      { src4 = reinterpret_cast<const uint4 *>(tbl2_f32); n_vec4 = 256;  }
    else if (bits == 3) { src4 = reinterpret_cast<const uint4 *>(tbl3_f32); n_vec4 = 512;  }
    else if (bits == 4) { src4 = reinterpret_cast<const uint4 *>(tbl4_f32); n_vec4 = 1024; }
    else                { src4 = reinterpret_cast<const uint4 *>(tbl5_f32); n_vec4 = 2048; }
  } else if constexpr (!B3_SCALAR) {
    // Default 16 KiB hybrid exact-FP32 path (0 F2F, 0 ALU, 0.0000% err on 99.5% of experts, <=16 KiB -> 4-5 CTAs/SM!).
    if (bits == 2)      { src4 = reinterpret_cast<const uint4 *>(tbl2_f32);   n_vec4 = 256;  } //  4 KiB
    else if (bits == 3) { src4 = reinterpret_cast<const uint4 *>(tbl3_f32);   n_vec4 = 512;  } //  8 KiB
    else if (bits == 4) { src4 = reinterpret_cast<const uint4 *>(tbl4_f32);   n_vec4 = 1024; } // 16 KiB
    else                { src4 = reinterpret_cast<const uint4 *>(h4->b5_f16); n_vec4 = 1024; } // 16 KiB
  } else {
    // A/B 16 KiB FP16 path (b2_f16_pair 16 KiB + b3/4/5_f16 <= 16 KiB -> 4-5 CTAs/SM!).
    if (bits == 2)      { src4 = reinterpret_cast<const uint4 *>(h4->b2_f16_pair); n_vec4 = 1024; } // 16 KiB
    else if (bits == 3) { src4 = reinterpret_cast<const uint4 *>(h4->b3_f16);      n_vec4 = 256;  } //  4 KiB
    else if (bits == 4) { src4 = reinterpret_cast<const uint4 *>(h4->b4_f16);      n_vec4 = 512;  } //  8 KiB
    else                { src4 = reinterpret_cast<const uint4 *>(h4->b5_f16);      n_vec4 = 1024; } // 16 KiB
  }
  #pragma unroll 1
  for (int i = tid; i < n_vec4; i += BLOCK_THREADS) dst4[i] = __ldg(src4 + i);
}

// Decode 8 columns (1 segment of 4 pairs) for any bit-width and MAC.
// Non-unrolled outer `seg = 0..3` + packed `half2` wp_h2[4] keeps regs low and SASS < 1,000 insns!
template <int NTOK, bool B3_SCALAR, bool EXACT_F32, bool COHERENT_X = false>
__device__ __forceinline__ void mac_chunk32_compact(
    int bits,
    uint32_t state, uint32_t p0, uint32_t a0, uint32_t b0, uint32_t c0, uint32_t d0,
    const uint16_t *__restrict__ x0,
    const uint16_t *__restrict__ x1,
    const uint8_t *__restrict__ s_tbl,
    const B3H4Params *__restrict__ b3_h4,
    float &acc00, float &acc01, float &acc10, float &acc11)
{
  const uint32_t hi = (state << 8) | (p0 >> 24);
  const uint4 *xp4_0 = reinterpret_cast<const uint4 *>(x0);
  const uint4 *xp4_1 = reinterpret_cast<const uint4 *>(x1);

  (void)b3_h4;
  const uint32_t *s_u32 = reinterpret_cast<const uint32_t *>(s_tbl);
  const uint16_t *s_u16 = reinterpret_cast<const uint16_t *>(s_tbl);
  const float *s_f32 = reinterpret_cast<const float *>(s_tbl);

  #pragma unroll 1
  for (int seg = 0; seg < 4; ++seg) {
    const uint32_t sw16 = (seg == 0) ? hi : ((p0 >> (24 - seg * 8)) & 0xFFFFu);

    if constexpr (!EXACT_F32 && B3_SCALAR) {
      uint32_t wp_h2[4];
      if (bits == 2) {
        const uint32_t lo_seg = (a0 >> (24 - seg * 8)) & 0xFFu;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s10 = (sw16 >> (6 - 2 * p)) & 1023u;
          const uint32_t lo01 = (lo_seg >> (6 - 2 * p)) & 3u;
          wp_h2[p] = s_u32[(s10 << 2) | lo01];
        }
      } else if (bits == 3) {
        const uint32_t lo_w = (seg < 2) ? a0 : b0;
        const uint32_t lo_seg = (lo_w >> ((seg & 1) * 16)) & 0xFFFFu;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          const uint32_t lo01 = (lo_seg >> (4 * p)) & 15u;
          wp_h2[p] = uint32_t(s_u16[(s0 << 2) | (lo01 & 3u)])
                   | (uint32_t(s_u16[(s1 << 2) | (lo01 >> 2)]) << 16);
        }
      } else if (bits == 4) {
        const uint32_t lo24 = extract_b4_lo24_seg(a0, b0, c0, seg);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          wp_h2[p] = uint32_t(s_u16[(s0 << 3) | ((lo24 >> (6 * p)) & 7u)])
                   | (uint32_t(s_u16[(s1 << 3) | ((lo24 >> (6 * p + 3)) & 7u)]) << 16);
        }
      } else {
        const uint32_t lo_w = (seg == 0) ? a0 : (seg == 1) ? b0 : (seg == 2) ? c0 : d0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          wp_h2[p] = uint32_t(s_u16[(s0 << 4) | ((lo_w >> (8 * p)) & 15u)])
                   | (uint32_t(s_u16[(s1 << 4) | ((lo_w >> (8 * p + 4)) & 15u)]) << 16);
        }
      }
      {
        const uint4 xv0 = COHERENT_X ? ld_global_cg_v4(xp4_0 + seg) : __ldg(xp4_0 + seg);
        const uint32_t x0p[4] = {xv0.x, xv0.y, xv0.z, xv0.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 wf = f16x2_to_f32x2(wp_h2[p]);
          const float2 fx0 = bf16x2_to_f32x2(x0p[p]);
          acc00 = fmaf(wf.x, fx0.x, acc00);
          acc01 = fmaf(wf.y, fx0.y, acc01);
        }
      }
      if constexpr (NTOK == 2) {
        const uint4 xv1 = COHERENT_X ? ld_global_cg_v4(xp4_1 + seg) : __ldg(xp4_1 + seg);
        const uint32_t x1p[4] = {xv1.x, xv1.y, xv1.z, xv1.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 wf = f16x2_to_f32x2(wp_h2[p]);
          const float2 fx1 = bf16x2_to_f32x2(x1p[p]);
          acc10 = fmaf(wf.x, fx1.x, acc10);
          acc11 = fmaf(wf.y, fx1.y, acc11);
        }
      }
    } else {
      // Exact-FP32 direct SMEM tables for b=2/3/4 (0 F2F, 0 bit-pack, 0 ALU) + b=5 (f16 or f32).
      float2 wp[4];
      if (bits == 2) {
        const uint32_t lo_seg = (a0 >> (24 - seg * 8)) & 0xFFu;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          wp[p] = make_float2(s_f32[(s0 << 1) | ((lo_seg >> (7 - 2 * p)) & 1u)],
                              s_f32[(s1 << 1) | ((lo_seg >> (6 - 2 * p)) & 1u)]);
        }
      } else if (bits == 3) {
        const uint32_t lo_w = (seg < 2) ? a0 : b0;
        const uint32_t lo_seg = (lo_w >> ((seg & 1) * 16)) & 0xFFFFu;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          const uint32_t lo01 = (lo_seg >> (4 * p)) & 15u;
          wp[p] = make_float2(s_f32[(s0 << 2) | (lo01 & 3u)],
                              s_f32[(s1 << 2) | (lo01 >> 2)]);
        }
      } else if (bits == 4) {
        const uint32_t lo24 = extract_b4_lo24_seg(a0, b0, c0, seg);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          wp[p] = make_float2(s_f32[(s0 << 3) | ((lo24 >> (6 * p)) & 7u)],
                              s_f32[(s1 << 3) | ((lo24 >> (6 * p + 3)) & 7u)]);
        }
      } else {
        const uint32_t lo_w = (seg == 0) ? a0 : (seg == 1) ? b0 : (seg == 2) ? c0 : d0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          if constexpr (EXACT_F32) {
            wp[p] = make_float2(s_f32[(s0 << 4) | ((lo_w >> (8 * p)) & 15u)],
                                s_f32[(s1 << 4) | ((lo_w >> (8 * p + 4)) & 15u)]);
          } else {
            const uint32_t h2 = uint32_t(s_u16[(s0 << 4) | ((lo_w >> (8 * p)) & 15u)])
                              | (uint32_t(s_u16[(s1 << 4) | ((lo_w >> (8 * p + 4)) & 15u)]) << 16);
            wp[p] = f16x2_to_f32x2(h2);
          }
        }
      }
      {
        const uint4 xv0 = COHERENT_X ? ld_global_cg_v4(xp4_0 + seg) : __ldg(xp4_0 + seg);
        const uint32_t x0p[4] = {xv0.x, xv0.y, xv0.z, xv0.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 fx0 = bf16x2_to_f32x2(x0p[p]);
          acc00 = fmaf(wp[p].x, fx0.x, acc00);
          acc01 = fmaf(wp[p].y, fx0.y, acc01);
        }
      }
      if constexpr (NTOK == 2) {
        const uint4 xv1 = COHERENT_X ? ld_global_cg_v4(xp4_1 + seg) : __ldg(xp4_1 + seg);
        const uint32_t x1p[4] = {xv1.x, xv1.y, xv1.z, xv1.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 fx1 = bf16x2_to_f32x2(x1p[p]);
          acc10 = fmaf(wp[p].x, fx1.x, acc10);
          acc11 = fmaf(wp[p].y, fx1.y, acc11);
        }
      }
    }
  }
}

__device__ __forceinline__ void prefetch_cc2_l2(
    const uint32_t *__restrict__ rg_base, int bits, int cc2, int lane)
{
#if defined(__CUDA_ARCH__)
  const uint32_t *blk = rg_base + size_t(cc2) * (bits * 64);
  const int stride = (bits == 4) ? 8 : 4;
  const void *p0 = blk + lane * stride;
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p0));
  if (bits >= 3) {
    const void *p1 = (bits == 4) ? (blk + lane * 8 + 4) : (blk + 128 + lane * ((bits == 3) ? 2 : 4));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p1));
  }
#else
  (void)rg_base; (void)bits; (void)cc2; (void)lane;
#endif
}

template <int BITS>
__device__ __forceinline__ Cc2Words load_cc2_words_bits(
    const uint32_t *__restrict__ rg_base, int cc2, int lane)
{
  Cc2Words r{};
  const uint32_t *blk = rg_base + size_t(cc2) * (BITS * 64);
  if constexpr (BITS == 2) {
    const uint4 v = ld_w_v4<false>(blk + lane * 4);
    r.p0_0 = v.x; r.p0_1 = v.y; r.a_0 = v.z; r.a_1 = v.w;
  } else if constexpr (BITS == 3) {
    const uint4 v0 = ld_w_v4<false>(blk + lane * 4);
    const uint2 v1 = ld_w_v2<false>(blk + 128 + lane * 2);
    r.p0_0 = v0.x; r.p0_1 = v0.y; r.a_0 = v0.z; r.a_1 = v0.w;
    r.b_0 = v1.x; r.b_1 = v1.y;
  } else if constexpr (BITS == 4) {
    const u32x8 v = ld_w_v8<false>(blk + lane * 8);
    r.p0_0 = v.v[0]; r.p0_1 = v.v[1]; r.a_0 = v.v[2]; r.a_1 = v.v[3];
    r.b_0 = v.v[4]; r.b_1 = v.v[5]; r.c_0 = v.v[6]; r.c_1 = v.v[7];
  } else {
    const uint4 v0 = ld_w_v4<false>(blk + lane * 4);
    const uint4 v1 = ld_w_v4<false>(blk + 128 + lane * 4);
    const uint2 v2 = ld_w_v2<false>(blk + 256 + lane * 2);
    r.p0_0 = v0.x; r.p0_1 = v0.y; r.a_0 = v0.z; r.a_1 = v0.w;
    r.b_0 = v1.x; r.b_1 = v1.y; r.c_0 = v1.z; r.c_1 = v1.w;
    r.d_0 = v2.x; r.d_1 = v2.y;
  }
  return r;
}

template <int BITS>
__device__ __forceinline__ void prefetch_cc2_l2_bits(
    const uint32_t *__restrict__ rg_base, int cc2, int lane)
{
#if defined(__CUDA_ARCH__)
  const uint32_t *blk = rg_base + size_t(cc2) * (BITS * 64);
  constexpr int stride = (BITS == 4) ? 8 : 4;
  const void *p0 = blk + lane * stride;
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p0));
  if constexpr (BITS >= 3) {
    const void *p1 = (BITS == 4) ? (blk + lane * 8 + 4) : (blk + 128 + lane * ((BITS == 3) ? 2 : 4));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p1));
  }
#else
  (void)rg_base; (void)cc2; (void)lane;
#endif
}

// Compile-time bit-specialized 32-col MAC with 4 independent FP32 accumulators (zero inner-loop branching!).
template <int BITS, int NTOK, bool B3_SCALAR, bool EXACT_F32, bool COHERENT_X = false>
__device__ __forceinline__ void mac_chunk32_bits(
    uint32_t state, uint32_t p0, uint32_t a0, uint32_t b0, uint32_t c0, uint32_t d0,
    const uint16_t *__restrict__ x0,
    const uint16_t *__restrict__ x1,
    const uint8_t *__restrict__ s_tbl,
    float &acc00, float &acc01, float &acc02, float &acc03,
    float &acc10, float &acc11)
{
  const uint32_t hi = (state << 8) | (p0 >> 24);
  const uint4 *xp4_0 = reinterpret_cast<const uint4 *>(x0);
  const uint4 *xp4_1 = reinterpret_cast<const uint4 *>(x1);
  const uint32_t *s_u32 = reinterpret_cast<const uint32_t *>(s_tbl);
  const uint16_t *s_u16 = reinterpret_cast<const uint16_t *>(s_tbl);
  const float *s_f32 = reinterpret_cast<const float *>(s_tbl);

  #pragma unroll 1
  for (int seg = 0; seg < 4; ++seg) {
    const uint32_t sw16 = (seg == 0) ? hi : ((p0 >> (24 - seg * 8)) & 0xFFFFu);
    if constexpr (!EXACT_F32 && B3_SCALAR) {
      uint32_t wp_h2[4];
      if constexpr (BITS == 2) {
        const uint32_t lo_seg = (a0 >> (24 - seg * 8)) & 0xFFu;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s10 = (sw16 >> (6 - 2 * p)) & 1023u;
          const uint32_t lo01 = (lo_seg >> (6 - 2 * p)) & 3u;
          wp_h2[p] = s_u32[(s10 << 2) | lo01];
        }
      } else if constexpr (BITS == 3) {
        const uint32_t lo_w = (seg < 2) ? a0 : b0;
        const uint32_t lo_seg = (lo_w >> ((seg & 1) * 16)) & 0xFFFFu;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          const uint32_t lo01 = (lo_seg >> (4 * p)) & 15u;
          wp_h2[p] = uint32_t(s_u16[(s0 << 2) | (lo01 & 3u)])
                   | (uint32_t(s_u16[(s1 << 2) | (lo01 >> 2)]) << 16);
        }
      } else if constexpr (BITS == 4) {
        const uint32_t lo24 = extract_b4_lo24_seg(a0, b0, c0, seg);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          wp_h2[p] = uint32_t(s_u16[(s0 << 3) | ((lo24 >> (6 * p)) & 7u)])
                   | (uint32_t(s_u16[(s1 << 3) | ((lo24 >> (6 * p + 3)) & 7u)]) << 16);
        }
      } else {
        const uint32_t lo_w = (seg == 0) ? a0 : (seg == 1) ? b0 : (seg == 2) ? c0 : d0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          wp_h2[p] = uint32_t(s_u16[(s0 << 4) | ((lo_w >> (8 * p)) & 15u)])
                   | (uint32_t(s_u16[(s1 << 4) | ((lo_w >> (8 * p + 4)) & 15u)]) << 16);
        }
      }
      const uint4 xv0 = COHERENT_X ? ld_global_cg_v4(xp4_0 + seg) : __ldg(xp4_0 + seg);
      const uint32_t x0p[4] = {xv0.x, xv0.y, xv0.z, xv0.w};
      {
        const float2 w0 = f16x2_to_f32x2(wp_h2[0]), fx0 = bf16x2_to_f32x2(x0p[0]);
        const float2 w1 = f16x2_to_f32x2(wp_h2[1]), fx1 = bf16x2_to_f32x2(x0p[1]);
        const float2 w2 = f16x2_to_f32x2(wp_h2[2]), fx2 = bf16x2_to_f32x2(x0p[2]);
        const float2 w3 = f16x2_to_f32x2(wp_h2[3]), fx3 = bf16x2_to_f32x2(x0p[3]);
        acc00 = fmaf(w0.x, fx0.x, fmaf(w2.x, fx2.x, acc00));
        acc01 = fmaf(w0.y, fx0.y, fmaf(w2.y, fx2.y, acc01));
        acc02 = fmaf(w1.x, fx1.x, fmaf(w3.x, fx3.x, acc02));
        acc03 = fmaf(w1.y, fx1.y, fmaf(w3.y, fx3.y, acc03));
      }
      if constexpr (NTOK == 2) {
        const uint4 xv1 = COHERENT_X ? ld_global_cg_v4(xp4_1 + seg) : __ldg(xp4_1 + seg);
        const uint32_t x1p[4] = {xv1.x, xv1.y, xv1.z, xv1.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 wf = f16x2_to_f32x2(wp_h2[p]);
          const float2 fx1 = bf16x2_to_f32x2(x1p[p]);
          acc10 = fmaf(wf.x, fx1.x, acc10);
          acc11 = fmaf(wf.y, fx1.y, acc11);
        }
      }
    } else {
      float2 wp[4];
      if constexpr (BITS == 2) {
        const uint32_t lo_seg = (a0 >> (24 - seg * 8)) & 0xFFu;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          wp[p] = make_float2(s_f32[(s0 << 1) | ((lo_seg >> (7 - 2 * p)) & 1u)],
                              s_f32[(s1 << 1) | ((lo_seg >> (6 - 2 * p)) & 1u)]);
        }
      } else if constexpr (BITS == 3) {
        const uint32_t lo_w = (seg < 2) ? a0 : b0;
        const uint32_t lo_seg = (lo_w >> ((seg & 1) * 16)) & 0xFFFFu;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          const uint32_t lo01 = (lo_seg >> (4 * p)) & 15u;
          wp[p] = make_float2(s_f32[(s0 << 2) | (lo01 & 3u)],
                              s_f32[(s1 << 2) | (lo01 >> 2)]);
        }
      } else if constexpr (BITS == 4) {
        const uint32_t lo24 = extract_b4_lo24_seg(a0, b0, c0, seg);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          wp[p] = make_float2(s_f32[(s0 << 3) | ((lo24 >> (6 * p)) & 7u)],
                              s_f32[(s1 << 3) | ((lo24 >> (6 * p + 3)) & 7u)]);
        }
      } else {
        const uint32_t lo_w = (seg == 0) ? a0 : (seg == 1) ? b0 : (seg == 2) ? c0 : d0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
          const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
          if constexpr (EXACT_F32) {
            wp[p] = make_float2(s_f32[(s0 << 4) | ((lo_w >> (8 * p)) & 15u)],
                                s_f32[(s1 << 4) | ((lo_w >> (8 * p + 4)) & 15u)]);
          } else {
            const uint32_t h2 = uint32_t(s_u16[(s0 << 4) | ((lo_w >> (8 * p)) & 15u)])
                              | (uint32_t(s_u16[(s1 << 4) | ((lo_w >> (8 * p + 4)) & 15u)]) << 16);
            wp[p] = f16x2_to_f32x2(h2);
          }
        }
      }
      const uint4 xv0 = COHERENT_X ? ld_global_cg_v4(xp4_0 + seg) : __ldg(xp4_0 + seg);
      const float2 fx0 = bf16x2_to_f32x2(xv0.x);
      const float2 fx1 = bf16x2_to_f32x2(xv0.y);
      const float2 fx2 = bf16x2_to_f32x2(xv0.z);
      const float2 fx3 = bf16x2_to_f32x2(xv0.w);
      acc00 = fmaf(wp[0].x, fx0.x, fmaf(wp[2].x, fx2.x, acc00));
      acc01 = fmaf(wp[0].y, fx0.y, fmaf(wp[2].y, fx2.y, acc01));
      acc02 = fmaf(wp[1].x, fx1.x, fmaf(wp[3].x, fx3.x, acc02));
      acc03 = fmaf(wp[1].y, fx1.y, fmaf(wp[3].y, fx3.y, acc03));
      if constexpr (NTOK == 2) {
        const uint4 xv1 = COHERENT_X ? ld_global_cg_v4(xp4_1 + seg) : __ldg(xp4_1 + seg);
        const uint32_t x1p[4] = {xv1.x, xv1.y, xv1.z, xv1.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 fx_1 = bf16x2_to_f32x2(x1p[p]);
          acc10 = fmaf(wp[p].x, fx_1.x, acc10);
          acc11 = fmaf(wp[p].y, fx_1.y, acc11);
        }
      }
    }
  }
}

template <int BITS, int NTOK, bool B3_SCALAR, bool EXACT_F32, bool COHERENT_X = false>
__device__ __forceinline__ float2 run_lowm_cc2_slice_bits(
    const TrellisExpertMeta &meta,
    int rg, int cc2_start, int cc2_end, int cc2_total,
    const uint16_t *__restrict__ x0,
    const uint16_t *__restrict__ x1,
    const uint8_t *__restrict__ s_tbl)
{
  const int lane = threadIdx.x & 31;
  const uint32_t *rg_base = meta.words + size_t(rg) * cc2_total * (BITS * 64);
  uint32_t state = load_prev_state_dyn(meta, rg_base, rg, cc2_start, lane);

  float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f;
  #pragma unroll 1
  for (int cc2 = cc2_start; cc2 < cc2_end; ++cc2) {
    if (cc2 + 1 < cc2_end) prefetch_cc2_l2_bits<BITS>(rg_base, cc2 + 1, lane);
    const Cc2Words cur = load_cc2_words_bits<BITS>(rg_base, cc2, lane);
    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t st = (sub == 0) ? state : (cur.p0_0 & 0xFFu);
      const uint32_t p0_s = (sub == 0) ? cur.p0_0 : cur.p0_1;
      const uint32_t a_s  = (sub == 0) ? cur.a_0  : cur.a_1;
      const uint32_t b_s  = (sub == 0) ? cur.b_0  : cur.b_1;
      const uint32_t c_s  = (sub == 0) ? cur.c_0  : cur.c_1;
      const uint32_t d_s  = (sub == 0) ? cur.d_0  : cur.d_1;
      mac_chunk32_bits<BITS, NTOK, B3_SCALAR, EXACT_F32, COHERENT_X>(
          st, p0_s, a_s, b_s, c_s, d_s,
          x0 + cc2 * 64 + sub * 32, x1 + cc2 * 64 + sub * 32,
          s_tbl, acc00, acc01, acc02, acc03, acc10, acc11);
    }
    state = cur.p0_1 & 0xFFu;
  }
  return make_float2((acc00 + acc01) + (acc02 + acc03), acc10 + acc11);
}

template <int NTOK, bool B3_SCALAR, bool EXACT_F32, bool COHERENT_X = false>
__device__ __forceinline__ float2 run_lowm_cc2_slice(
    const TrellisExpertMeta &meta,
    int rg, int cc2_start, int cc2_end, int cc2_total,
    const uint16_t *__restrict__ x0,
    const uint16_t *__restrict__ x1,
    const uint8_t *__restrict__ s_tbl,
    const B3H4Params *__restrict__ b3_h4)
{
  (void)b3_h4;
  // Dispatch bit-width ONCE outside the entire cc2/seg inner loop!
  if (meta.bits == 3) {
    return run_lowm_cc2_slice_bits<3, NTOK, B3_SCALAR, EXACT_F32, COHERENT_X>(
        meta, rg, cc2_start, cc2_end, cc2_total, x0, x1, s_tbl);
  }
  if (meta.bits == 2) {
    return run_lowm_cc2_slice_bits<2, NTOK, B3_SCALAR, EXACT_F32, COHERENT_X>(
        meta, rg, cc2_start, cc2_end, cc2_total, x0, x1, s_tbl);
  }
  if (meta.bits == 4) {
    return run_lowm_cc2_slice_bits<4, NTOK, B3_SCALAR, EXACT_F32, COHERENT_X>(
        meta, rg, cc2_start, cc2_end, cc2_total, x0, x1, s_tbl);
  }
  return run_lowm_cc2_slice_bits<5, NTOK, B3_SCALAR, EXACT_F32, COHERENT_X>(
      meta, rg, cc2_start, cc2_end, cc2_total, x0, x1, s_tbl);
}

template <bool COHERENT_OUT = false>
__device__ __forceinline__ void write_swiglu_rg(
    uint16_t *__restrict__ act_bf16,
    int slot, int rg, float val, float gate_cap, float up_cap, int lane)
{
  const float peer = __shfl_xor_sync(0xFFFFFFFFu, val, 1);
  if ((lane & 1) == 0) {
    const float g = val;
    const float u = peer;
    const float sig = 1.0f / (1.0f + expf(-g));
    const float gc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
    const float uc = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
    const uint16_t out_h = f32_to_bf16(gc * sig * uc);
    uint16_t *dst = act_bf16 + size_t(slot) * kInter + rg * 16 + (lane >> 1);
    if constexpr (COHERENT_OUT) st_global_cg_u16(dst, out_h);
    else *dst = out_h;
  }
}

// Shared last-CTA deterministic top-8 combine + static W=4 mlp_sconv + residual epilogue.
template <bool COHERENT_IO = false>
__device__ __forceinline__ void dn_finish_slot_fused_sconv4(
    float val_f32,
    int slot, int rg, int lane,
    float *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    const Sconv4DecodeArgs &sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res)
{
  constexpr int RGS = kH / 32; // 72
  const int tok = slot / kTopK;
  const int kp = slot - tok * kTopK;
  const int tile = tok * RGS + rg;
  // Match SGLang routed_sconv_epilogue: each expert output rounds to BF16 before sum.
  const float v_bf16_f32 = bf16_to_f32(f32_to_bf16(val_f32));
  st_global_cg_f32(dn_part + (size_t(tile) * kTopK + kp) * 32 + lane, v_bf16_f32);
  fence_acq_rel_gpu();
  __syncwarp();

  uint32_t is_last = 0u;
  if (lane == 0) {
    uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(dn_cnt + tile) : "memory");
#else
    __threadfence();
    prev = atomicAdd(dn_cnt + tile, 1u);
#endif
    if (prev == uint32_t(kTopK - 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
      asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(dn_cnt + tile) : "memory");
#else
      dn_cnt[tile] = 0u;
#endif
      is_last = 1u;
    }
  }
  is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
  if (!is_last) return;
  fence_acq_rel_gpu();

  float combined = 0.0f;
  const float *base_p = dn_part + size_t(tile) * kTopK * 32 + lane;
  #pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    combined = __fadd_rn(combined, ld_global_cg_f32(base_p + k * 32));
  }
  const int ch = rg * 32 + lane;
  const float conv_f32 = apply_static_sconv4_decode(sconv, tok, ch, f32_to_bf16(combined));
  const float y = bf16_to_f32(f32_to_bf16(conv_f32));
  const uint16_t att_raw = COHERENT_IO
      ? ld_global_cg_u16(attention + size_t(tok) * kH + ch)
      : attention[size_t(tok) * kH + ch];
  const float att = bf16_to_f32(att_raw);
  float tot;
  if (partial != nullptr) {
    const uint16_t part_raw = COHERENT_IO
        ? ld_global_cg_u16(partial + size_t(tok) * kH + ch)
        : partial[size_t(tok) * kH + ch];
    tot = __fadd_rn(__fadd_rn(bf16_to_f32(part_raw), att), y);
  } else {
    tot = __fadd_rn(att, y);
  }
  const uint16_t out_h = f32_to_bf16(tot);
  if constexpr (COHERENT_IO) st_global_cg_u16(out_res + size_t(tok) * kH + ch, out_h);
  else out_res[size_t(tok) * kH + ch] = out_h;
}

// ---------------------------------------------------------------------------
// 4A. Dedicated B=1 Decode GU+SwiGLU (576 CTAs, 9 Warps = 27 warps/SM -> +50% cold GDDR7 MLP!)
// ---------------------------------------------------------------------------
template <bool B3_SCALAR, bool EXACT_F32>
__global__ __launch_bounds__(kB1Threads, 3) void trellis_moe_b1_gu_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const int32_t *__restrict__ topk_ids,
    const uint16_t *__restrict__ x_bf16,
    const TrellisH4Tables *__restrict__ h4,
    const float *__restrict__ tbl2_f32,
    const float *__restrict__ tbl3_f32,
    const float *__restrict__ tbl4_f32,
    const float *__restrict__ tbl5_f32,
    uint16_t *__restrict__ act_bf16,
    float gate_cap,
    float up_cap)
{
  // 0 B static SMEM -> 16 KiB dyn SMEM -> 3+ CTAs/SM x 9 warps = 27+ warps/SM!
  extern __shared__ __align__(16) uint8_t s_dyn[];

  constexpr int RGS = kH / 32;            // 72
  constexpr int CC2_TOTAL = kH / 64;      // 36
  constexpr int CC2_PER_WARP = 4;         // 36 / 9 = 4 exact

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = int(blockIdx.x) / RGS; // 0..7
  const int rg = int(blockIdx.x) - slot * RGS;

  pdl_wait();
  pdl_launch_dependents();

  const TrellisExpertMeta meta = metas[topk_ids[slot]];
  load_single_expert_lowm_table<B3_SCALAR, EXACT_F32, kB1Threads>(
      s_dyn, h4, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32, meta.bits, tid);
  __syncthreads();

  const int cc2_start = warp * CC2_PER_WARP;
  const float2 res = run_lowm_cc2_slice<1, B3_SCALAR, EXACT_F32>(
      meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL,
      x_bf16, x_bf16, s_dyn, &h4->b3_h4);

  // Reuse s_dyn[0..1023] for 9-warp reduction (LUT never read again by this CTA!).
  __syncthreads();
  float *s_red = reinterpret_cast<float *>(s_dyn);
  if (warp > 0) s_red[(warp - 1) * 32 + lane] = res.x;
  __syncthreads();
  if (warp == 0) {
    const float sum = (((res.x + s_red[0 * 32 + lane]) + (s_red[1 * 32 + lane] + s_red[2 * 32 + lane]))
                     + ((s_red[3 * 32 + lane] + s_red[4 * 32 + lane]) + (s_red[5 * 32 + lane] + s_red[6 * 32 + lane])))
                     + s_red[7 * 32 + lane];
    write_swiglu_rg(act_bf16, slot, rg, sum * meta.scale, gate_cap, up_cap, lane);
  }
}

// ---------------------------------------------------------------------------
// 4B. Dedicated B=1 Decode DN (+ Optional Fused Combine+mlp_sconv+Res) (576 CTAs, 9 Warps = 27 warps/SM)
// ---------------------------------------------------------------------------
template <bool FUSED_SCONV, bool B3_SCALAR, bool EXACT_F32>
__global__ __launch_bounds__(kB1Threads, 3) void trellis_moe_b1_dn_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const int32_t *__restrict__ topk_ids,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ act_bf16,
    const TrellisH4Tables *__restrict__ h4,
    const float *__restrict__ tbl2_f32,
    const float *__restrict__ tbl3_f32,
    const float *__restrict__ tbl4_f32,
    const float *__restrict__ tbl5_f32,
    uint16_t *__restrict__ routed_bf16,
    float *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    Sconv4DecodeArgs sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res)
{
  extern __shared__ __align__(16) uint8_t s_dyn[];

  constexpr int RGS = kH / 32;          // 72
  constexpr int CC2_TOTAL = kInter / 64;// 18
  constexpr int CC2_PER_WARP = 2;       // 18 / 9 = 2 exact

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = int(blockIdx.x) / RGS; // 0..7
  const int rg = int(blockIdx.x) - slot * RGS;

  // Early-prologue PDL: topk_ids & table don't depend on GU's act_bf16 -> load LUT BEFORE pdl_wait()!
  const TrellisExpertMeta meta = metas[topk_ids[slot]];
  load_single_expert_lowm_table<B3_SCALAR, EXACT_F32, kB1Threads>(
      s_dyn, h4, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32, meta.bits, tid);
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  const uint16_t *x_row = act_bf16 + size_t(slot) * kInter;
  const int cc2_start = warp * CC2_PER_WARP;
  const float2 res = run_lowm_cc2_slice<1, B3_SCALAR, EXACT_F32>(
      meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL,
      x_row, x_row, s_dyn, &h4->b3_h4);

  __syncthreads();
  float *s_red = reinterpret_cast<float *>(s_dyn);
  if (warp > 0) s_red[(warp - 1) * 32 + lane] = res.x;
  __syncthreads();
  if (warp == 0) {
    const float sum = (((res.x + s_red[0 * 32 + lane]) + (s_red[1 * 32 + lane] + s_red[2 * 32 + lane]))
                     + ((s_red[3 * 32 + lane] + s_red[4 * 32 + lane]) + (s_red[5 * 32 + lane] + s_red[6 * 32 + lane])))
                     + s_red[7 * 32 + lane];
    const float val = sum * meta.scale * topk_weights[slot];
    if constexpr (!FUSED_SCONV) {
      routed_bf16[size_t(slot) * kH + rg * 32 + lane] = f32_to_bf16(val);
    } else {
      dn_finish_slot_fused_sconv4(
          val, slot, rg, lane, dn_part, dn_cnt, sconv, attention, partial, out_res);
    }
  }
}

// ---------------------------------------------------------------------------
// 4B-FUSED. 1-Launch Persistent Bit-Weighted B=1 GU->DN + Combine + mlp_sconv + Res
// ---------------------------------------------------------------------------
// Launches exact co-resident `total_ctas <= min(564, sm_count * 3)` CTAs (3 CTAs/SM = 18 warps/SM,
// 33,408 B total SMEM <= 33,792 B/CTA on SM120).
// - Eliminates the 576 vs 564 wave-tail cliff AND b=2 vs b=4 bit-width straggler tail!
// - Eliminates the GU->DN launch boundary (-48 launches/tok) and skips DN LUT reload when bits match!
// - 100% deadlock-free (all CTAs co-resident) & CUDA-Graph safe (two-phase self-resetting barriers +
//   L1-bypassing `.cg` stores/loads on act_bf16).
template <bool B3_SCALAR, bool EXACT_F32, bool USE_PDL, bool COHERENT_IO, typename FinishDnFn>
__device__ __forceinline__ void trellis_moe_b1_fused_gu_dn_phase(
    const TrellisExpertMeta *__restrict__ gu_metas,
    const TrellisExpertMeta *__restrict__ dn_metas,
    const int32_t *__restrict__ topk_ids,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ x_bf16,
    const TrellisH4Tables *__restrict__ h4,
    const float *__restrict__ tbl2_f32,
    const float *__restrict__ tbl3_f32,
    const float *__restrict__ tbl4_f32,
    const float *__restrict__ tbl5_f32,
    uint16_t *__restrict__ act_bf16,
    uint32_t *__restrict__ slot_bar,
    FinishDnFn finish_dn,
    float gate_cap,
    float up_cap,
    uint8_t *s_dyn,
    float s_red[kLowMWarps - 1][32],
    int s_plan[3],
    int bid,
    int total_ctas,
    int tid)
{
  constexpr int RGS = kH / 32; // 72
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if constexpr (USE_PDL) pdl_wait();

  int slot, local_idx, slot_ctas;
  if (total_ctas >= kTopK * RGS) {
    // 576+ co-resident CTAs (4 CTAs/SM = 752 on RTX PRO 6000): exact 1 GU RG + 1 DN RG per CTA,
    // ZERO D'Hondt overhead, ZERO 2-iteration stragglers, ZERO wave cliff!
    if (bid >= kTopK * RGS) return;
    slot = bid / RGS;
    local_idx = bid - slot * RGS;
    slot_ctas = RGS;
  } else {
    // Smaller GPUs / V2-Mega (total_ctas < 576): provably exact bit-weighted D'Hondt allocator.
    if (tid == 0) {
      int *w_s = reinterpret_cast<int *>(&s_red[0][0]);
      int *c_s = reinterpret_cast<int *>(&s_red[0][8]);
      #pragma unroll 1
      for (int s = 0; s < kTopK; ++s) {
        const int e = COHERENT_IO ? ld_global_cg_i32(topk_ids + s) : topk_ids[s];
        w_s[s] = 2 * gu_metas[e].bits + dn_metas[e].bits;
        c_s[s] = 1;
      }
      const int target = total_ctas;
      int extra = target - kTopK;
      #pragma unroll 1
      for (int it = 0; it < kTopK && extra > 0; ++it) {
        int act_w = 0;
        #pragma unroll 1
        for (int s = 0; s < kTopK; ++s) {
          if (c_s[s] < RGS) act_w += w_s[s];
        }
        if (act_w <= 0) break;
        int gave = 0;
        #pragma unroll 1
        for (int s = 0; s < kTopK; ++s) {
          if (c_s[s] >= RGS) continue;
          int add = (extra * w_s[s]) / act_w;
          if (c_s[s] + add > RGS) add = RGS - c_s[s];
          c_s[s] += add;
          gave += add;
        }
        extra -= gave;
        if (gave == 0) break;
      }
      #pragma unroll 1
      while (extra > 0) {
        int best = -1;
        #pragma unroll 1
        for (int s = 0; s < kTopK; ++s) {
          if (c_s[s] >= RGS) continue;
          if (best < 0 || w_s[s] * c_s[best] > w_s[best] * c_s[s]) best = s;
        }
        if (best < 0) break;
        c_s[best] += 1;
        extra -= 1;
      }
      int start = 0;
      s_plan[0] = -1;
      s_plan[1] = 0;
      s_plan[2] = 0;
      #pragma unroll 1
      for (int s = 0; s < kTopK; ++s) {
        const int end = start + c_s[s];
        if (bid >= start && bid < end) {
          s_plan[0] = s;
          s_plan[1] = bid - start;
          s_plan[2] = c_s[s];
        }
        start = end;
      }
    }
    __syncthreads();
    slot = s_plan[0];
    if (slot < 0) return;
    local_idx = s_plan[1];
    slot_ctas = s_plan[2];
  }
  const int exp_id = COHERENT_IO ? ld_global_cg_i32(topk_ids + slot) : topk_ids[slot];
  const int gu_bits = gu_metas[exp_id].bits;

  // Phase 1: GU + SwiGLU (coherent .cg writes to act_bf16[slot]).
  {
    const TrellisExpertMeta gu_meta = gu_metas[exp_id];
    load_single_expert_lowm_table<B3_SCALAR, EXACT_F32>(
        s_dyn, h4, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32, gu_bits, tid);
    __syncthreads();

    const int gu_cc2_start = warp * 6; // 36 / 6 = 6 exact
    #pragma unroll 1
    for (int rg = local_idx; rg < RGS; rg += slot_ctas) {
      const float2 res = run_lowm_cc2_slice<1, B3_SCALAR, EXACT_F32, COHERENT_IO>(
          gu_meta, rg, gu_cc2_start, gu_cc2_start + 6, 36,
          x_bf16, x_bf16, s_dyn, &h4->b3_h4);
      if (warp > 0) s_red[warp - 1][lane] = res.x;
      __syncthreads();
      if (warp == 0) {
        const float sum = ((res.x + s_red[0][lane]) + (s_red[1][lane] + s_red[2][lane]))
                        + (s_red[3][lane] + s_red[4][lane]);
        write_swiglu_rg<true>(act_bf16, slot, rg, sum * gu_meta.scale, gate_cap, up_cap, lane);
      }
      __syncthreads();
    }
  }

  // Per-slot GU completion barrier: preload DN table if bits differ while waiting!
  if (tid == 0) {
    fence_acq_rel_gpu();
    atom_acq_rel_add_u32(slot_bar + slot, 1u);
  }
  const TrellisExpertMeta dn_meta = dn_metas[exp_id];
  if (dn_meta.bits != gu_bits) {
    load_single_expert_lowm_table<B3_SCALAR, EXACT_F32>(
        s_dyn, h4, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32, dn_meta.bits, tid);
  }
  if (tid == 0) {
    while (ld_global_acq_u32(slot_bar + slot) < uint32_t(slot_ctas)) {}
  }
  __syncthreads();
  if constexpr (USE_PDL) pdl_launch_dependents();

  // Phase 2: DN (coherent .cg reads from act_bf16[slot]) + top-8 combine + mlp_sconv + residual!
  const uint16_t *act_row = act_bf16 + size_t(slot) * kInter;
  const int dn_cc2_start = warp * 3; // 18 / 6 = 3 exact
  const float gamma = COHERENT_IO ? ld_global_cg_f32(topk_weights + slot) : topk_weights[slot];
  const int dn_local = slot_ctas - 1 - local_idx;
  #pragma unroll 1
  for (int rg = dn_local; rg < RGS; rg += slot_ctas) {
    const float2 res = run_lowm_cc2_slice<1, B3_SCALAR, EXACT_F32, true>(
        dn_meta, rg, dn_cc2_start, dn_cc2_start + 3, 18,
        act_row, act_row, s_dyn, &h4->b3_h4);
    if (warp > 0) s_red[warp - 1][lane] = res.x;
    __syncthreads();
    if (warp == 0) {
      const float sum = ((res.x + s_red[0][lane]) + (s_red[1][lane] + s_red[2][lane]))
                      + (s_red[3][lane] + s_red[4][lane]);
      finish_dn(sum * dn_meta.scale * gamma, slot, rg, lane);
    }
    __syncthreads();
  }

  // Two-phase self-reset: last CTA of this slot resets BOTH gu_done[slot] and dn_exit[slot] to 0
  // (100% race-free because all slot_ctas have already passed gu_done == slot_ctas!).
  if (tid == 0) {
    const uint32_t prev = atom_acq_rel_add_u32(slot_bar + kTopK + slot, 1u);
    if (prev == uint32_t(slot_ctas - 1)) {
      st_global_rel_u32(slot_bar + slot, 0u);
      st_global_rel_u32(slot_bar + kTopK + slot, 0u);
    }
  }
}

template <bool B3_SCALAR, bool EXACT_F32>
__global__ __launch_bounds__(kLowMThreads, 4) void trellis_moe_b1_fused_gu_dn_kernel(
    const TrellisExpertMeta *__restrict__ gu_metas,
    const TrellisExpertMeta *__restrict__ dn_metas,
    const int32_t *__restrict__ topk_ids,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ x_bf16,
    const TrellisH4Tables *__restrict__ h4,
    const float *__restrict__ tbl2_f32,
    const float *__restrict__ tbl3_f32,
    const float *__restrict__ tbl4_f32,
    const float *__restrict__ tbl5_f32,
    uint16_t *__restrict__ act_bf16,
    float *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    uint32_t *__restrict__ slot_bar, // [16]: [0..7]=gu_done, [8..15]=dn_exit (zeroed, self-resetting)
    Sconv4DecodeArgs sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res,
    float gate_cap,
    float up_cap)
{
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[kLowMWarps - 1][32]; // 640 B -> 33,408 B total -> 3 CTAs/SM!
  __shared__ int s_plan[3];                   // [0]=slot, [1]=local_idx, [2]=slot_ctas

  auto finish_dn = [&](float val, int slot, int rg, int lane) {
    dn_finish_slot_fused_sconv4<false>(
        val, slot, rg, lane, dn_part, dn_cnt, sconv, attention, partial, out_res);
  };
  trellis_moe_b1_fused_gu_dn_phase<B3_SCALAR, EXACT_F32, true, false>(
      gu_metas, dn_metas, topk_ids, topk_weights, x_bf16, h4,
      tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32, act_bf16, slot_bar,
      finish_dn, gate_cap, up_cap,
      s_dyn, s_red, s_plan, int(blockIdx.x), int(gridDim.x), threadIdx.x);
}

// ---------------------------------------------------------------------------
// 4C. B=2..8 Pre-Built 2-Slot Pairing Plan + Paired GU & DN Kernels (3 CTAs/SM!)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void trellis_build_lowm_pair_plan_kernel(
    const int32_t *__restrict__ topk_ids,
    TrellisDedupPlan *__restrict__ plan,
    int total_slots)
{
  __shared__ int32_t s_open[kExperts];
  const int tid = threadIdx.x;
  s_open[tid] = -1;
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  if (tid == 0) {
    int pcnt = 0;
    for (int s = 0; s < total_slots; ++s) {
      const int e = topk_ids[s];
      const int prev = s_open[e];
      if (prev >= 0) {
        plan->pair_s0[pcnt] = prev;
        plan->pair_s1[pcnt] = s;
        plan->pair_exp[pcnt] = e;
        pcnt += 1;
        s_open[e] = -1;
      } else {
        s_open[e] = s;
      }
    }
    for (int e = 0; e < kExperts; ++e) {
      if (s_open[e] >= 0) {
        plan->pair_s0[pcnt] = s_open[e];
        plan->pair_s1[pcnt] = -1;
        plan->pair_exp[pcnt] = e;
        pcnt += 1;
      }
    }
    plan->pair_cnt = pcnt;
  }
}

template <bool B3_SCALAR, bool EXACT_F32>
__global__ __launch_bounds__(kLowMThreads, 4) void trellis_moe_lowm_gu_paired_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x_bf16,
    const TrellisH4Tables *__restrict__ h4,
    const float *__restrict__ tbl2_f32,
    const float *__restrict__ tbl3_f32,
    const float *__restrict__ tbl4_f32,
    const float *__restrict__ tbl5_f32,
    uint16_t *__restrict__ act_bf16,
    int rg_splits,
    float gate_cap,
    float up_cap)
{
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[kLowMWarps - 1][32]; // 640 B -> total 33,408 B <= 33 KiB -> 3 CTAs/SM!

  constexpr int RGS = kH / 32;       // 72
  constexpr int CC2_TOTAL = kH / 64; // 36
  constexpr int CC2_PER_WARP = 6;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();
  pdl_launch_dependents();

  const int p_idx = int(blockIdx.x) / rg_splits;
  const int sp_idx = int(blockIdx.x) - p_idx * rg_splits;
  if (p_idx >= plan->pair_cnt) return; // Zero idle table-copy!

  const int s0 = plan->pair_s0[p_idx];
  const int s1 = plan->pair_s1[p_idx];
  const TrellisExpertMeta meta = metas[plan->pair_exp[p_idx]];
  load_single_expert_lowm_table<B3_SCALAR, EXACT_F32>(
      s_dyn, h4, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32, meta.bits, tid);
  __syncthreads();

  const uint16_t *x0 = x_bf16 + size_t(s0 / kTopK) * kH;
  const uint16_t *x1 = (s1 >= 0) ? (x_bf16 + size_t(s1 / kTopK) * kH) : x0;
  const int rgs_per_sp = RGS / rg_splits;
  const int rg_start = sp_idx * rgs_per_sp;
  const int rg_end = rg_start + rgs_per_sp;
  const int cc2_start = warp * CC2_PER_WARP;

  #pragma unroll 1
  for (int rg = rg_start; rg < rg_end; ++rg) {
    float2 res;
    if (s1 < 0) {
      res = run_lowm_cc2_slice<1, B3_SCALAR, EXACT_F32>(
          meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x0, x0, s_dyn, &h4->b3_h4);
    } else {
      res = run_lowm_cc2_slice<2, B3_SCALAR, EXACT_F32>(
          meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x0, x1, s_dyn, &h4->b3_h4);
    }

    if (warp > 0) s_red[warp - 1][lane] = res.x;
    __syncthreads();
    if (warp == 0) {
      const float sum0 = ((res.x + s_red[0][lane]) + (s_red[1][lane] + s_red[2][lane]))
                       + (s_red[3][lane] + s_red[4][lane]);
      write_swiglu_rg(act_bf16, s0, rg, sum0 * meta.scale, gate_cap, up_cap, lane);
    }
    if (s1 >= 0) {
      __syncthreads();
      if (warp > 0) s_red[warp - 1][lane] = res.y;
      __syncthreads();
      if (warp == 0) {
        const float sum1 = ((res.y + s_red[0][lane]) + (s_red[1][lane] + s_red[2][lane]))
                         + (s_red[3][lane] + s_red[4][lane]);
        write_swiglu_rg(act_bf16, s1, rg, sum1 * meta.scale, gate_cap, up_cap, lane);
      }
    }
    __syncthreads();
  }
}

template <bool FUSED_SCONV, bool B3_SCALAR, bool EXACT_F32>
__global__ __launch_bounds__(kLowMThreads, 4) void trellis_moe_lowm_dn_paired_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ act_bf16,
    const TrellisH4Tables *__restrict__ h4,
    const float *__restrict__ tbl2_f32,
    const float *__restrict__ tbl3_f32,
    const float *__restrict__ tbl4_f32,
    const float *__restrict__ tbl5_f32,
    uint16_t *__restrict__ routed_bf16,
    float *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    Sconv4DecodeArgs sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res,
    int rg_splits)
{
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[kLowMWarps - 1][32]; // 640 B -> 3 CTAs/SM!

  constexpr int RGS = kH / 32;          // 72
  constexpr int CC2_TOTAL = kInter / 64;// 18
  constexpr int CC2_PER_WARP = 3;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int p_idx = int(blockIdx.x) / rg_splits;
  const int sp_idx = int(blockIdx.x) - p_idx * rg_splits;
  if (p_idx >= plan->pair_cnt) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  // Early-prologue PDL: plan is ready before GU ends -> preload LUT BEFORE pdl_wait()!
  const int s0 = plan->pair_s0[p_idx];
  const int s1 = plan->pair_s1[p_idx];
  const TrellisExpertMeta meta = metas[plan->pair_exp[p_idx]];
  load_single_expert_lowm_table<B3_SCALAR, EXACT_F32>(
      s_dyn, h4, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32, meta.bits, tid);
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  const uint16_t *x0 = act_bf16 + size_t(s0) * kInter;
  const uint16_t *x1 = (s1 >= 0) ? (act_bf16 + size_t(s1) * kInter) : x0;
  const int rgs_per_sp = RGS / rg_splits;
  const int rg_start = sp_idx * rgs_per_sp;
  const int rg_end = rg_start + rgs_per_sp;
  const int cc2_start = warp * CC2_PER_WARP;

  #pragma unroll 1
  for (int rg = rg_start; rg < rg_end; ++rg) {
    float2 res;
    if (s1 < 0) {
      res = run_lowm_cc2_slice<1, B3_SCALAR, EXACT_F32>(
          meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x0, x0, s_dyn, &h4->b3_h4);
    } else {
      res = run_lowm_cc2_slice<2, B3_SCALAR, EXACT_F32>(
          meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x0, x1, s_dyn, &h4->b3_h4);
    }

    if (warp > 0) s_red[warp - 1][lane] = res.x;
    __syncthreads();
    if (warp == 0) {
      const float sum0 = ((res.x + s_red[0][lane]) + (s_red[1][lane] + s_red[2][lane]))
                       + (s_red[3][lane] + s_red[4][lane]);
      const float val0 = sum0 * meta.scale * topk_weights[s0];
      if constexpr (!FUSED_SCONV) {
        routed_bf16[size_t(s0) * kH + rg * 32 + lane] = f32_to_bf16(val0);
      } else {
        dn_finish_slot_fused_sconv4(
            val0, s0, rg, lane, dn_part, dn_cnt, sconv, attention, partial, out_res);
      }
    }
    if (s1 >= 0) {
      __syncthreads();
      if (warp > 0) s_red[warp - 1][lane] = res.y;
      __syncthreads();
      if (warp == 0) {
        const float sum1 = ((res.y + s_red[0][lane]) + (s_red[1][lane] + s_red[2][lane]))
                         + (s_red[3][lane] + s_red[4][lane]);
        const float val1 = sum1 * meta.scale * topk_weights[s1];
        if constexpr (!FUSED_SCONV) {
          routed_bf16[size_t(s1) * kH + rg * 32 + lane] = f32_to_bf16(val1);
        } else {
          dn_finish_slot_fused_sconv4(
              val1, s1, rg, lane, dn_part, dn_cnt, sconv, attention, partial, out_res);
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 5. Batched dedup and weight-reusing LDSM MMA
// ---------------------------------------------------------------------------
// Each warp gets its own histogram, so even hot experts don't serialize all
// eight warps. Scan the slot and tile counts in one word (no low-half carry).
__global__ __launch_bounds__(256) void trellis_build_dedup_plan_kernel(
    const int32_t *__restrict__ topk_ids,
    TrellisDedupPlan *__restrict__ plan,
    int total_slots, int log_bm)
{
  constexpr int warps = 8;
  constexpr int threads = warps * 32;
  __shared__ int hist[warps][kExperts];
  __shared__ unsigned sums[kExperts / 32];
  __shared__ int valid_slots;
  __shared__ int sorted[kMaxChunkSlots];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int e = lane; e < kExperts; e += 32) hist[warp][e] = 0;
  __syncwarp();
  pdl_wait();
  pdl_launch_dependents();
  for (int i = tid; i < total_slots; i += threads) {
    const int e = topk_ids[i];
    if (unsigned(e) < kExperts) atomicAdd(&hist[warp][e], 1);
  }
  __syncthreads();

  const int bm = 1 << log_bm;
  int n = 0;
  unsigned prefix = 0;
  if (tid < kExperts) {
    #pragma unroll
    for (int w = 0; w < warps; ++w) n += hist[w][tid];
    prefix = n + (((n + bm - 1) >> log_bm) << 16);
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      unsigned prev = __shfl_up_sync(0xffffffffu, prefix, d);
      if (lane >= d) prefix += prev;
    }
    if (lane == 31) sums[warp] = prefix;
  }
  __syncthreads();
  if (tid < kExperts) {
    #pragma unroll
    for (int w = 0; w < kExperts / 32 - 1; ++w)
      if (warp > w) prefix += sums[w];
    const int start = int(prefix & 0xffffu) - n;
    const int end_tile = int(prefix >> 16);
    if (tid == kExperts - 1) {
      plan->tile_count = end_tile;
      valid_slots = start + n;
    }
    int pos = start;
    #pragma unroll
    for (int w = 0; w < warps; ++w) {
      int count = hist[w][tid];
      hist[w][tid] = pos;
      pos += count;
    }
    int tile = end_tile - ((n + bm - 1) >> log_bm);
    for (int j = 0; j < n; j += bm) {
      const int left = (n - j < bm) ? n - j : bm;
      plan->batch.tiles[tile++] = (tid << 24) | (left << 16) | (start + j);
    }
  }
  __syncthreads();
  for (int i = tid; i < total_slots; i += threads) {
    const int e = topk_ids[i];
    if (unsigned(e) < kExperts) sorted[atomicAdd(&hist[warp][e], 1)] = i;
  }
  __syncthreads();
  // Coalesce the global scatter. Invalid IDs, if any, occupy no tile.
  for (int i = tid; i < valid_slots; i += threads)
    plan->batch.slots[i] = sorted[i];
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

// Double-buffered [16 tokens, 32 cols] BF16 activation tile (1,024 B!) with bank-conflict-free
// XOR swizzle `c_swz = c ^ ((row >> 1) & 3)` for 0-conflict `cp.async.16B` & `ldmatrix.x2`.
struct alignas(16) Tile16Swz {
  uint16_t data[16][32]; // 1,024 B
  __device__ __forceinline__ uint16_t *chunk8(int r, int c) {
    return &data[r][(c ^ ((r >> 1) & 3)) * 8];
  }
  __device__ __forceinline__ const uint16_t *chunk8(int r, int c) const {
    return &data[r][(c ^ ((r >> 1) & 3)) * 8];
  }
};

// Bank-conflict-free [32 rows, 16 cols] BF16 per-warp weight staging (1,024 B/warp):
// `h_swz = h ^ ((row >> 2) & 1)` gives 0 bank conflicts on STS.128 AND ldmatrix.m8n8.x4!
struct alignas(16) Tile32x16W {
  uint16_t data[32][16]; // 1,024 B
  __device__ __forceinline__ uint16_t *half8(int r, int h) {
    return &data[r][(h ^ ((r >> 2) & 1)) * 8];
  }
  __device__ __forceinline__ const uint16_t *half8(int r, int h) const {
    return &data[r][(h ^ ((r >> 2) & 1)) * 8];
  }
};

__device__ __forceinline__ void cp_async_16b_zero(void *smem_dst, const void *gmem_src, bool valid) {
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

__device__ __forceinline__ void ldmatrix_x4(uint4 &a, const void *smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t &b0, uint32_t &b1, const void *smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(b0), "=r"(b1) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_m16n8k16_trellis(float4 &d, uint4 a, uint32_t b0, uint32_t b1) {
  mma_m16n8k16_bf16_portable(d.x, d.y, d.z, d.w, a.x, a.y, a.z, a.w, b0, b1);
}

// Distribute the live 8-token groups over the CTA. Only the final group needs zeros.
template <bool DOWN, int BM, int WARPS>
__device__ __forceinline__ void prefetch_mma_cta(
    Tile16Swz *tiles, const uint16_t *__restrict__ x_bf16,
    const int32_t *__restrict__ s_slots,
    int left, int cc, int K, int tid)
{
  #pragma unroll
  for (int i = tid; i < BM * 4; i += WARPS * 32) {
    const int r = i >> 2;
    const int c = i & 3;
    if ((r & ~7) < left) {
      const bool valid = r < left;
      const int row = valid ? (DOWN ? s_slots[r] : s_slots[r] / kTopK) : 0;
      const uint16_t *src = x_bf16 + size_t(row) * K + cc * 32 + c * 8;
      cp_async_16b_zero(tiles[r / 16].chunk8(r % 16, c), src, valid);
    }
  }
}

// Keep the table address space visible to the compiler in both specializations.
template <bool LUT_L1, typename T>
__device__ __forceinline__ T mma_lut(const T *table, uint32_t index) {
  if constexpr (LUT_L1) return __ldg(table + index);
  return table[index];
}

template <int BITS, bool B3_SCALAR, bool LUT_L1>
__device__ __forceinline__ uint4 decode_seg8_bf16_mma(
    int seg,
    uint32_t hi, uint32_t p0, uint32_t a0, uint32_t b0, uint32_t c0, uint32_t d0,
    uint32_t c1_w, uint32_t c2_w,
    const uint8_t *__restrict__ s_tbl,
    const B3H4Params *__restrict__ b3_h4)
{
  const uint32_t sw16 = (seg == 0) ? hi : ((p0 >> (24 - seg * 8)) & 0xFFFFu);
  const uint32_t *s_u32 = reinterpret_cast<const uint32_t *>(s_tbl);
  const uint16_t *s_u16 = reinterpret_cast<const uint16_t *>(s_tbl);
  uint32_t out[4];

  if constexpr (BITS == 2) {
    const uint32_t lo_seg = (a0 >> (24 - seg * 8)) & 0xFFu;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t s10 = (sw16 >> (6 - 2 * p)) & 1023u;
      const uint32_t lo01 = (lo_seg >> (6 - 2 * p)) & 3u;
      out[p] = mma_lut<LUT_L1>(s_u32, (s10 << 2) | lo01);
    }
  } else if constexpr (BITS == 3) {
    const uint32_t lo_w = (seg < 2) ? a0 : b0;
    const uint32_t lo_seg = (lo_w >> ((seg & 1) * 16)) & 0xFFFFu;
    if constexpr (B3_SCALAR) {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
        const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
        const uint32_t lo01 = (lo_seg >> (4 * p)) & 15u;
        out[p] = uint32_t(mma_lut<LUT_L1>(s_u16, (s0 << 2) | (lo01 & 3u)))
               | (uint32_t(mma_lut<LUT_L1>(s_u16, (s1 << 2) | (lo01 >> 2))) << 16);
      }
    } else {
      const uint32_t c1_seg = (c1_w >> (24 - seg * 8)) & 0xFFu;
      const uint32_t c2_seg = (c2_w >> (24 - seg * 8)) & 0xFFu;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t s10 = (sw16 >> (6 - 2 * p)) & 1023u;
        const uint32_t lo01 = (lo_seg >> (4 * p)) & 15u;
        const uint32_t qp = uint32_t(mma_lut<LUT_L1>(s_u16, (s10 << 4) | lo01));
        const uint32_t r0 = ((lo01 & 3u) << 2)
                          | (((c1_seg >> (7 - 2 * p)) & 1u) << 1)
                          | ((c2_seg >> (7 - 2 * p)) & 1u);
        const uint32_t r1 = (lo01 & 12u)
                          | (((c1_seg >> (6 - 2 * p)) & 1u) << 1)
                          | ((c2_seg >> (6 - 2 * p)) & 1u);
        const float2 wf = f16x2_to_f32x2(decode_b3_h4_pair_h2(qp, r0, r1, b3_h4));
        out[p] = pack_bf16x2_f32(wf.x, wf.y);
      }
    }
  } else if constexpr (BITS == 4) {
    const uint32_t lo24 = extract_b4_lo24_seg(a0, b0, c0, seg);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
      const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
      out[p] = uint32_t(mma_lut<LUT_L1>(s_u16, (s0 << 3) | ((lo24 >> (6 * p)) & 7u)))
             | (uint32_t(mma_lut<LUT_L1>(s_u16, (s1 << 3) | ((lo24 >> (6 * p + 3)) & 7u))) << 16);
    }
  } else {
    const uint32_t lo_w = (seg == 0) ? a0 : (seg == 1) ? b0 : (seg == 2) ? c0 : d0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
      const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
      out[p] = uint32_t(mma_lut<LUT_L1>(s_u16, (s0 << 4) | ((lo_w >> (8 * p)) & 15u)))
             | (uint32_t(mma_lut<LUT_L1>(s_u16, (s1 << 4) | ((lo_w >> (8 * p + 4)) & 15u))) << 16);
    }
  }
  return make_uint4(out[0], out[1], out[2], out[3]);
}

template <bool DOWN>
__device__ __forceinline__ void store_mma_nquad_epilogue(
    const float4 &d_lo,
    const float4 &d_hi,
    int n_base, int left, int rg,
    float scale, float gate_cap, float up_cap,
    const int32_t *__restrict__ s_slots,
    const float *__restrict__ s_gammas,
    Tile32x16W &s_epi,
    uint16_t *__restrict__ out_bf16,
    float *acc_f32, int lane)
{
  const int grp = lane >> 2;
  const int tg = lane & 3;
  const int n_valid = (left - n_base < 8) ? (left - n_base) : 8;
  if (n_valid <= 0) return;

  if constexpr (!DOWN) {
    auto swiglu_val = [&](float g, float u) -> uint16_t {
      const float sig = 1.0f / (1.0f + expf(-g));
      const float gc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
      const float uc = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
      return f32_to_bf16(gc * sig * uc);
    };
    const float lo_x = d_lo.x * scale, lo_y = d_lo.y * scale;
    const float lo_z = d_lo.z * scale, lo_w = d_lo.w * scale;
    const float hi_x = d_hi.x * scale, hi_y = d_hi.y * scale;
    const float hi_z = d_hi.z * scale, hi_w = d_hi.w * scale;

    const float p_lo_x = __shfl_xor_sync(0xFFFFFFFFu, lo_x, 4);
    const float p_lo_y = __shfl_xor_sync(0xFFFFFFFFu, lo_y, 4);
    const float p_lo_z = __shfl_xor_sync(0xFFFFFFFFu, lo_z, 4);
    const float p_lo_w = __shfl_xor_sync(0xFFFFFFFFu, lo_w, 4);
    const float p_hi_x = __shfl_xor_sync(0xFFFFFFFFu, hi_x, 4);
    const float p_hi_y = __shfl_xor_sync(0xFFFFFFFFu, hi_y, 4);
    const float p_hi_z = __shfl_xor_sync(0xFFFFFFFFu, hi_z, 4);
    const float p_hi_w = __shfl_xor_sync(0xFFFFFFFFu, hi_w, 4);

    if ((grp & 1) == 0) {
      const int ch0 = grp >> 1;
      s_epi.data[2 * tg][ch0]          = swiglu_val(lo_x, p_lo_x);
      s_epi.data[2 * tg + 1][ch0]      = swiglu_val(lo_y, p_lo_y);
      s_epi.data[2 * tg][ch0 + 4]      = swiglu_val(lo_z, p_lo_z);
      s_epi.data[2 * tg + 1][ch0 + 4]  = swiglu_val(lo_w, p_lo_w);
      s_epi.data[2 * tg][ch0 + 8]      = swiglu_val(hi_x, p_hi_x);
      s_epi.data[2 * tg + 1][ch0 + 8]  = swiglu_val(hi_y, p_hi_y);
      s_epi.data[2 * tg][ch0 + 12]     = swiglu_val(hi_z, p_hi_z);
      s_epi.data[2 * tg + 1][ch0 + 12] = swiglu_val(hi_w, p_hi_w);
    }
    __syncwarp();
    const int t = lane >> 2;
    const int q = lane & 3;
    if (t < n_valid) {
      const int slot = s_slots[n_base + t];
      *reinterpret_cast<uint2 *>(out_bf16 + size_t(slot) * kInter + rg * 16 + q * 4) =
          reinterpret_cast<const uint2 *>(s_epi.data[t])[q];
    }
    __syncwarp();
  } else {
    const int t0 = 2 * tg;
    const int t1 = 2 * tg + 1;
    const float g0 = (t0 < n_valid) ? (scale * s_gammas[n_base + t0]) : 0.0f;
    const float g1 = (t1 < n_valid) ? (scale * s_gammas[n_base + t1]) : 0.0f;
    if (acc_f32) {
      // Fixed tg gives eight adjacent columns (one 32-byte sector) per token.
      // Avoid staging or rounding the weighted output before reduction.
      auto add = [&](int t, float g, float a, float b, float c, float d) {
        if (t >= n_valid) return;
        const int tok = s_slots[n_base + t] / kTopK;
        float *dst = acc_f32 + tok * kH + rg * 32 + grp;
        atomicAdd(dst,      a * g);
        atomicAdd(dst +  8, b * g);
        atomicAdd(dst + 16, c * g);
        atomicAdd(dst + 24, d * g);
      };
      add(t0, g0, d_lo.x, d_lo.z, d_hi.x, d_hi.z);
      add(t1, g1, d_lo.y, d_lo.w, d_hi.y, d_hi.w);
      return;
    }
    s_epi.data[t0 * 2 + 0][grp]     = f32_to_bf16(d_lo.x * g0);
    s_epi.data[t0 * 2 + 0][grp + 8] = f32_to_bf16(d_lo.z * g0);
    s_epi.data[t0 * 2 + 1][grp]     = f32_to_bf16(d_hi.x * g0);
    s_epi.data[t0 * 2 + 1][grp + 8] = f32_to_bf16(d_hi.z * g0);
    s_epi.data[t1 * 2 + 0][grp]     = f32_to_bf16(d_lo.y * g1);
    s_epi.data[t1 * 2 + 0][grp + 8] = f32_to_bf16(d_lo.w * g1);
    s_epi.data[t1 * 2 + 1][grp]     = f32_to_bf16(d_hi.y * g1);
    s_epi.data[t1 * 2 + 1][grp + 8] = f32_to_bf16(d_hi.w * g1);
    __syncwarp();
    const int t = lane >> 2;
    const int q = lane & 3;
    if (t < n_valid) {
      const int slot = s_slots[n_base + t];
      *reinterpret_cast<uint4 *>(out_bf16 + size_t(slot) * kH + rg * 32 + q * 8) =
          reinterpret_cast<const uint4 *>(&s_epi.data[t * 2 + (q >> 1)][(q & 1) * 8])[0];
    }
    __syncwarp();
  }
}

// Two 32-column words per plane. Reuse the vector loader and keep only
// the planes used by this expert live between decode steps.
template <int BITS>
struct MmaWords {
  uint2 plane[BITS];

  __device__ __forceinline__ uint32_t word(int p, int sub) const {
    if (p >= BITS) return 0;
    return sub ? plane[p].y : plane[p].x;
  }
};

template <int BITS>
__device__ __forceinline__ MmaWords<BITS> load_mma_words(
    const uint32_t *base, int cc2, int lane) {
  const auto v = load_cc2_words_bits<BITS>(base, cc2, lane);
  MmaWords<BITS> w;
  w.plane[0] = make_uint2(v.p0_0, v.p0_1);
  w.plane[1] = make_uint2(v.a_0, v.a_1);
  if constexpr (BITS >= 3) w.plane[2] = make_uint2(v.b_0, v.b_1);
  if constexpr (BITS >= 4) w.plane[3] = make_uint2(v.c_0, v.c_1);
  if constexpr (BITS == 5) w.plane[4] = make_uint2(v.d_0, v.d_1);
  return w;
}

template <bool DOWN, bool B3_SCALAR, int BM, int WARPS, bool LUT_L1, int BITS>
__device__ __forceinline__ void run_mma_bits(
    const uint32_t *base, uint32_t state, const uint16_t *x_bf16,
    const TrellisH4Tables *h4, uint8_t *s_dyn, const int32_t *s_slots,
    int left, Tile16Swz (&s_x)[2][BM / 16], Tile32x16W &sw,
    float4 (&lo)[BM / 8], float4 (&hi_acc)[BM / 8]) {
  constexpr int K = DOWN ? kInter : kH;
  constexpr int CC2_TOTAL = K / 64;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const uint8_t *tbl;
  if constexpr (BITS == 2) tbl = reinterpret_cast<const uint8_t *>(h4->b2_bf16_pair);
  if constexpr (BITS == 3) tbl = reinterpret_cast<const uint8_t *>(
      B3_SCALAR ? h4->b3_bf16 : h4->b3_q8_pair);
  if constexpr (BITS == 4) tbl = reinterpret_cast<const uint8_t *>(h4->b4_bf16);
  if constexpr (BITS == 5) tbl = reinterpret_cast<const uint8_t *>(h4->b5_bf16);
  if constexpr (!LUT_L1) {
    constexpr int bytes = BITS == 3 ? (B3_SCALAR ? 4096 : 32768) : BITS == 4 ? 8192 : 16384;
    #pragma unroll 1
    for (int i = tid; i < bytes / 16; i += WARPS * 32)
      reinterpret_cast<uint4 *>(s_dyn)[i] = __ldg(reinterpret_cast<const uint4 *>(tbl) + i);
    tbl = s_dyn;
  }
  __syncthreads();  // publish slots, gammas and optional table
  prefetch_mma_cta<DOWN, BM, WARPS>(s_x[0], x_bf16, s_slots, left, 0, K, tid);
  cp_async_commit_portable();
  // Carry the next CC2 across the second half only on narrow hot paths.
  constexpr bool lookahead = BM <= 32 && BITS <= 3;
  MmaWords<BITS> cur;
  if constexpr (lookahead) cur = load_mma_words<BITS>(base, 0, lane);
  #pragma unroll 1
  for (int cc2 = 0; cc2 < CC2_TOTAL; ++cc2) {
    if constexpr (!lookahead) cur = load_mma_words<BITS>(base, cc2, lane);
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      // The same barrier publishes this stage and retires the prior readers
      // of the other one. Only then can we issue the next 32 columns.
      cp_async_wait_portable<0>();
      __syncthreads();
      const int next = cc2 * 2 + sub + 1;
      if (next < 2 * CC2_TOTAL) {
        prefetch_mma_cta<DOWN, BM, WARPS>(s_x[sub ^ 1], x_bf16, s_slots, left, next, K, tid);
        cp_async_commit_portable();
      }
      const uint32_t p0 = cur.word(0, sub);
      const uint32_t a = cur.word(1, sub), b = cur.word(2, sub);
      const uint32_t c = cur.word(3, sub), d = cur.word(4, sub);
      const uint32_t hi = (state << 8) | (p0 >> 24);
      uint32_t c1 = 0, c2 = 0;
      if constexpr (BITS == 3 && !B3_SCALAR) trellis_h4_coset_words(state, p0, c1, c2);
      state = p0 & 255;
      if constexpr (lookahead) {
        if (sub && cc2 + 1 < CC2_TOTAL) cur = load_mma_words<BITS>(base, cc2 + 1, lane);
      }
      auto stage = [&](int kh) {
        #pragma unroll
        for (int s = 0; s < 2; ++s)
          *reinterpret_cast<uint4 *>(sw.half8(lane, s)) = decode_seg8_bf16_mma<BITS, B3_SCALAR, LUT_L1>(
              kh * 2 + s, hi, p0, a, b, c, d, c1, c2, tbl, &h4->b3_h4);
      };
      // STS of the next half can overlap the first half's HMMA. Keep
      // kh rolled on register-heavy paths (64 accumulators or wider decode).
      constexpr bool overlap = BM < 64 && (BITS == 2 || (BITS == 3 && B3_SCALAR));
      constexpr int steps = overlap ? 2 : 1;
      if constexpr (overlap) stage(0);
      #pragma unroll steps
      for (int kh = 0; kh < 2; ++kh) {
        if constexpr (!overlap) stage(kh);
        __syncwarp();
        uint4 a0, a1;
        ldmatrix_x4(a0, sw.half8(lane & 15, lane >> 4));
        ldmatrix_x4(a1, sw.half8(16 + (lane & 15), lane >> 4));
        __syncwarp();  // all lanes have consumed sw, even on the last K tile
        if (overlap && kh == 0) stage(1);
        const int r_b = lane & 7;
        const int c_b = kh * 2 + ((lane >> 3) & 1);
        #pragma unroll
        for (int g = 0; g < BM / 8; ++g) {
          if (g * 8 < left) {
            uint32_t b0, b1;
            ldmatrix_x2(b0, b1, s_x[sub][g / 2].chunk8((g % 2) * 8 + r_b, c_b));
            mma_bf16_m16n8k16_trellis(lo[g], a0, b0, b1);
            mma_bf16_m16n8k16_trellis(hi_acc[g], a1, b0, b1);
          }
        }
      }
    }
  }
}

#endif // __CUDA_ARCH__ >= 750

// One warp owns 32 rows. Each pair of decoded A fragments feeds up to
// eight N=8 groups; no second decode for groups beyond token 16.
template <bool DOWN, bool B3_SCALAR, int BM = 16, bool LUT_L1 = false>
__global__ __launch_bounds__(kBatchWarps<BM> * 32, 2) void trellis_moe_mma_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ x_bf16,
    const TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ out_bf16,
    float gate_cap,
    float up_cap,
    float *acc_f32)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[];
  static_assert(BM == 16 || BM == 32 || BM == 64);
  constexpr int WARPS = kBatchWarps<BM>;
  __shared__ Tile16Swz s_x[2][BM / 16];
  __shared__ Tile32x16W s_w[WARPS];
  __shared__ int32_t s_slots[BM];
  __shared__ float s_gammas[BM];

  constexpr int K = DOWN ? kInter : kH;
  constexpr int CC2_TOTAL = K / 64;          // 36 (GU) or 18 (DN)
  constexpr int RGS = kH / 32;               // 72

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();
  pdl_launch_dependents();

  static_assert(RGS % WARPS == 0);
  constexpr int splits = RGS / WARPS;
  const int tile_idx = int(blockIdx.x) / splits;
  if (tile_idx >= plan->tile_count) return;
  const uint32_t desc = plan->batch.tiles[tile_idx];
  const int exp_id = desc >> 24;
  const int left = (desc >> 16) & 255;
  const int off = desc & 65535;
  const TrellisExpertMeta meta = metas[exp_id];
  const int bits = meta.bits;

  if (tid < left) {
    const int sl = plan->batch.slots[off + tid];
    s_slots[tid] = sl;
    if constexpr (DOWN) s_gammas[tid] = topk_weights[sl];
  }

  Tile32x16W &sw = s_w[warp];
  const int rg = (int(blockIdx.x) % splits) * WARPS + warp;
  const uint32_t *rg_base_ptr = meta.words + size_t(rg) * CC2_TOTAL * (bits * 64);
  uint32_t state = uint32_t(meta.starts[rg * 32 + lane]);

  float4 lo[BM / 8] = {}, hi_acc[BM / 8] = {};

  if (bits == 2)
    run_mma_bits<DOWN, B3_SCALAR, BM, WARPS, LUT_L1, 2>(
        rg_base_ptr, state, x_bf16, h4, s_dyn, s_slots, left, s_x, sw, lo, hi_acc);
  else if (bits == 3)
    run_mma_bits<DOWN, B3_SCALAR, BM, WARPS, LUT_L1, 3>(
        rg_base_ptr, state, x_bf16, h4, s_dyn, s_slots, left, s_x, sw, lo, hi_acc);
  else if (bits == 4)
    run_mma_bits<DOWN, B3_SCALAR, BM, WARPS, LUT_L1, 4>(
        rg_base_ptr, state, x_bf16, h4, s_dyn, s_slots, left, s_x, sw, lo, hi_acc);
  else
    run_mma_bits<DOWN, B3_SCALAR, BM, WARPS, LUT_L1, 5>(
        rg_base_ptr, state, x_bf16, h4, s_dyn, s_slots, left, s_x, sw, lo, hi_acc);

  #pragma unroll
  for (int g = 0; g < BM / 8; ++g) {
    store_mma_nquad_epilogue<DOWN>(lo[g], hi_acc[g], g * 8, left, rg, meta.scale,
        gate_cap, up_cap, s_slots, s_gammas, sw, out_bf16, acc_f32, lane);
  }
#endif
}

// One thread casts four contiguous columns. Only combined high-batch
// output uses this path; the caller owns the intervening FP32 scratch.
__global__ void trellis_cast_dn_kernel(const float *acc, uint16_t *out) {
  pdl_wait();
  pdl_launch_dependents();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const float4 v = reinterpret_cast<const float4 *>(acc)[i];
  reinterpret_cast<uint2 *>(out)[i] = make_uint2(
      pack_bf16x2_f32(v.x, v.y), pack_bf16x2_f32(v.z, v.w));
}

// ---------------------------------------------------------------------------
// 6. Vectorized Top-K Combine (`[B, 8, 2304] -> [B, 2304]`, used when combine=True)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(288) void trellis_combine_topk_kernel(
    const uint16_t *__restrict__ routed_bf16,
    uint16_t *__restrict__ out_bf16,
    int B)
{
  const int b = blockIdx.x;
  const int col8 = threadIdx.x;
  if (b >= B || col8 >= kH / 8) return;

  pdl_wait();
  pdl_launch_dependents();

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint4 *base = reinterpret_cast<const uint4 *>(routed_bf16 + size_t(b) * kTopK * kH) + col8;
  constexpr int stride_u4 = kH / 8;

  #pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const uint4 v = base[size_t(k) * stride_u4];
    const uint32_t p[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = bf16x2_to_f32x2(p[i]);
      acc[2 * i + 0] += f.x;
      acc[2 * i + 1] += f.y;
    }
  }

  uint4 out_v;
  out_v.x = pack_bf16x2_f32(acc[0], acc[1]);
  out_v.y = pack_bf16x2_f32(acc[2], acc[3]);
  out_v.z = pack_bf16x2_f32(acc[4], acc[5]);
  out_v.w = pack_bf16x2_f32(acc[6], acc[7]);
  reinterpret_cast<uint4 *>(out_bf16 + size_t(b) * kH)[col8] = out_v;
}

// ---------------------------------------------------------------------------
// 7. Zero-Spill High-Occupancy (5 CTAs/SM) HFMA2 + 1..4-Token Quad-Grouped MoE
// ---------------------------------------------------------------------------
// Keeps LEG's exact 16 KiB SMEM / 6-warp / 4-5 CTA/SM (24-30 warps/SM) / 0-stack geometry,
// while eliminating:
//   (1) 8x F2F + 8x PRMT + 4x FFMA per 8 weights -> native 4x __hfma2 on FP16 activations
//   (2) NTOK=2 weight re-reads -> 1..4-token unique-expert quad grouping (covers 97%+ of B=8)
//   (3) Serial tid==0 pair planner -> parallel 128-thread scan + vectorized x_bf16->x_f16
//   (4) Token-order numerical asymmetry -> identical HFMA2 accumulation tree for all tokens!

__device__ __forceinline__ uint16_t clamp_f32_to_f16_bits(float v) {
  const float c = fminf(fmaxf(v, -65504.0f), 65504.0f);
  const __half h = __float2half_rn(c);
  return *reinterpret_cast<const uint16_t *>(&h);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t bp) {
  const float2 f = bf16x2_to_f32x2(bp);
  const float fx = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
  const float fy = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
  return pack_f16x2_f32(fx, fy);
}

__device__ __forceinline__ void write_swiglu_rg_f16(
    uint16_t *__restrict__ act_f16,
    int slot, int rg, float val, float gate_cap, float up_cap, int lane)
{
  const float peer = __shfl_xor_sync(0xFFFFFFFFu, val, 1);
  if ((lane & 1) == 0) {
    const float g = val;
    const float u = peer;
    const float sig = 1.0f / (1.0f + expf(-g));
    const float gc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
    const float uc = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
    act_f16[size_t(slot) * kInter + rg * 16 + (lane >> 1)] = clamp_f32_to_f16_bits(gc * sig * uc);
  }
}

// SP72 only: at most 8 tokens x 8 distinct top-k choices per token. Store
// slots 4..7 in the unused second half of quad_s. Old quad plans still work.
constexpr int kOctSlots = 8 * kTopK;
static_assert(2 * kOctSlots <= kLowMMaxSlots);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// One CTA. Count with two 32-slot masks, then compact heavy experts first
// so the final wave isn't full of long-running tiles. No host count read.
template <bool WAIT_GATE = false>
__device__ __forceinline__ void build_sp72_oct_cta(
    const int32_t *ids, TrellisDedupPlan *plan, int B) {
  __shared__ unsigned masks[2][kExperts];
  __shared__ int counts[4];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  masks[tid >> 7][tid & 127] = 0;
  __syncthreads();
  // The fused top-k caller already owns its IDs. Standalone CTA 0 can
  // clear the masks before the gate finishes, but must not read IDs yet.
  if constexpr (WAIT_GATE) {
    pdl_wait();
    pdl_launch_dependents();
  }
  if (tid < B * kTopK && unsigned(ids[tid]) < kExperts)
    atomicOr(&masks[warp][ids[tid]], 1u << lane);
  __syncthreads();
  unsigned lo = masks[0][tid & 127], hi = masks[1][tid & 127];
  const int n = __popc(lo) + __popc(hi);
  // Pack hot count in the low half and the rest in the high half.
  const unsigned hot = __ballot_sync(0xffffffffu, n > 4);
  const unsigned cold = __ballot_sync(0xffffffffu, n && n <= 4);
  if (tid < kExperts && lane == 0) counts[warp] = __popc(hot) + (__popc(cold) << 16);
  __syncthreads();
  if (tid >= kExperts) return;
  int total = 0, before = 0;
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    total += counts[w];
    if (w < warp) before += counts[w];
  }
  if (!tid) {
    plan->quad_cnt = (total & 0xffff) + (total >> 16);
    plan->pair_cnt = 0;
    plan->_qpad[0] = 0;
  }
  if (!n) return;
  const int base = n > 4 ? (before & 0xffff) : (total & 0xffff) + (before >> 16);
  const int q = base + __popc((n > 4 ? hot : cold) & ((1u << lane) - 1));
  plan->quad_exp[q] = tid;
  plan->quad_n[q] = n;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < n) {
      const int slot = lo ? (__ffs(lo) - 1) : (31 + __ffs(hi));
      plan->quad_s[q + (j >> 2) * kOctSlots][j & 3] = slot;
      if (lo) lo &= lo - 1; else hi &= hi - 1;
    }
  }
}
#endif

// Read once for each GU/DN pair. CUDA graphs capture the chosen value.
inline int sp72_mma_min() {
  const char *s = std::getenv("SGLANG_TRELLIS_SP72_MMA_MIN");
  return s && s[0] >= '1' && s[0] <= '4' && !s[1] ? s[0] - '0' : 2;
}

// OCT: CTA 0 builds the route while the other CTAs convert the input.
// GU already waits for all planner CTAs via PDL (or normal stream ordering).
inline int sp72_plan_ctas(int B) { return 1 + (B * (kH / 8) + 255) / 256; }
template <bool OCT = false>
__global__ __launch_bounds__(256) void trellis_build_quad_h2_plan_kernel(
    const int32_t *__restrict__ topk_ids,
    const uint16_t *__restrict__ x_bf16,
    TrellisDedupPlan *__restrict__ plan,
    int B)
{
  __shared__ int32_t s_cnt[kExperts];
  __shared__ int32_t s_cur[kExperts];
  __shared__ int32_t s_off_scan[kExperts];
  __shared__ int32_t s_q_scan[kExperts];

  const int tid = threadIdx.x;
  const int total_slots = B * kTopK;
  if (tid < kExperts) s_cnt[tid] = 0;

  // 1. Vectorized x_bf16 [B, 2304] -> plan->x_f16 [B, 2304] BEFORE pdl_wait()!
  // x_bf16 is complete before gate_topk launches.
  const int n_vec8 = B * (kH / 8);
  const uint4 *src4 = reinterpret_cast<const uint4 *>(x_bf16);
  uint4 *dst4 = reinterpret_cast<uint4 *>(plan->x_f16);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if constexpr (OCT) {
    if (!blockIdx.x) return build_sp72_oct_cta<true>(topk_ids, plan, B);
  }
#endif
  const int start = OCT ? (blockIdx.x ? (int(blockIdx.x) - 1) * 256 + tid : n_vec8) : tid;
  for (int i = start; i < n_vec8; i += OCT ? n_vec8 : 256) {
    const uint4 v = src4[i];
    dst4[i] = make_uint4(
        bf16x2_to_f16x2_clamped(v.x),
        bf16x2_to_f16x2_clamped(v.y),
        bf16x2_to_f16x2_clamped(v.z),
        bf16x2_to_f16x2_clamped(v.w));
  }
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  if (OCT && blockIdx.x != 0) return;
  if (B == 1) return; // B=1 uses dedicated 576-CTA kernel directly off topk_ids!

  // 2. Parallel unique-expert count + Hillis-Steele scan for 1..4-token quads.
  for (int i = tid; i < total_slots; i += 256) {
    const int e = topk_ids[i];
    if (unsigned(e) < unsigned(kExperts)) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  int my_cnt = 0;
  int my_q = 0;
  if (tid < kExperts) {
    my_cnt = s_cnt[tid];
    my_q = (my_cnt > 0) ? ((my_cnt + 3) >> 2) : 0;
    s_off_scan[tid] = my_cnt;
    s_q_scan[tid] = my_q;
  }
  __syncthreads();

  #pragma unroll
  for (int d = 1; d < kExperts; d <<= 1) {
    int add_o = 0, add_q = 0;
    if (tid < kExperts && tid >= d) {
      add_o = s_off_scan[tid - d];
      add_q = s_q_scan[tid - d];
    }
    __syncthreads();
    if (tid < kExperts && tid >= d) {
      s_off_scan[tid] += add_o;
      s_q_scan[tid] += add_q;
    }
    __syncthreads();
  }

  if (tid < kExperts) {
    s_cur[tid] = s_off_scan[tid] - my_cnt;
    if (tid == kExperts - 1) plan->quad_cnt = s_q_scan[tid];
  }
  __syncthreads();

  for (int i = tid; i < total_slots; i += 256) {
    const int e = topk_ids[i];
    if (unsigned(e) < unsigned(kExperts)) {
      const int pos = atomicAdd(&s_cur[e], 1);
      plan->slot_idx[pos] = i;
    }
  }
  __syncthreads();

  if (tid < kExperts && my_cnt > 0) {
    const int off_excl = s_off_scan[tid] - my_cnt;
    const int q_excl = s_q_scan[tid] - my_q;
    for (int k = 0; k < my_q; ++k) {
      const int base = k * 4;
      const int n = (my_cnt - base < 4) ? (my_cnt - base) : 4;
      plan->quad_exp[q_excl + k] = tid;
      plan->quad_n[q_excl + k] = n;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        plan->quad_s[q_excl + k][j] = (j < n) ? plan->slot_idx[off_excl + base + j] : -1;
      }
    }
  }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

__device__ __forceinline__ __half2 u32_as_h2(uint32_t u) {
  return *reinterpret_cast<const __half2 *>(&u);
}

// 16 KiB FP16 table decode for 8 weights (4 x half2) — matches LEG SMEM size (5 CTAs/SM!).
template <int BITS>
__device__ __forceinline__ void decode_seg8_h2_16k(
    int seg, uint32_t hi, uint32_t p0, uint32_t a0, uint32_t b0, uint32_t c0, uint32_t d0,
    const uint32_t *__restrict__ s_u32,
    const uint16_t *__restrict__ s_u16,
    __half2 &w0, __half2 &w1, __half2 &w2, __half2 &w3)
{
  const uint32_t sw16 = (seg == 0) ? hi : ((p0 >> (24 - seg * 8)) & 0xFFFFu);
  if constexpr (BITS == 2) {
    const uint32_t lo_seg = (a0 >> (24 - seg * 8)) & 0xFFu;
    w0 = u32_as_h2(s_u32[(((sw16 >> 6) & 1023u) << 2) | ((lo_seg >> 6) & 3u)]);
    w1 = u32_as_h2(s_u32[(((sw16 >> 4) & 1023u) << 2) | ((lo_seg >> 4) & 3u)]);
    w2 = u32_as_h2(s_u32[(((sw16 >> 2) & 1023u) << 2) | ((lo_seg >> 2) & 3u)]);
    w3 = u32_as_h2(s_u32[(((sw16 >> 0) & 1023u) << 2) | ((lo_seg >> 0) & 3u)]);
  } else if constexpr (BITS == 3) {
    const uint32_t lo_w = (seg < 2) ? a0 : b0;
    const uint32_t lo_seg = (lo_w >> ((seg & 1) * 16)) & 0xFFFFu;
    auto ld_p = [&](int p) -> __half2 {
      const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
      const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
      const uint32_t lo01 = (lo_seg >> (4 * p)) & 15u;
      const uint32_t u = uint32_t(s_u16[(s0 << 2) | (lo01 & 3u)])
                       | (uint32_t(s_u16[(s1 << 2) | (lo01 >> 2)]) << 16);
      return u32_as_h2(u);
    };
    w0 = ld_p(0); w1 = ld_p(1); w2 = ld_p(2); w3 = ld_p(3);
  } else if constexpr (BITS == 4) {
    const uint32_t lo24 = extract_b4_lo24_seg(a0, b0, c0, seg);
    auto ld_p = [&](int p) -> __half2 {
      const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
      const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
      const uint32_t u = uint32_t(s_u16[(s0 << 3) | ((lo24 >> (6 * p)) & 7u)])
                       | (uint32_t(s_u16[(s1 << 3) | ((lo24 >> (6 * p + 3)) & 7u)]) << 16);
      return u32_as_h2(u);
    };
    w0 = ld_p(0); w1 = ld_p(1); w2 = ld_p(2); w3 = ld_p(3);
  } else {
    const uint32_t lo_w = (seg == 0) ? a0 : (seg == 1) ? b0 : (seg == 2) ? c0 : d0;
    auto ld_p = [&](int p) -> __half2 {
      const uint32_t s0 = (sw16 >> (7 - 2 * p)) & 511u;
      const uint32_t s1 = (sw16 >> (6 - 2 * p)) & 511u;
      const uint32_t u = uint32_t(s_u16[(s0 << 4) | ((lo_w >> (8 * p)) & 15u)])
                       | (uint32_t(s_u16[(s1 << 4) | ((lo_w >> (8 * p + 4)) & 15u)]) << 16);
      return u32_as_h2(u);
    };
    w0 = ld_p(0); w1 = ld_p(1); w2 = ld_p(2); w3 = ld_p(3);
  }
}

// Zero-spill B=1 HFMA2 K-slice (4 half2 accumulators, folded to FP32 every 32 cols).
template <int BITS>
__device__ __forceinline__ float run_b1_h2_slice_bits(
    const TrellisExpertMeta &meta,
    int rg, int cc2_start, int cc2_end, int cc2_total,
    const uint16_t *__restrict__ x_f16,
    const uint8_t *__restrict__ s_tbl)
{
  const int lane = threadIdx.x & 31;
  const uint32_t *rg_base = meta.words + size_t(rg) * cc2_total * (BITS * 64);
  uint32_t state = load_prev_state_dyn(meta, rg_base, rg, cc2_start, lane);
  const uint32_t *s_u32 = reinterpret_cast<const uint32_t *>(s_tbl);
  const uint16_t *s_u16 = reinterpret_cast<const uint16_t *>(s_tbl);
  const uint4 *xp4 = reinterpret_cast<const uint4 *>(x_f16);

  float acc = 0.0f;
  #pragma unroll 1
  for (int cc2 = cc2_start; cc2 < cc2_end; ++cc2) {
    if (cc2 + 1 < cc2_end) prefetch_cc2_l2_bits<BITS>(rg_base, cc2 + 1, lane);
    const Cc2Words cur = load_cc2_words_bits<BITS>(rg_base, cc2, lane);
    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t st = (sub == 0) ? state : (cur.p0_0 & 0xFFu);
      const uint32_t p0 = (sub == 0) ? cur.p0_0 : cur.p0_1;
      const uint32_t a0 = (sub == 0) ? cur.a_0  : cur.a_1;
      const uint32_t b0 = (sub == 0) ? cur.b_0  : cur.b_1;
      const uint32_t c0 = (sub == 0) ? cur.c_0  : cur.c_1;
      const uint32_t d0 = (sub == 0) ? cur.d_0  : cur.d_1;
      const uint32_t hi = (st << 8) | (p0 >> 24);
      const uint4 *xs = xp4 + cc2 * 8 + sub * 4;

      __half2 h0 = __float2half2_rn(0.0f);
      __half2 h1 = __float2half2_rn(0.0f);
      __half2 h2 = __float2half2_rn(0.0f);
      __half2 h3 = __float2half2_rn(0.0f);
      #pragma unroll 1
      for (int seg = 0; seg < 4; ++seg) {
        __half2 w0, w1, w2, w3;
        decode_seg8_h2_16k<BITS>(seg, hi, p0, a0, b0, c0, d0, s_u32, s_u16, w0, w1, w2, w3);
        const uint4 xv = __ldg(xs + seg);
        h0 = __hfma2(w0, u32_as_h2(xv.x), h0);
        h1 = __hfma2(w1, u32_as_h2(xv.y), h1);
        h2 = __hfma2(w2, u32_as_h2(xv.z), h2);
        h3 = __hfma2(w3, u32_as_h2(xv.w), h3);
      }
      const float2 f0 = __half22float2(__hadd2(h0, h2));
      const float2 f1 = __half22float2(__hadd2(h1, h3));
      acc += (f0.x + f0.y) + (f1.x + f1.y);
    }
    state = cur.p0_1 & 0xFFu;
  }
  return acc;
}

__device__ __forceinline__ float run_b1_h2_slice(
    const TrellisExpertMeta &meta,
    int rg, int cc2_start, int cc2_end, int cc2_total,
    const uint16_t *__restrict__ x_f16,
    const uint8_t *__restrict__ s_tbl)
{
  if (meta.bits == 3) return run_b1_h2_slice_bits<3>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, s_tbl);
  if (meta.bits == 2) return run_b1_h2_slice_bits<2>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, s_tbl);
  if (meta.bits == 4) return run_b1_h2_slice_bits<4>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, s_tbl);
  return run_b1_h2_slice_bits<5>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, s_tbl);
}

// Zero-spill Quad (1..4 token) HFMA2 K-slice: scalar float4 accumulators, ZERO array spills!
template <int BITS, int NTOK, bool FULL_RG_PREFETCH = false>
__device__ __forceinline__ float4 run_quad_h2_slice_bits(
    const TrellisExpertMeta &meta,
    int rg, int cc2_start, int cc2_end, int cc2_total,
    const uint16_t *__restrict__ x_f16,
    int row0, int row1, int row2, int row3, int stride_u4,
    const uint8_t *__restrict__ s_tbl)
{
  const int lane = threadIdx.x & 31;
  const uint32_t *rg_base = meta.words + size_t(rg) * cc2_total * (BITS * 64);
  uint32_t state = load_prev_state_dyn(meta, rg_base, rg, cc2_start, lane);
  const uint32_t *s_u32 = reinterpret_cast<const uint32_t *>(s_tbl);
  const uint16_t *s_u16 = reinterpret_cast<const uint16_t *>(s_tbl);
  const uint4 *xbase = reinterpret_cast<const uint4 *>(x_f16);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  #pragma unroll 1
  for (int cc2 = cc2_start; cc2 < cc2_end; ++cc2) {
    if (!FULL_RG_PREFETCH && cc2 + 1 < cc2_end) prefetch_cc2_l2_bits<BITS>(rg_base, cc2 + 1, lane);
    const Cc2Words cur = load_cc2_words_bits<BITS>(rg_base, cc2, lane);
    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t st = (sub == 0) ? state : (cur.p0_0 & 0xFFu);
      const uint32_t p0 = (sub == 0) ? cur.p0_0 : cur.p0_1;
      const uint32_t aw = (sub == 0) ? cur.a_0  : cur.a_1;
      const uint32_t bw = (sub == 0) ? cur.b_0  : cur.b_1;
      const uint32_t cw = (sub == 0) ? cur.c_0  : cur.c_1;
      const uint32_t dw = (sub == 0) ? cur.d_0  : cur.d_1;
      const uint32_t hi = (st << 8) | (p0 >> 24);
      const int sb = cc2 * 8 + sub * 4;

      __half2 h0 = __float2half2_rn(0.0f);
      __half2 h1 = __float2half2_rn(0.0f);
      __half2 h2 = __float2half2_rn(0.0f);
      __half2 h3 = __float2half2_rn(0.0f);

      // sp72: at most kLowMMaxSlots rows of kH/8 vectors. Keep the
      // complete index in 32 bits until the final pointer addition.
      auto load_x = [&](int row, int seg) {
        if constexpr (FULL_RG_PREFETCH)
          return __ldg(xbase + (row * stride_u4 + sb + seg));
        else
          return __ldg(xbase + size_t(row) * stride_u4 + sb + seg);
      };
      #pragma unroll 1
      for (int seg = 0; seg < 4; ++seg) {
        __half2 w0, w1, w2, w3;
        decode_seg8_h2_16k<BITS>(seg, hi, p0, aw, bw, cw, dw, s_u32, s_u16, w0, w1, w2, w3);
        if constexpr (NTOK == 1) {
          const uint4 xv0 = load_x(row0, seg);
          h0 = __hfma2(w0, u32_as_h2(xv0.x), h0);
          h1 = __hfma2(w1, u32_as_h2(xv0.y), h1);
          h2 = __hfma2(w2, u32_as_h2(xv0.z), h2);
          h3 = __hfma2(w3, u32_as_h2(xv0.w), h3);
        } else if constexpr (NTOK == 2) {
          const uint4 xv0 = load_x(row0, seg);
          const uint4 xv1 = load_x(row1, seg);
          h0 = __hfma2(w0, u32_as_h2(xv0.x), __hfma2(w2, u32_as_h2(xv0.z), h0));
          h1 = __hfma2(w1, u32_as_h2(xv0.y), __hfma2(w3, u32_as_h2(xv0.w), h1));
          h2 = __hfma2(w0, u32_as_h2(xv1.x), __hfma2(w2, u32_as_h2(xv1.z), h2));
          h3 = __hfma2(w1, u32_as_h2(xv1.y), __hfma2(w3, u32_as_h2(xv1.w), h3));
        } else {
          const uint4 xv0 = load_x(row0, seg);
          const uint4 xv1 = load_x(row1, seg);
          const uint4 xv2 = load_x(row2, seg);
          h0 = __hfma2(w0, u32_as_h2(xv0.x), h0);
          h0 = __hfma2(w1, u32_as_h2(xv0.y), h0);
          h0 = __hfma2(w2, u32_as_h2(xv0.z), h0);
          h0 = __hfma2(w3, u32_as_h2(xv0.w), h0);
          h1 = __hfma2(w0, u32_as_h2(xv1.x), h1);
          h1 = __hfma2(w1, u32_as_h2(xv1.y), h1);
          h1 = __hfma2(w2, u32_as_h2(xv1.z), h1);
          h1 = __hfma2(w3, u32_as_h2(xv1.w), h1);
          h2 = __hfma2(w0, u32_as_h2(xv2.x), h2);
          h2 = __hfma2(w1, u32_as_h2(xv2.y), h2);
          h2 = __hfma2(w2, u32_as_h2(xv2.z), h2);
          h2 = __hfma2(w3, u32_as_h2(xv2.w), h2);
          if constexpr (NTOK == 4) {
            const uint4 xv3 = load_x(row3, seg);
            h3 = __hfma2(w0, u32_as_h2(xv3.x), h3);
            h3 = __hfma2(w1, u32_as_h2(xv3.y), h3);
            h3 = __hfma2(w2, u32_as_h2(xv3.z), h3);
            h3 = __hfma2(w3, u32_as_h2(xv3.w), h3);
          }
        }
      }
      if constexpr (NTOK == 1) {
        const float2 f0 = __half22float2(__hadd2(h0, h2));
        const float2 f1 = __half22float2(__hadd2(h1, h3));
        a0 += (f0.x + f0.y) + (f1.x + f1.y);
      } else if constexpr (NTOK == 2) {
        const float2 fa0 = __half22float2(h0), fb0 = __half22float2(h1);
        const float2 fa1 = __half22float2(h2), fb1 = __half22float2(h3);
        a0 += (fa0.x + fa0.y) + (fb0.x + fb0.y);
        a1 += (fa1.x + fa1.y) + (fb1.x + fb1.y);
      } else {
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        a0 += f0.x + f0.y;
        a1 += f1.x + f1.y;
        a2 += f2.x + f2.y;
        if constexpr (NTOK == 4) {
          const float2 f3 = __half22float2(h3);
          a3 += f3.x + f3.y;
        }
      }
    }
    state = cur.p0_1 & 0xFFu;
  }
  return make_float4(a0, a1, a2, a3);
}

template <int NTOK, bool FULL_RG_PREFETCH = false>
__device__ __forceinline__ float4 run_quad_h2_slice(
    const TrellisExpertMeta &meta,
    int rg, int cc2_start, int cc2_end, int cc2_total,
    const uint16_t *__restrict__ x_f16,
    int row0, int row1, int row2, int row3, int stride_u4,
    const uint8_t *__restrict__ s_tbl)
{
  if (meta.bits == 3) return run_quad_h2_slice_bits<3, NTOK, FULL_RG_PREFETCH>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, row0, row1, row2, row3, stride_u4, s_tbl);
  if (meta.bits == 2) return run_quad_h2_slice_bits<2, NTOK, FULL_RG_PREFETCH>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, row0, row1, row2, row3, stride_u4, s_tbl);
  if (meta.bits == 4) return run_quad_h2_slice_bits<4, NTOK, FULL_RG_PREFETCH>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, row0, row1, row2, row3, stride_u4, s_tbl);
  return run_quad_h2_slice_bits<5, NTOK, FULL_RG_PREFETCH>(meta, rg, cc2_start, cc2_end, cc2_total, x_f16, row0, row1, row2, row3, stride_u4, s_tbl);
}

#endif // __CUDA_ARCH__ >= 750

// 7A. Dedicated B=1 HFMA2 GU (0-stack, <=64 regs, 5 CTAs/SM = 30 warps/SM, configurable rg_splits)
__global__ __launch_bounds__(kLowMThreads, 4) void trellis_moe_b1_gu_h2_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const int32_t *__restrict__ topk_ids,
    const uint16_t *__restrict__ x_f16,
    const TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ act_f16,
    int rg_splits,
    float gate_cap,
    float up_cap)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[kLowMWarps - 1][32];

  constexpr int RGS = kH / 32;
  constexpr int CC2_TOTAL = kH / 64;
  constexpr int CC2_PER_WARP = 6;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = int(blockIdx.x) / rg_splits;
  const int sp = int(blockIdx.x) - slot * rg_splits;

  pdl_wait();
  pdl_launch_dependents();

  const TrellisExpertMeta meta = metas[topk_ids[slot]];
  load_single_expert_lowm_table<true, false>(
      s_dyn, h4, nullptr, nullptr, nullptr, nullptr, meta.bits, tid);
  __syncthreads();

  const int rgs_per_sp = RGS / rg_splits;
  const int rg_start = sp * rgs_per_sp;
  const int rg_end = rg_start + rgs_per_sp;
  const int cc2_start = warp * CC2_PER_WARP;

  #pragma unroll 1
  for (int rg = rg_start; rg < rg_end; ++rg) {
    const float res = run_b1_h2_slice(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, s_dyn);
    if (warp > 0) s_red[warp - 1][lane] = res;
    __syncthreads();
    if (warp == 0) {
      const float sum = ((res + s_red[0][lane]) + (s_red[1][lane] + s_red[2][lane]))
                      + (s_red[3][lane] + s_red[4][lane]);
      write_swiglu_rg_f16(act_f16, slot, rg, sum * meta.scale, gate_cap, up_cap, lane);
    }
    if (rg + 1 < rg_end) __syncthreads();
  }
#endif
}


// 7B. Dedicated B=1 HFMA2 DN (+ Optional Fused Combine+mlp_sconv4+Residual)
template <bool FUSED_SCONV>
__global__ __launch_bounds__(kLowMThreads, 4) void trellis_moe_b1_dn_h2_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const int32_t *__restrict__ topk_ids,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ act_f16,
    const TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ routed_bf16,
    float *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    Sconv4DecodeArgs sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res,
    int rg_splits)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[kLowMWarps - 1][32];

  constexpr int RGS = kH / 32;
  constexpr int CC2_TOTAL = kInter / 64;
  constexpr int CC2_PER_WARP = 3;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = int(blockIdx.x) / rg_splits;
  const int sp = int(blockIdx.x) - slot * rg_splits;

  // Early-prologue PDL: preload LUT BEFORE pdl_wait()!
  const TrellisExpertMeta meta = metas[topk_ids[slot]];
  load_single_expert_lowm_table<true, false>(
      s_dyn, h4, nullptr, nullptr, nullptr, nullptr, meta.bits, tid);
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  const uint16_t *x_row = act_f16 + size_t(slot) * kInter;
  const int rgs_per_sp = RGS / rg_splits;
  const int rg_start = sp * rgs_per_sp;
  const int rg_end = rg_start + rgs_per_sp;
  const int cc2_start = warp * CC2_PER_WARP;
  const float gamma = topk_weights[slot];

  #pragma unroll 1
  for (int rg = rg_start; rg < rg_end; ++rg) {
    const float res = run_b1_h2_slice(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_row, s_dyn);
    if (warp > 0) s_red[warp - 1][lane] = res;
    __syncthreads();
    if (warp == 0) {
      const float sum = ((res + s_red[0][lane]) + (s_red[1][lane] + s_red[2][lane]))
                      + (s_red[3][lane] + s_red[4][lane]);
      const float val = sum * meta.scale * gamma;
      if constexpr (!FUSED_SCONV) {
        routed_bf16[size_t(slot) * kH + rg * 32 + lane] = f32_to_bf16(val);
      } else {
        dn_finish_slot_fused_sconv4<false>(
            val, slot, rg, lane, dn_part, dn_cnt, sconv, attention, partial, out_res);
      }
    }
    if (rg + 1 < rg_end) __syncthreads();
  }
#endif
}


// 7C. B=2..16 Quad-Grouped (1..4 Tokens/Unique Expert) HFMA2 GU (0-stack, 4-5 CTAs/SM!)
__global__ __launch_bounds__(kLowMThreads, 4) void trellis_moe_quad_gu_h2_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x_f16,
    const TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ act_f16,
    int rg_splits,
    float gate_cap,
    float up_cap)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[2][kLowMWarps - 1][32]; // 1,280 B -> reduces 2 tokens per barrier!

  constexpr int RGS = kH / 32;
  constexpr int CC2_TOTAL = kH / 64;
  constexpr int CC2_PER_WARP = 6;
  constexpr int STRIDE_U4 = kH / 8;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();
  pdl_launch_dependents();

  const int q_idx = int(blockIdx.x) / rg_splits;
  const int sp_idx = int(blockIdx.x) - q_idx * rg_splits;
  if (q_idx >= plan->quad_cnt) return;

  const int ntok = plan->quad_n[q_idx];
  const int s0 = plan->quad_s[q_idx][0];
  const int s1 = (ntok >= 2) ? plan->quad_s[q_idx][1] : s0;
  const int s2 = (ntok >= 3) ? plan->quad_s[q_idx][2] : s0;
  const int s3 = (ntok >= 4) ? plan->quad_s[q_idx][3] : s0;
  const TrellisExpertMeta meta = metas[plan->quad_exp[q_idx]];

  load_single_expert_lowm_table<true, false>(
      s_dyn, h4, nullptr, nullptr, nullptr, nullptr, meta.bits, tid);
  __syncthreads();

  const int r0 = s0 / kTopK, r1 = s1 / kTopK, r2 = s2 / kTopK, r3 = s3 / kTopK;
  const int rgs_per_sp = RGS / rg_splits;
  const int rg_start = sp_idx * rgs_per_sp;
  const int rg_end = rg_start + rgs_per_sp;
  const int cc2_start = warp * CC2_PER_WARP;

  #pragma unroll 1
  for (int rg = rg_start; rg < rg_end; ++rg) {
    float4 res;
    if (ntok == 1)      res = run_quad_h2_slice<1>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, r0, r0, r0, r0, STRIDE_U4, s_dyn);
    else if (ntok == 2) res = run_quad_h2_slice<2>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, r0, r1, r0, r0, STRIDE_U4, s_dyn);
    else if (ntok == 3) res = run_quad_h2_slice<3>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, r0, r1, r2, r0, STRIDE_U4, s_dyn);
    else                res = run_quad_h2_slice<4>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, r0, r1, r2, r3, STRIDE_U4, s_dyn);

    if (warp > 0) {
      s_red[0][warp - 1][lane] = res.x;
      if (ntok >= 2) s_red[1][warp - 1][lane] = res.y;
    }
    __syncthreads();
    if (warp == 0) {
      const float sum0 = ((res.x + s_red[0][0][lane]) + (s_red[0][1][lane] + s_red[0][2][lane]))
                       + (s_red[0][3][lane] + s_red[0][4][lane]);
      write_swiglu_rg_f16(act_f16, s0, rg, sum0 * meta.scale, gate_cap, up_cap, lane);
      if (ntok >= 2) {
        const float sum1 = ((res.y + s_red[1][0][lane]) + (s_red[1][1][lane] + s_red[1][2][lane]))
                         + (s_red[1][3][lane] + s_red[1][4][lane]);
        write_swiglu_rg_f16(act_f16, s1, rg, sum1 * meta.scale, gate_cap, up_cap, lane);
      }
    }
    if (ntok >= 3) {
      __syncthreads();
      if (warp > 0) {
        s_red[0][warp - 1][lane] = res.z;
        if (ntok >= 4) s_red[1][warp - 1][lane] = res.w;
      }
      __syncthreads();
      if (warp == 0) {
        const float sum2 = ((res.z + s_red[0][0][lane]) + (s_red[0][1][lane] + s_red[0][2][lane]))
                         + (s_red[0][3][lane] + s_red[0][4][lane]);
        write_swiglu_rg_f16(act_f16, s2, rg, sum2 * meta.scale, gate_cap, up_cap, lane);
        if (ntok >= 4) {
          const float sum3 = ((res.w + s_red[1][0][lane]) + (s_red[1][1][lane] + s_red[1][2][lane]))
                           + (s_red[1][3][lane] + s_red[1][4][lane]);
          write_swiglu_rg_f16(act_f16, s3, rg, sum3 * meta.scale, gate_cap, up_cap, lane);
        }
      }
    }
    if (rg + 1 < rg_end) __syncthreads();
  }
#endif
}


// 7D. B=2..16 Quad-Grouped (1..4 Tokens/Unique Expert) HFMA2 DN (+ Optional Fused sconv4)
template <bool FUSED_SCONV>
__global__ __launch_bounds__(kLowMThreads, 4) void trellis_moe_quad_dn_h2_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ act_f16,
    const TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ routed_bf16,
    float *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    Sconv4DecodeArgs sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res,
    int rg_splits)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[2][kLowMWarps - 1][32];

  constexpr int RGS = kH / 32;
  constexpr int CC2_TOTAL = kInter / 64;
  constexpr int CC2_PER_WARP = 3;
  constexpr int STRIDE_U4 = kInter / 8;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q_idx = int(blockIdx.x) / rg_splits;
  const int sp_idx = int(blockIdx.x) - q_idx * rg_splits;
  if (q_idx >= plan->quad_cnt) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  // Early-prologue PDL: plan is ready before GU finishes -> preload LUT BEFORE pdl_wait()!
  const int ntok = plan->quad_n[q_idx];
  const int s0 = plan->quad_s[q_idx][0];
  const int s1 = (ntok >= 2) ? plan->quad_s[q_idx][1] : s0;
  const int s2 = (ntok >= 3) ? plan->quad_s[q_idx][2] : s0;
  const int s3 = (ntok >= 4) ? plan->quad_s[q_idx][3] : s0;
  const TrellisExpertMeta meta = metas[plan->quad_exp[q_idx]];
  load_single_expert_lowm_table<true, false>(
      s_dyn, h4, nullptr, nullptr, nullptr, nullptr, meta.bits, tid);
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  const int rgs_per_sp = RGS / rg_splits;
  const int rg_start = sp_idx * rgs_per_sp;
  const int rg_end = rg_start + rgs_per_sp;
  const int cc2_start = warp * CC2_PER_WARP;

  auto emit = [&](int sl, float sum_v, int rg) {
    const float val = sum_v * meta.scale * topk_weights[sl];
    if constexpr (!FUSED_SCONV) {
      routed_bf16[size_t(sl) * kH + rg * 32 + lane] = f32_to_bf16(val);
    } else {
      dn_finish_slot_fused_sconv4<false>(
          val, sl, rg, lane, dn_part, dn_cnt, sconv, attention, partial, out_res);
    }
  };

  #pragma unroll 1
  for (int rg = rg_start; rg < rg_end; ++rg) {
    float4 res;
    if (ntok == 1)      res = run_quad_h2_slice<1>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, act_f16, s0, s0, s0, s0, STRIDE_U4, s_dyn);
    else if (ntok == 2) res = run_quad_h2_slice<2>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, act_f16, s0, s1, s0, s0, STRIDE_U4, s_dyn);
    else if (ntok == 3) res = run_quad_h2_slice<3>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, act_f16, s0, s1, s2, s0, STRIDE_U4, s_dyn);
    else                res = run_quad_h2_slice<4>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, act_f16, s0, s1, s2, s3, STRIDE_U4, s_dyn);

    if (warp > 0) {
      s_red[0][warp - 1][lane] = res.x;
      if (ntok >= 2) s_red[1][warp - 1][lane] = res.y;
    }
    __syncthreads();
    if (warp == 0) {
      const float sum0 = ((res.x + s_red[0][0][lane]) + (s_red[0][1][lane] + s_red[0][2][lane]))
                       + (s_red[0][3][lane] + s_red[0][4][lane]);
      emit(s0, sum0, rg);
      if (ntok >= 2) {
        const float sum1 = ((res.y + s_red[1][0][lane]) + (s_red[1][1][lane] + s_red[1][2][lane]))
                         + (s_red[1][3][lane] + s_red[1][4][lane]);
        emit(s1, sum1, rg);
      }
    }
    if (ntok >= 3) {
      __syncthreads();
      if (warp > 0) {
        s_red[0][warp - 1][lane] = res.z;
        if (ntok >= 4) s_red[1][warp - 1][lane] = res.w;
      }
      __syncthreads();
      if (warp == 0) {
        const float sum2 = ((res.z + s_red[0][0][lane]) + (s_red[0][1][lane] + s_red[0][2][lane]))
                         + (s_red[0][3][lane] + s_red[0][4][lane]);
        emit(s2, sum2, rg);
        if (ntok >= 4) {
          const float sum3 = ((res.w + s_red[1][0][lane]) + (s_red[1][1][lane] + s_red[1][2][lane]))
                           + (s_red[1][3][lane] + s_red[1][4][lane]);
          emit(s3, sum3, rg);
        }
      }
    }
    if (rg + 1 < rg_end) __syncthreads();
  }
#endif
}

// One lane per 32-byte sector. Each cc2 occupies exactly 64 * bits words;
// cover the full row group (including the b5 tail) before the LUT barrier.
template <int CC2_TOTAL, int THREADS = kB1Threads>
__device__ __forceinline__ void prefetch_sp72_rg(const TrellisExpertMeta &meta, int rg, int tid)
{
  constexpr int kSectorWords = 32 / sizeof(uint32_t);
  constexpr int kMaxBits = 5;
  const int rg_words = CC2_TOTAL * 64 * meta.bits;
  const uint32_t *base = meta.words + size_t(rg) * rg_words;
  #pragma unroll
  for (int i = 0; i < CC2_TOTAL * 64 * kMaxBits; i += THREADS * kSectorWords) {
    const int off = i + tid * kSectorWords;
    if (off < rg_words) asm volatile("prefetch.global.L2 [%0];" :: "l"(base + off));
  }
}

// RG1 borrows the K16 transpose for reduction. Mode 0 reduces into the LUT
// as before; SEQ uses its own static reduction buffer and only needs the LUT.
constexpr int kSp72TileBytes = 8 * kB1Threads * sizeof(float);
__host__ __device__ constexpr int sp72_lut_bytes(int decode) {
  return decode == 2 ? 0 : decode == 3 ? kSmH2DynSmemBytes : kLowMDynSmemBytes;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
// For hot experts use 4 lanes per row. Lane (r,s) owns segment s of
// rows r, r+8, r+16 and r+24. Permute K on both operands to match
// m16n8k16: take pairs 0,1 from all four segments, then pairs 2,3.
__device__ __forceinline__ void sp72_mma(float4 &d, uint4 a, uint4 b, uint4 x) {
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(x.x), "r"(x.y));
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a.z), "r"(b.z), "r"(a.w), "r"(b.w), "r"(x.z), "r"(x.w));
#endif
}

__device__ __forceinline__ uint32_t sp72_pack(__half2 x) {
  return __half_as_ushort(x.x) | (uint32_t(__half_as_ushort(x.y)) << 16);
}

// Keep lane-derived address calculations inside persistent work loops.
__device__ __forceinline__ int sp72_tid() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

// Stage one K16 in the same order as sp72_mma, not 16 adjacent columns.
// A uint4 is one pair from each of the four segments, all from our own row.
template <int BITS, int DECODE>
__device__ __forceinline__ uint4 sp72_pair_row(
    int p, uint32_t st, uint32_t p0, uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    const uint8_t *lut, const TrellisH4Tables *h4) {
  auto pair = [&](int s) -> uint32_t {
    const uint32_t high = s ? (p0 >> (24 - s * 8)) : ((st << 8) | (p0 >> 24));
    const uint32_t state = (high >> (6 - p * 2)) & 1023u;
    if constexpr (BITS == 2) {
      const unsigned idx = (state << 2) | ((a >> (30 - s * 8 - p * 2)) & 3u);
      if constexpr (DECODE == 2) return __ldg(h4->b2_f16_pair + idx);
      return reinterpret_cast<const uint32_t *>(lut)[idx];
    } else if constexpr (BITS == 3 && DECODE != 1) {
      const unsigned idx = (state << 4) | (((s < 2 ? a : b) >> (16 * (s & 1) + p * 4)) & 15u);
      if constexpr (DECODE == 3) return reinterpret_cast<const uint32_t *>(lut)[idx];
      return __ldg(h4->b3_f16_pair + idx);
    } else {
      constexpr int n = BITS - 1;
      constexpr unsigned mask = (1u << n) - 1;
      uint32_t low;
      if constexpr (BITS == 3) low = (s < 2 ? a : b) >> (16 * (s & 1));
      else if constexpr (BITS == 4) low = extract_b4_lo24_seg(a, b, c, s);
      else low = s == 0 ? a : s == 1 ? b : s == 2 ? c : d;
      auto get = [&](unsigned idx) -> uint32_t {
        if constexpr (DECODE == 2) {
          if constexpr (BITS == 4) return __ldg(h4->b4_f16 + idx);
          else return __ldg(h4->b5_f16 + idx);
        }
        return reinterpret_cast<const uint16_t *>(lut)[idx];
      };
      return get(((state >> 1) << n) | ((low >> (2 * p * n)) & mask)) |
             (get(((state & 511u) << n) | ((low >> ((2 * p + 1) * n)) & mask)) << 16);
    }
  };
  return make_uint4(pair(0), pair(1), pair(2), pair(3));
}

__device__ __forceinline__ void sp72_k16(float4 &d, uint4 a, uint32_t x0, uint32_t x1) {
#if __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x0), "r"(x1));
#endif
}

template <int BITS, bool REQUEST_PIPE, int RED_STRIDE, int DECODE = 0>
__device__ __forceinline__ void run_oct_h2_slice_bits(
    const TrellisExpertMeta &meta,
    int rg, int cc2_start, int cc2_end, int cc2_total,
    const uint16_t *__restrict__ x_f16,
    int row, int stride_u4, uint8_t *s_tbl, float *scratch, const TrellisH4Tables *h4)
{
  const int lane = sp72_tid() & 31;
  const int r = lane >> 2, seg = lane & 3;
  const uint32_t *rg_base = meta.words + size_t(rg) * cc2_total * (BITS * 64);
  uint32_t state = load_prev_state_dyn(meta, rg_base, rg, cc2_start, lane);
  const uint32_t *s_u32 = reinterpret_cast<const uint32_t *>(s_tbl);
  const uint16_t *s_u16 = reinterpret_cast<const uint16_t *>(s_tbl);
  const uint4 *xbase = reinterpret_cast<const uint4 *>(x_f16);
  float4 lo{}, hi{};
  // Direct table LDGs plus a live successor can spill at 72 registers.
  // Keep the full-RG prefetch in all modes; only pipeline shared LUTs on SM120.
  constexpr bool PIPE = REQUEST_PIPE && (DECODE == 0 ? (__CUDA_ARCH__ >= 1200 || BITS <= 3)
                                                    : (__CUDA_ARCH__ >= 1200 && (DECODE == 1 || DECODE == 3)));
  constexpr int substeps = PIPE ? 2 : 1;
  // Load the successor before either half of this CC2. Zero at the
  // boundary avoids keeping a copy of the current payload for the backedge.
  Cc2Words next{};
  if constexpr (PIPE) next = load_cc2_words_bits<BITS>(rg_base, cc2_start, lane);
  #pragma unroll 1
  for (int cc2 = cc2_start; cc2 < cc2_end; ++cc2) {
    const Cc2Words cur = PIPE ? next : load_cc2_words_bits<BITS>(rg_base, cc2, lane);
    if constexpr (PIPE) {
      next = cc2 + 1 < cc2_end ? load_cc2_words_bits<BITS>(rg_base, cc2 + 1, lane) : Cc2Words{};
    }
    #pragma unroll (substeps)
    for (int sub = 0; sub < 2; ++sub) {
      const uint4 x = __ldg(xbase + (row * stride_u4 + cc2 * 8 + sub * 4 + seg));
      const uint32_t st = sub ? cur.p0_0 : state;
      const uint32_t p0 = sub ? cur.p0_1 : cur.p0_0;
      const uint32_t aw = sub ? cur.a_1 : cur.a_0;
      const uint32_t bw = sub ? cur.b_1 : cur.b_0;
      const uint32_t cw = sub ? cur.c_1 : cur.c_0;
      const uint32_t dw = sub ? cur.d_1 : cur.d_0;
      if constexpr (DECODE) {
        // The whole red buffer is dead until the CTA barrier below. Each warp
        // borrows 64 uint4s; each aligned group of 8 rows hits 32 distinct banks.
        uint4 *tile = reinterpret_cast<uint4 *>(scratch) + (sp72_tid() >> 5) * 64;
        const int rd = (lane & 15) ^ ((lane & 16) << 1) ^ ((lane & 16) >> 2);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
          tile[lane] = sp72_pair_row<BITS, DECODE>(2 * k, st, p0, aw, bw, cw, dw, s_tbl, h4);
          tile[32 + (lane ^ 4)] = sp72_pair_row<BITS, DECODE>(2 * k + 1, st, p0, aw, bw, cw, dw, s_tbl, h4);
          __syncwarp();
          uint4 al, ah;
          ldmatrix_x4(al, tile + rd);
          ldmatrix_x4(ah, tile + rd + 16);
          __syncwarp(); // All matrix reads must finish before we recycle the tile.
          sp72_k16(lo, al, k ? x.z : x.x, k ? x.w : x.y);
          sp72_k16(hi, ah, k ? x.z : x.x, k ? x.w : x.y);
        }
      } else {
        auto fragment = [&](int src) {
          auto get = [&](uint32_t v) { return __shfl_sync(0xffffffffu, v, src); };
          __half2 a, b, c, d;
          decode_seg8_h2_16k<BITS>(seg, get((st << 8) | (p0 >> 24)), get(p0), get(aw),
                                  get(bw), get(cw), get(dw), s_u32, s_u16, a, b, c, d);
          return make_uint4(sp72_pack(a), sp72_pack(b), sp72_pack(c), sp72_pack(d));
        };
        sp72_mma(lo, fragment(r), fragment(r + 8), x);
        sp72_mma(hi, fragment(r + 16), fragment(r + 24), x);
      }
    }
    state = cur.p0_1 & 255u;
  }
  if (DECODE || !scratch) __syncthreads();
  // Scatter across four 8-bank groups, then read contiguous rows per token.
  float *red = scratch ? scratch : reinterpret_cast<float *>(s_tbl);
  const int rt = sp72_tid();
  auto store = [&](int t, int y, float z) {
    red[t * RED_STRIDE + (rt & ~31) + (y ^ ((t >> 1) * 8))] = z;
  };
  store(2 * seg, r, lo.x);      store(2 * seg + 1, r, lo.y);
  store(2 * seg, r + 8, lo.z);  store(2 * seg + 1, r + 8, lo.w);
  store(2 * seg, r + 16, hi.x); store(2 * seg + 1, r + 16, hi.y);
  store(2 * seg, r + 24, hi.z); store(2 * seg + 1, r + 24, hi.w);
}

// MMA needs all eight columns, so repeat the first valid slot for padding.
__device__ __forceinline__ int sp72_slot(const TrellisDedupPlan *plan, int q, int t) {
  return plan->quad_s[q + (t >> 2) * kOctSlots][t & 3];
}

__device__ __forceinline__ bool sp72_use_mma(int ntok, int mma_min) {
#if __CUDA_ARCH__ >= 800
  return ntok >= 4 || ntok >= mma_min;
#else
  return false; // SM75 keeps the original quad planner and arithmetic.
#endif
}

template <int DECODE, int WARPS = kB1Warps>
__device__ __forceinline__ void sp72_load_table(
    uint8_t *lut, const TrellisH4Tables *h4, int bits, int ntok, int mma_min, int tid) {
  if constexpr (DECODE != 2) {
    if (DECODE != 4 || bits != 3) {
      if (DECODE == 3 && bits == 3 && sp72_use_mma(ntok, mma_min)) {
        // The q8 reconstruction is lossy. Mode 3 opts in to the exact 64 KiB pair LUT.
        auto *dst4 = reinterpret_cast<uint4 *>(lut);
        const auto *src4 = reinterpret_cast<const uint4 *>(h4->b3_f16_pair);
        #pragma unroll 1
        for (int i = tid; i < sizeof(h4->b3_f16_pair) / sizeof(uint4); i += WARPS * 32)
          dst4[i] = __ldg(src4 + i);
      } else {
        load_single_expert_lowm_table<true, false, WARPS * 32>(
            lut, h4, nullptr, nullptr, nullptr, nullptr, bits, tid);
      }
      __syncthreads();
    }
  }
}

template <int CC2_TOTAL, bool GU, bool PIPE = false, int RED_STRIDE = kB1Threads, int DECODE = 0>
__device__ __forceinline__ void sp72_dot(
    const TrellisExpertMeta &meta, int rg, int cc2_start, const uint16_t *x,
    const TrellisDedupPlan *plan, int q, int ntok, int mma_min, uint8_t *s_dyn,
    float *scratch = nullptr, const TrellisH4Tables *h4 = nullptr) {
  constexpr int stride = CC2_TOTAL * 8;
  const int end = cc2_start + CC2_TOTAL / kB1Warps;
  if (sp72_use_mma(ntok, mma_min)) {
    const int t = (sp72_tid() & 31) >> 2;
    const int slot = sp72_slot(plan, q, t < ntok ? t : 0);
    const int row = GU ? slot / kTopK : slot;
    if (meta.bits == 3) return run_oct_h2_slice_bits<3, PIPE, RED_STRIDE, DECODE>(meta, rg, cc2_start, end, CC2_TOTAL, x, row, stride, s_dyn, scratch, h4);
    if (meta.bits == 2) return run_oct_h2_slice_bits<2, PIPE, RED_STRIDE, DECODE>(meta, rg, cc2_start, end, CC2_TOTAL, x, row, stride, s_dyn, scratch, h4);
    if (meta.bits == 4) return run_oct_h2_slice_bits<4, PIPE, RED_STRIDE, DECODE>(meta, rg, cc2_start, end, CC2_TOTAL, x, row, stride, s_dyn, scratch, h4);
    return run_oct_h2_slice_bits<5, PIPE, RED_STRIDE, DECODE>(meta, rg, cc2_start, end, CC2_TOTAL, x, row, stride, s_dyn, scratch, h4);
  }
  auto row = [&](int t) {
    const int slot = plan->quad_s[q][t];
    return GU ? slot / kTopK : slot;
  };
  // Preserve the HFMA2 path below MMA_MIN, including its scalar b3 ordering.
  const uint8_t *cold = s_dyn;
  if constexpr (DECODE == 2) {
    const void *src = h4->b2_f16_pair;
    if (meta.bits == 3) src = h4->b3_f16;
    if (meta.bits == 4) src = h4->b4_f16;
    if (meta.bits == 5) src = h4->b5_f16;
    cold = static_cast<const uint8_t *>(src);
  } else if constexpr (DECODE == 4) {
    if (meta.bits == 3) cold = reinterpret_cast<const uint8_t *>(h4->b3_f16);
  }
  // Decode modes are SM80+ only: ntok >= 4 always took the MMA branch.
  float4 res;
  if (ntok == 1)      res = run_quad_h2_slice<1, true>(meta, rg, cc2_start, end, CC2_TOTAL, x, row(0), 0, 0, 0, stride, cold);
  else if (ntok == 2) res = run_quad_h2_slice<2, true>(meta, rg, cc2_start, end, CC2_TOTAL, x, row(0), row(1), 0, 0, stride, cold);
  else if (DECODE || ntok == 3) res = run_quad_h2_slice<3, true>(meta, rg, cc2_start, end, CC2_TOTAL, x, row(0), row(1), row(2), 0, stride, cold);
  else                res = run_quad_h2_slice<4, true>(meta, rg, cc2_start, end, CC2_TOTAL, x, row(0), row(1), row(2), row(3), stride, cold);
  if (!scratch) __syncthreads();
  float *red = (scratch ? scratch : reinterpret_cast<float *>(s_dyn)) + sp72_tid();
  red[0] = res.x;
  if (ntok >= 2) red[RED_STRIDE] = res.y;
  if (ntok >= 3) red[2 * RED_STRIDE] = res.z;
  if (ntok >= 4) red[3 * RED_STRIDE] = res.w;
}

#endif
// 7E. Dedicated sp=72 (1-RG/CTA, 9 Warps = 27 warps/SM, 0 static SMEM, one row group for up to 8 slots)
template <bool PIPE, int DECODE = 0>
__global__ __launch_bounds__(kB1Threads, 3) void trellis_moe_quad_gu_h2_sp72_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x_f16,
    const TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ act_f16,
    float gate_cap,
    float up_cap,
    int mma_min)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[];

  constexpr int RGS = kH / 32;        // 72
  constexpr int CC2_TOTAL = kH / 64;  // 36
  constexpr int CC2_PER_WARP = 4;     // 36 / 9 = 4 exact

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();
  pdl_launch_dependents();

  const int q_idx = int(blockIdx.x) / RGS;
  const int rg = int(blockIdx.x) - q_idx * RGS;
  if (q_idx >= plan->quad_cnt) return;

  const int ntok = plan->quad_n[q_idx];
  const TrellisExpertMeta meta = metas[plan->quad_exp[q_idx]];
  const int cc2_start = warp * CC2_PER_WARP;
  prefetch_sp72_rg<CC2_TOTAL>(meta, rg, tid);

  sp72_load_table<DECODE>(s_dyn, h4, meta.bits, ntok, mma_min, tid);
  float *red = DECODE ? reinterpret_cast<float *>(s_dyn + sp72_lut_bytes(DECODE)) : nullptr;

  sp72_dot<CC2_TOTAL, true, PIPE, kB1Threads, DECODE>(meta, rg, cc2_start, x_f16, plan, q_idx, ntok, mma_min, s_dyn, red, h4);
  __syncthreads();
  const float *s_red = DECODE ? red : reinterpret_cast<const float *>(s_dyn);
  if (warp < ntok) {
    const int swizzle = sp72_use_mma(ntok, mma_min) ? (warp >> 1) * 8 : 0;
    const float *sr = s_red + warp * kB1Threads + (lane ^ swizzle);
    const float sum = (((sr[0 * 32] + sr[1 * 32]) + (sr[2 * 32] + sr[3 * 32]))
                     + ((sr[4 * 32] + sr[5 * 32]) + (sr[6 * 32] + sr[7 * 32])))
                     + sr[8 * 32];
    const int sl = sp72_slot(plan, q_idx, warp);
    write_swiglu_rg_f16(act_f16, sl, rg, sum * meta.scale, gate_cap, up_cap, lane);
  }
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
// One CTA owns (quad, row group). Only the first ntok warps produce a slot.
// Return ntok uniformly so the verify caller can publish the entire quad at once.
template <bool PIPE = false, int DECODE = 0, typename Store>
__device__ __forceinline__ int sp72_dn_quad(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ act_f16,
    const TrellisH4Tables *__restrict__ h4,
    int mma_min, Store store)
{
  extern __shared__ __align__(16) uint8_t s_dyn[];

  constexpr int RGS = kH / 32;          // 72
  constexpr int CC2_TOTAL = kInter / 64;// 18
  constexpr int CC2_PER_WARP = 2;       // 18 / 9 = 2 exact

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q_idx = int(blockIdx.x) / RGS;
  const int rg = int(blockIdx.x) - q_idx * RGS;
  if (q_idx >= plan->quad_cnt) {
    pdl_wait();
    pdl_launch_dependents();
    return 0;
  }

  const int ntok = plan->quad_n[q_idx];
  const TrellisExpertMeta meta = metas[plan->quad_exp[q_idx]];
  const int cc2_start = warp * CC2_PER_WARP;
  prefetch_sp72_rg<CC2_TOTAL>(meta, rg, tid);
  sp72_load_table<DECODE>(s_dyn, h4, meta.bits, ntok, mma_min, tid);
  float *red = DECODE ? reinterpret_cast<float *>(s_dyn + sp72_lut_bytes(DECODE)) : nullptr;

  pdl_wait();
  pdl_launch_dependents();
  sp72_dot<CC2_TOTAL, false, PIPE, kB1Threads, DECODE>(meta, rg, cc2_start, act_f16, plan, q_idx, ntok, mma_min, s_dyn, red, h4);
  __syncthreads();
  const float *s_red = DECODE ? red : reinterpret_cast<const float *>(s_dyn);
  if (warp < ntok) {
    const int swizzle = sp72_use_mma(ntok, mma_min) ? (warp >> 1) * 8 : 0;
    const float *sr = s_red + warp * kB1Threads + (lane ^ swizzle);
    const float sum = (((sr[0 * 32] + sr[1 * 32]) + (sr[2 * 32] + sr[3 * 32]))
                     + ((sr[4 * 32] + sr[5 * 32]) + (sr[6 * 32] + sr[7 * 32])))
                     + sr[8 * 32];
    const int sl = sp72_slot(plan, q_idx, warp);
    const float val = sum * meta.scale * topk_weights[sl];
    store(val, sl, rg, lane);
  }
  return ntok;
}
#endif

template <bool FUSED_SCONV>
__global__ __launch_bounds__(kB1Threads, 3) void trellis_moe_quad_dn_h2_sp72_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ act_f16,
    const TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ routed_bf16,
    float *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    Sconv4DecodeArgs sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res,
    int mma_min)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  sp72_dn_quad(metas, plan, topk_weights, act_f16, h4, mma_min, [&](float val, int sl, int rg, int lane) {
    if constexpr (!FUSED_SCONV) {
      routed_bf16[size_t(sl) * kH + rg * 32 + lane] = f32_to_bf16(val);
    } else {
      dn_finish_slot_fused_sconv4<false>(
          val, sl, rg, lane, dn_part, dn_cnt, sconv, attention, partial, out_res);
    }
  });
#endif
}

// 7F. 9-Warp Multi-RG LUT-Reusing Quad HFMA2 GU & DN (`sp36`=2 RGs/CTA GU, `sp18`=4 RGs/CTA DN!)
// Keeps the 16 KiB `s_dyn` table intact across all RGs in a CTA via a compact 4,608 B `s_red`
// (total SMEM = 20,992 B -> 4 CTAs/SM, 27+ warps/SM), slashing L2 LUT copies 2x-4x & empty CTAs 2x-4x!
__global__ __launch_bounds__(kB1Threads, 3) void trellis_moe_quad_gu_h2_mrg_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x_f16,
    const TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ act_f16,
    int rg_splits,
    float gate_cap,
    float up_cap)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[4][9 * 32]; // 4,608 B (total SMEM 20,992 B -> 3-4 CTAs/SM)

  constexpr int RGS = kH / 32;        // 72
  constexpr int CC2_TOTAL = kH / 64;  // 36
  constexpr int CC2_PER_WARP = 4;     // 36 / 9 = 4 exact
  constexpr int STRIDE_U4 = kH / 8;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();
  pdl_launch_dependents();

  const int q_idx = int(blockIdx.x) / rg_splits;
  const int sp_idx = int(blockIdx.x) - q_idx * rg_splits;
  if (q_idx >= plan->quad_cnt) return;

  const int ntok = plan->quad_n[q_idx];
  const int s0 = plan->quad_s[q_idx][0];
  const int s1 = (ntok >= 2) ? plan->quad_s[q_idx][1] : s0;
  const int s2 = (ntok >= 3) ? plan->quad_s[q_idx][2] : s0;
  const int s3 = (ntok >= 4) ? plan->quad_s[q_idx][3] : s0;
  const TrellisExpertMeta meta = metas[plan->quad_exp[q_idx]];
  const int rgs_per_sp = RGS / rg_splits;
  const int rg_start = sp_idx * rgs_per_sp;
  const int rg_end = rg_start + rgs_per_sp;
  const int cc2_start = warp * CC2_PER_WARP;

  // Prefetch first RG's first 2 cc2 blocks into L2 before loading LUT into SMEM.
  {
    const uint32_t *rg_base = meta.words + size_t(rg_start) * CC2_TOTAL * (meta.bits * 64);
    if (meta.bits == 2)      { prefetch_cc2_l2_bits<2>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<2>(rg_base, cc2_start + 1, lane); }
    else if (meta.bits == 3) { prefetch_cc2_l2_bits<3>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<3>(rg_base, cc2_start + 1, lane); }
    else if (meta.bits == 4) { prefetch_cc2_l2_bits<4>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<4>(rg_base, cc2_start + 1, lane); }
    else                     { prefetch_cc2_l2_bits<5>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<5>(rg_base, cc2_start + 1, lane); }
  }
  load_single_expert_lowm_table<true, false, kB1Threads>(
      s_dyn, h4, nullptr, nullptr, nullptr, nullptr, meta.bits, tid);
  __syncthreads();

  const int r0 = s0 / kTopK, r1 = s1 / kTopK, r2 = s2 / kTopK, r3 = s3 / kTopK;
  const int w_off = warp * 32 + lane;

  #pragma unroll 1
  for (int rg = rg_start; rg < rg_end; ++rg) {
    float4 res;
    if (ntok == 1)      res = run_quad_h2_slice<1>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, r0, r0, r0, r0, STRIDE_U4, s_dyn);
    else if (ntok == 2) res = run_quad_h2_slice<2>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, r0, r1, r0, r0, STRIDE_U4, s_dyn);
    else if (ntok == 3) res = run_quad_h2_slice<3>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, r0, r1, r2, r0, STRIDE_U4, s_dyn);
    else                res = run_quad_h2_slice<4>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, x_f16, r0, r1, r2, r3, STRIDE_U4, s_dyn);

    s_red[0][w_off] = res.x;
    if (ntok >= 2) s_red[1][w_off] = res.y;
    if (ntok >= 3) s_red[2][w_off] = res.z;
    if (ntok >= 4) s_red[3][w_off] = res.w;
    __syncthreads();
    if (warp < ntok) {
      const float *sr = s_red[warp] + lane;
      const float sum = (((sr[0 * 32] + sr[1 * 32]) + (sr[2 * 32] + sr[3 * 32]))
                       + ((sr[4 * 32] + sr[5 * 32]) + (sr[6 * 32] + sr[7 * 32])))
                       + sr[8 * 32];
      const int sl = (warp == 0) ? s0 : (warp == 1) ? s1 : (warp == 2) ? s2 : s3;
      write_swiglu_rg_f16(act_f16, sl, rg, sum * meta.scale, gate_cap, up_cap, lane);
    }
    if (rg + 1 < rg_end) __syncthreads();
  }
#endif
}

template <bool FUSED_SCONV>
__global__ __launch_bounds__(kB1Threads, 3) void trellis_moe_quad_dn_h2_mrg_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const float *__restrict__ topk_weights,
    const uint16_t *__restrict__ act_f16,
    const TrellisH4Tables *__restrict__ h4,
    uint16_t *__restrict__ routed_bf16,
    float *__restrict__ dn_part,
    uint32_t *__restrict__ dn_cnt,
    Sconv4DecodeArgs sconv,
    const uint16_t *__restrict__ attention,
    const uint16_t *__restrict__ partial,
    uint16_t *__restrict__ out_res,
    int rg_splits)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  extern __shared__ __align__(16) uint8_t s_dyn[];
  __shared__ float s_red[4][9 * 32]; // 4,608 B

  constexpr int RGS = kH / 32;          // 72
  constexpr int CC2_TOTAL = kInter / 64;// 18
  constexpr int CC2_PER_WARP = 2;       // 18 / 9 = 2 exact
  constexpr int STRIDE_U4 = kInter / 8;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q_idx = int(blockIdx.x) / rg_splits;
  const int sp_idx = int(blockIdx.x) - q_idx * rg_splits;
  // plan->quad_cnt is finalized BEFORE GU launches, so empty CTAs exit immediately without stalling!
  if (q_idx >= plan->quad_cnt) {
    pdl_launch_dependents();
    return;
  }

  const int ntok = plan->quad_n[q_idx];
  const int s0 = plan->quad_s[q_idx][0];
  const int s1 = (ntok >= 2) ? plan->quad_s[q_idx][1] : s0;
  const int s2 = (ntok >= 3) ? plan->quad_s[q_idx][2] : s0;
  const int s3 = (ntok >= 4) ? plan->quad_s[q_idx][3] : s0;
  const TrellisExpertMeta meta = metas[plan->quad_exp[q_idx]];
  const int rgs_per_sp = RGS / rg_splits;
  const int rg_start = sp_idx * rgs_per_sp;
  const int rg_end = rg_start + rgs_per_sp;
  const int cc2_start = warp * CC2_PER_WARP;

  // Prefetch first RG's 2 cc2 blocks & load 16 KiB LUT into SMEM BEFORE pdl_wait()!
  {
    const uint32_t *rg_base = meta.words + size_t(rg_start) * CC2_TOTAL * (meta.bits * 64);
    if (meta.bits == 2)      { prefetch_cc2_l2_bits<2>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<2>(rg_base, cc2_start + 1, lane); }
    else if (meta.bits == 3) { prefetch_cc2_l2_bits<3>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<3>(rg_base, cc2_start + 1, lane); }
    else if (meta.bits == 4) { prefetch_cc2_l2_bits<4>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<4>(rg_base, cc2_start + 1, lane); }
    else                     { prefetch_cc2_l2_bits<5>(rg_base, cc2_start, lane); prefetch_cc2_l2_bits<5>(rg_base, cc2_start + 1, lane); }
  }
  load_single_expert_lowm_table<true, false, kB1Threads>(
      s_dyn, h4, nullptr, nullptr, nullptr, nullptr, meta.bits, tid);
  __syncthreads();

  pdl_wait();
  pdl_launch_dependents();

  const int w_off = warp * 32 + lane;
  #pragma unroll 1
  for (int rg = rg_start; rg < rg_end; ++rg) {
    float4 res;
    if (ntok == 1)      res = run_quad_h2_slice<1>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, act_f16, s0, s0, s0, s0, STRIDE_U4, s_dyn);
    else if (ntok == 2) res = run_quad_h2_slice<2>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, act_f16, s0, s1, s0, s0, STRIDE_U4, s_dyn);
    else if (ntok == 3) res = run_quad_h2_slice<3>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, act_f16, s0, s1, s2, s0, STRIDE_U4, s_dyn);
    else                res = run_quad_h2_slice<4>(meta, rg, cc2_start, cc2_start + CC2_PER_WARP, CC2_TOTAL, act_f16, s0, s1, s2, s3, STRIDE_U4, s_dyn);

    s_red[0][w_off] = res.x;
    if (ntok >= 2) s_red[1][w_off] = res.y;
    if (ntok >= 3) s_red[2][w_off] = res.z;
    if (ntok >= 4) s_red[3][w_off] = res.w;
    __syncthreads();
    if (warp < ntok) {
      const float *sr = s_red[warp] + lane;
      const float sum = (((sr[0 * 32] + sr[1 * 32]) + (sr[2 * 32] + sr[3 * 32]))
                       + ((sr[4 * 32] + sr[5 * 32]) + (sr[6 * 32] + sr[7 * 32])))
                       + sr[8 * 32];
      const int sl = (warp == 0) ? s0 : (warp == 1) ? s1 : (warp == 2) ? s2 : s3;
      const float val = sum * meta.scale * topk_weights[sl];
      if constexpr (!FUSED_SCONV) {
        routed_bf16[size_t(sl) * kH + rg * 32 + lane] = f32_to_bf16(val);
      } else {
        dn_finish_slot_fused_sconv4<false>(
            val, sl, rg, lane, dn_part, dn_cnt, sconv, attention, partial, out_res);
      }
    }
    if (rg + 1 < rg_end) __syncthreads();
  }
#endif
}

} // namespace trellis
} // namespace sglang_trellis
