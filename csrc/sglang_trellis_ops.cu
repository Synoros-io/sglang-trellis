// SPDX-License-Identifier: FSL-1.1-ALv2
// Standalone C ABI shared library exposing Blackwell/Hopper/Ampere (sm_80..sm_120) CUDA kernels for:
//   - 5-bit b5c dedicated per-regime kernels (`rg16` low-M unembed, `rg8` wo_ud [+ fused sconv4],
//     vectorized 6-CTA sink 3-source KVQR, and M-parallel BM=128/256/512 batched GEMM)
//   - Fused 1-launch Inkling2Gate (`router_linear + sigmoid + bias + top-8 + logsigmoid_renorm8`)
//   - QAH-validated glob8_k4_v3_pk8 TurboQuant Global KV store & fused last-CTA-combine attention
//   - Mixed-bit Trellis MoE (zero-MIO H4+u8x2 b=3 pair + direct b=2/4/5, dedicated B=1 / B=2..8
//     3-CTA/SM low-M [+ fused DN+combine+mlp_sconv+res], and BM=16/32/64 LDSM MMA)
// Zero framework coupling: callable from SGLang, vLLM, plain PyTorch ctypes, or pure C++.

#include "trellis_common.cuh"
#include "b5c_kernels.cuh"
#include "draft_w4_gemv.cuh"
#include "draft_engine_w4.cuh"
#include "tq_global_kv.cuh"
#include "trellis_moe_kernels.cuh"
#include "swa_decode_fused.cuh"
#include "norm_ctrl_fused.cuh"
#include "tq_decode_fused.cuh"
#include "decode_b1_megakernel.cuh"
#include "verify_norm_ctrl.cuh"
#include "trellis_moe_verify_sconv.cuh"
#include "verify_engine_b8.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

using namespace sglang_trellis;

struct DeviceCaps {
  int sm_count;
  int cc_major;
  int cc_minor;
  int l2_bytes;
  bool supports_pdl;
};

static void ensure_verify_b8_smem_attrs() {
  static std::atomic<bool> configured[16];
  int dev = 0;
  cudaGetDevice(&dev);
  int slot = (dev >= 0 && dev < 16) ? dev : 0;
  if (configured[slot].load(std::memory_order_acquire)) return;
  verify_nc::configure_verify_nc_b8();
  verify_moe::configure_verify_moe_b8();
  configured[slot].store(true, std::memory_order_release);
}

static DeviceCaps query_current_device_caps() {
  static std::atomic<int> cached_sm[16];
  static std::atomic<int> cached_cc[16];
  static std::atomic<int> cached_l2[16];
  int dev = 0;
  cudaGetDevice(&dev);
  int slot = (dev >= 0 && dev < 16) ? dev : 0;
  int sm = cached_sm[slot].load(std::memory_order_relaxed);
  int cc = cached_cc[slot].load(std::memory_order_relaxed);
  int l2 = cached_l2[slot].load(std::memory_order_relaxed);
  if (sm <= 0 || cc <= 0) {
    int maj = 0, min = 0;
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
    cc = maj * 10 + min;
    cached_sm[slot].store(sm, std::memory_order_relaxed);
    cached_cc[slot].store(cc, std::memory_order_relaxed);
    cached_l2[slot].store(l2, std::memory_order_relaxed);
  }
  return DeviceCaps{sm, cc / 10, cc % 10, l2, cc >= 90};
}

template <typename Fn>
static int query_cached_occ_blocks(int kind, Fn fn, int block_threads, size_t dyn_smem) {
  static std::atomic<int> cached_occ[24][16];
  int dev = 0;
  cudaGetDevice(&dev);
  int slot = (dev >= 0 && dev < 16) ? dev : 0;
  int occ = cached_occ[kind][slot].load(std::memory_order_relaxed);
  if (occ <= 0) {
    int tmp = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&tmp, fn, block_threads, dyn_smem) != cudaSuccess) {
      tmp = 0;
    }
    if (tmp > 0) cached_occ[kind][slot].store(tmp, std::memory_order_relaxed);
    occ = tmp;
  }
  return occ;
}

template <typename Fn>
static cudaError_t set_max_smem_carveout(Fn fn, int dyn_bytes) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, fn) == cudaSuccess) {
    int dev = 0;
    int max_optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (max_optin > 0 && int(attr.sharedSizeBytes) + dyn_bytes > max_optin) {
      // Kernel exceeds this GPU's opt-in SMEM ceiling (e.g. 64 KiB on sm_75 T4); skip cleanly.
      return cudaSuccess;
    }
  }
  cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes);
  if (err != cudaSuccess) return err;
  err = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  return err;
}

static cudaError_t ensure_trellis_smem_attrs() {
  static std::atomic<int> configured[16];
  int dev = 0;
  cudaGetDevice(&dev);
  int slot = (dev >= 0 && dev < 16) ? dev : 0;
  if (configured[slot].load(std::memory_order_acquire) != 0) return cudaSuccess;

  const int lowm_b = int(trellis::kLowMDynSmemBytes);
  const int lowm_ex_b = int(trellis::kLowMDynSmemBytesExactF32);
  const int mma_b = int(trellis::kMmaDynSmemBytes);
  cudaError_t err;
  #define SET_ATTR(fn, nb) do { err = set_max_smem_carveout((fn), (nb)); if (err != cudaSuccess) return err; } while (0)
  SET_ATTR((trellis::trellis_moe_b1_gu_kernel<false, false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_b1_gu_kernel<true,  false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_b1_gu_kernel<false, true>),  lowm_ex_b);
  SET_ATTR((trellis::trellis_moe_b1_dn_kernel<false, false, false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_b1_dn_kernel<false, true,  false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_b1_dn_kernel<false, false, true>),  lowm_ex_b);
  SET_ATTR((trellis::trellis_moe_b1_dn_kernel<true,  false, false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_b1_dn_kernel<true,  true,  false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_b1_dn_kernel<true,  false, true>),  lowm_ex_b);
  SET_ATTR((trellis::trellis_moe_b1_fused_gu_dn_kernel<false, false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_b1_fused_gu_dn_kernel<true,  false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_b1_fused_gu_dn_kernel<false, true>),  lowm_ex_b);
  SET_ATTR((trellis::trellis_moe_lowm_gu_paired_kernel<false, false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_lowm_gu_paired_kernel<true,  false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_lowm_gu_paired_kernel<false, true>),  lowm_ex_b);
  SET_ATTR((trellis::trellis_moe_lowm_dn_paired_kernel<false, false, false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_lowm_dn_paired_kernel<false, true,  false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_lowm_dn_paired_kernel<false, false, true>),  lowm_ex_b);
  SET_ATTR((trellis::trellis_moe_lowm_dn_paired_kernel<true,  false, false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_lowm_dn_paired_kernel<true,  true,  false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_lowm_dn_paired_kernel<true,  false, true>),  lowm_ex_b);
  SET_ATTR((trellis::trellis_moe_mma_kernel<false, false>), mma_b);
  SET_ATTR((trellis::trellis_moe_mma_kernel<false, true>),  mma_b);
  SET_ATTR((trellis::trellis_moe_mma_kernel<true,  false>), mma_b);
  SET_ATTR((trellis::trellis_moe_mma_kernel<true,  true>),  mma_b);
  // Eight warps of BM64 staging plus q8 and slot metadata exceed 48 KiB.
  SET_ATTR((trellis::trellis_moe_mma_kernel<false, false, 64>), mma_b);
  SET_ATTR((trellis::trellis_moe_mma_kernel<true,  false, 64>), mma_b);
  SET_ATTR(trellis::trellis_moe_b1_gu_h2_kernel, lowm_b);
  SET_ATTR((trellis::trellis_moe_b1_dn_h2_kernel<false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_b1_dn_h2_kernel<true>),  lowm_b);
  SET_ATTR(trellis::trellis_moe_quad_gu_h2_kernel, lowm_b);
  SET_ATTR((trellis::trellis_moe_quad_dn_h2_kernel<false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_quad_dn_h2_kernel<true>),  lowm_b);
  SET_ATTR(trellis::trellis_moe_quad_gu_h2_sp72_kernel<false>, lowm_b);
  SET_ATTR(trellis::trellis_moe_quad_gu_h2_sp72_kernel<true>, lowm_b);
  SET_ATTR((verify_moe::trellis_moe_quad_dn_h2_sp72_verify_sconv4_kernel<false, false>), lowm_b);
  SET_ATTR((verify_moe::trellis_moe_quad_dn_h2_sp72_verify_sconv4_kernel<false, true>), lowm_b);
  SET_ATTR((verify_moe::trellis_moe_quad_dn_h2_sp72_verify_sconv4_kernel<true, false>), lowm_b);
  SET_ATTR((verify_moe::trellis_moe_quad_dn_h2_sp72_verify_sconv4_kernel<true, true>), lowm_b);
  SET_ATTR((trellis::trellis_moe_quad_dn_h2_sp72_kernel<false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_quad_dn_h2_sp72_kernel<true>),  lowm_b);
  SET_ATTR(trellis::trellis_moe_quad_gu_h2_mrg_kernel, lowm_b);
  SET_ATTR((trellis::trellis_moe_quad_dn_h2_mrg_kernel<false>), lowm_b);
  SET_ATTR((trellis::trellis_moe_quad_dn_h2_mrg_kernel<true>),  lowm_b);
  SET_ATTR((mega::inkling2_b1_decode_megakernel<false, false>), lowm_b);
  SET_ATTR((mega::inkling2_b1_decode_megakernel<true,  false>), lowm_b);
  SET_ATTR((mega::inkling2_b1_decode_megakernel<false, true>),  lowm_ex_b);
  SET_ATTR(mega::inkling2_b1_local_visit_attn_to_router_kernel,  12288);
  SET_ATTR(mega::inkling2_b1_global_visit_attn_to_router_kernel, 16384);
  #undef SET_ATTR

  configured[slot].store(1, std::memory_order_release);
  return cudaSuccess;
}

template <int M_GROUPS, int K_WARPS>
static cudaError_t launch_b5c_linear_dispatch(
    bool l2_pin, dim3 grid, cudaStream_t stream, bool pdl,
    const uint32_t *words, const uint32_t *scales, const uint16_t *x_bf16,
    uint16_t *out_bf16, float *out_f32,
    int B, int rows, int cols, float softcap_val, int vocab_mask_from)
{
  if constexpr (M_GROUPS == 1) {
    if (B == 1) {
      if (l2_pin) {
        return launch_kernel_pdl(
            b5c::b5c_hmma_linear_kernel<1, K_WARPS, true, true>,
            grid, dim3(K_WARPS * 32), 0, stream, pdl,
            words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
      }
      return launch_kernel_pdl(
          b5c::b5c_hmma_linear_kernel<1, K_WARPS, false, true>,
          grid, dim3(K_WARPS * 32), 0, stream, pdl,
          words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
    }
  }
  if (l2_pin) {
    return launch_kernel_pdl(
        b5c::b5c_hmma_linear_kernel<M_GROUPS, K_WARPS, true, false>,
        grid, dim3(K_WARPS * 32), 0, stream, pdl,
        words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
  }
  return launch_kernel_pdl(
      b5c::b5c_hmma_linear_kernel<M_GROUPS, K_WARPS, false, false>,
      grid, dim3(K_WARPS * 32), 0, stream, pdl,
      words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
}

// Read the A/B overrides once, before graph replay. An unset LM-head
// setting inherits HIGH_BM; an explicit "auto" uses the normal heuristic.
static int b5c_bm_override(bool lm_head) {
  auto parse = [](const char *v) {
    if (v && !std::strcmp(v, "128")) return 128;
    if (v && !std::strcmp(v, "256")) return 256;
    if (v && !std::strcmp(v, "512")) return 512;
    return 0;
  };
  static const int high = parse(std::getenv("SGLANG_TRELLIS_B5C_HIGH_BM"));
  static const int head = [parse]() {
    const char *v = std::getenv("SGLANG_TRELLIS_B5C_LMHEAD_BM");
    return v ? parse(v) : high;
  }();
  return lm_head ? head : high;
}

static bool b5c_enough_ctas(int B, int bm, int n, int sms) {
  return n >= sms || int64_t(n) * (1 + (B - 1) / bm) >= 2 * sms;
}

static int b5c_mpar_bm(int B, int rg16, int sms, bool lm_head = false, bool head_bn4 = false) {
  if (B <= 128) return 128;
  if (int forced = b5c_bm_override(lm_head)) return forced;
  // Large N already fills the machine: BN4 BM128 keeps 2 CTAs/SM and beat
  // BN4 BM256 across B=384..1024; BN2 uses BM256 from B>=256.
  if (lm_head) return head_bn4 ? 128 : (B >= 256 ? 256 : 128);
  if (B >= 384 && b5c_enough_ctas(B, 512, rg16, sms)) return 512;
  return b5c_enough_ctas(B, 256, rg16, sms) ? 256 : 128;
}

template <int BN_RG16, int BM>
static cudaError_t launch_b5c_mpar_linear_dispatch(
    bool l2_pin, cudaStream_t stream, bool pdl,
    const uint32_t *words, const uint32_t *scales, const uint16_t *x_bf16,
    uint16_t *out_bf16, float *out_f32,
    int B, int rows, int cols, float softcap_val, int vocab_mask_from)
{
  const dim3 grid(1 + (rows - 1) / (16 * BN_RG16), 1 + (B - 1) / BM);
  const dim3 block(b5c::kMparThreads<BN_RG16, BM>);
  auto fn = l2_pin ? b5c::b5c_hmma_mpar_linear_kernel<BN_RG16, true, BM>
                   : b5c::b5c_hmma_mpar_linear_kernel<BN_RG16, false, BM>;
  constexpr int dyn = BN_RG16 == 4 && BM == 256 ? BN_RG16 * 4 * 8 * sizeof(uint32_t) : 0;
  if constexpr (dyn > 0) {
    // The BN4 scale table puts BM256 just over the static 48 KiB limit.
    static std::atomic<bool> configured[16][2]{};
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    if (dev >= 16 || !configured[dev][l2_pin].load(std::memory_order_acquire)) {
      err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
      if (err != cudaSuccess) return err;
      if (dev < 16) configured[dev][l2_pin].store(true, std::memory_order_release);
    }
  }
  return launch_kernel_pdl(fn, grid, block, dyn, stream, pdl,
      words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
}

template <int BM, int BN_RG16 = 1>
static cudaError_t launch_b5c_mpar_kvqr_dispatch(
    bool pin, int n, cudaStream_t stream, bool pdl,
    const uint32_t *words, const uint32_t *scales, const uint16_t *sink_w,
    const uint16_t *x_k, const uint16_t *x_v, const uint16_t *x_q, uint16_t *out_bf16,
    int B, int cols, int k_rg16, int v_rg16, int b5c_rg16, int sink_rows)
{
  auto fn = pin ? b5c::b5c_hmma_mpar_kvqr_3src_kernel<true, BM, BN_RG16>
                : b5c::b5c_hmma_mpar_kvqr_3src_kernel<false, BM, BN_RG16>;
  return launch_kernel_pdl(fn, dim3(n, 1 + (B - 1) / BM), dim3(BM == 128 ? 128 : 256),
      0, stream, pdl, words, scales, sink_w, x_k, x_v, x_q, out_bf16,
      B, cols, k_rg16, v_rg16, b5c_rg16, sink_rows);
}

template <bool FUSED_SCONV, int K_WARPS>
static cudaError_t launch_b5c_rg8_lowm_dispatch(
    bool l2_pin, dim3 grid, cudaStream_t stream, bool pdl,
    const uint32_t *words, const uint32_t *scales, const uint16_t *x_bf16,
    const Sconv4DecodeArgs &sc, uint16_t *out_bf16, float *out_f32,
    int B, int rows, int cols, float softcap_val)
{
  if (B == 1) {
    if (l2_pin) {
      return launch_kernel_pdl(
          b5c::b5c_rg8_lowm_kernel<FUSED_SCONV, K_WARPS, true, true>,
          grid, dim3(K_WARPS * 32), 0, stream, pdl,
          words, scales, x_bf16, sc, out_bf16, out_f32, B, rows, cols, softcap_val);
    }
    return launch_kernel_pdl(
        b5c::b5c_rg8_lowm_kernel<FUSED_SCONV, K_WARPS, false, true>,
        grid, dim3(K_WARPS * 32), 0, stream, pdl,
        words, scales, x_bf16, sc, out_bf16, out_f32, B, rows, cols, softcap_val);
  }
  if (l2_pin) {
    return launch_kernel_pdl(
        b5c::b5c_rg8_lowm_kernel<FUSED_SCONV, K_WARPS, true, false>,
        grid, dim3(K_WARPS * 32), 0, stream, pdl,
        words, scales, x_bf16, sc, out_bf16, out_f32, B, rows, cols, softcap_val);
  }
  return launch_kernel_pdl(
      b5c::b5c_rg8_lowm_kernel<FUSED_SCONV, K_WARPS, false, false>,
      grid, dim3(K_WARPS * 32), 0, stream, pdl,
      words, scales, x_bf16, sc, out_bf16, out_f32, B, rows, cols, softcap_val);
}

template <bool FUSED_SCONV>
static cudaError_t launch_b5c_rg8_mpar_dispatch(
    bool l2_pin, dim3 grid, cudaStream_t stream, bool pdl,
    const uint32_t *words, const uint32_t *scales, const uint16_t *x_bf16,
    const Sconv4DecodeArgs &sc, uint16_t *out_bf16, float *out_f32,
    int B, int rows, int cols, float softcap_val)
{
  if (l2_pin) {
    return launch_kernel_pdl(
        b5c::b5c_rg8_mpar_kernel<FUSED_SCONV, true>,
        grid, dim3(128), 0, stream, pdl,
        words, scales, x_bf16, sc, out_bf16, out_f32, B, rows, cols, softcap_val);
  }
  return launch_kernel_pdl(
      b5c::b5c_rg8_mpar_kernel<FUSED_SCONV, false>,
      grid, dim3(128), 0, stream, pdl,
      words, scales, x_bf16, sc, out_bf16, out_f32, B, rows, cols, softcap_val);
}

template <int M_GROUPS, int K_WARPS>
static cudaError_t launch_b5c_kvqr_dispatch(
    bool l2_pin, dim3 grid, cudaStream_t stream, bool pdl,
    const uint32_t *words, const uint32_t *scales, const uint16_t *sink_w,
    const uint16_t *x_k, const uint16_t *x_v, const uint16_t *x_q,
    uint16_t *out_bf16, int B, int cols, int k_rg16, int v_rg16, int b5c_rg16, int sink_rows)
{
  if (l2_pin) {
    return launch_kernel_pdl(
        b5c::b5c_hmma_kvqr_3src_kernel<M_GROUPS, K_WARPS, true>,
        grid, dim3(K_WARPS * 32), 0, stream, pdl,
        words, scales, sink_w, x_k, x_v, x_q, out_bf16, B, cols, k_rg16, v_rg16, b5c_rg16, sink_rows);
  }
  return launch_kernel_pdl(
      b5c::b5c_hmma_kvqr_3src_kernel<M_GROUPS, K_WARPS, false>,
      grid, dim3(K_WARPS * 32), 0, stream, pdl,
      words, scales, sink_w, x_k, x_v, x_q, out_bf16, B, cols, k_rg16, v_rg16, b5c_rg16, sink_rows);
}

static cudaError_t launch_trellis_b1_gu(
    bool b3_scalar, bool exact_f32, cudaStream_t stream, bool pdl,
    const trellis::TrellisExpertMeta *gu_metas, const int32_t *topk_ids,
    const uint16_t *x_bf16, const trellis::TrellisH4Tables *h4,
    const float *t2, const float *t3, const float *t4, const float *t5,
    uint16_t *act_bf16, float gate_cap, float up_cap)
{
  constexpr int kGrid = trellis::kTopK * (trellis::kH / 32); // 576 exact!
  if (exact_f32) {
    return launch_kernel_pdl(
        trellis::trellis_moe_b1_gu_kernel<false, true>,
        dim3(kGrid), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytesExactF32, stream, pdl,
        gu_metas, topk_ids, x_bf16, h4, t2, t3, t4, t5, act_bf16, gate_cap, up_cap);
  }
  if (b3_scalar) {
    return launch_kernel_pdl(
        trellis::trellis_moe_b1_gu_kernel<true, false>,
        dim3(kGrid), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
        gu_metas, topk_ids, x_bf16, h4, t2, t3, t4, t5, act_bf16, gate_cap, up_cap);
  }
  return launch_kernel_pdl(
      trellis::trellis_moe_b1_gu_kernel<false, false>,
      dim3(kGrid), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
      gu_metas, topk_ids, x_bf16, h4, t2, t3, t4, t5, act_bf16, gate_cap, up_cap);
}

template <bool FUSED_SCONV>
static cudaError_t launch_trellis_b1_dn(
    bool b3_scalar, bool exact_f32, cudaStream_t stream, bool pdl,
    const trellis::TrellisExpertMeta *dn_metas, const int32_t *topk_ids,
    const float *topk_weights, const uint16_t *act_bf16, const trellis::TrellisH4Tables *h4,
    const float *t2, const float *t3, const float *t4, const float *t5,
    uint16_t *routed_bf16, float *dn_part, uint32_t *dn_cnt, const Sconv4DecodeArgs &sc,
    const uint16_t *attention, const uint16_t *partial, uint16_t *out_res)
{
  constexpr int kGrid = trellis::kTopK * (trellis::kH / 32); // 576 exact!
  if (exact_f32) {
    return launch_kernel_pdl(
        trellis::trellis_moe_b1_dn_kernel<FUSED_SCONV, false, true>,
        dim3(kGrid), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytesExactF32, stream, pdl,
        dn_metas, topk_ids, topk_weights, act_bf16, h4, t2, t3, t4, t5,
        routed_bf16, dn_part, dn_cnt, sc, attention, partial, out_res);
  }
  if (b3_scalar) {
    return launch_kernel_pdl(
        trellis::trellis_moe_b1_dn_kernel<FUSED_SCONV, true, false>,
        dim3(kGrid), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
        dn_metas, topk_ids, topk_weights, act_bf16, h4, t2, t3, t4, t5,
        routed_bf16, dn_part, dn_cnt, sc, attention, partial, out_res);
  }
  return launch_kernel_pdl(
      trellis::trellis_moe_b1_dn_kernel<FUSED_SCONV, false, false>,
      dim3(kGrid), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
      dn_metas, topk_ids, topk_weights, act_bf16, h4, t2, t3, t4, t5,
      routed_bf16, dn_part, dn_cnt, sc, attention, partial, out_res);
}

static cudaError_t launch_trellis_paired_gu(
    bool b3_scalar, bool exact_f32, int grid_ctas, int rg_splits, cudaStream_t stream, bool pdl,
    const trellis::TrellisExpertMeta *gu_metas, const trellis::TrellisDedupPlan *plan,
    const uint16_t *x_bf16, const trellis::TrellisH4Tables *h4,
    const float *t2, const float *t3, const float *t4, const float *t5,
    uint16_t *act_bf16, float gate_cap, float up_cap)
{
  if (exact_f32) {
    return launch_kernel_pdl(
        trellis::trellis_moe_lowm_gu_paired_kernel<false, true>,
        dim3(grid_ctas), dim3(trellis::kLowMThreads), trellis::kLowMDynSmemBytesExactF32, stream, pdl,
        gu_metas, plan, x_bf16, h4, t2, t3, t4, t5, act_bf16, rg_splits, gate_cap, up_cap);
  }
  if (b3_scalar) {
    return launch_kernel_pdl(
        trellis::trellis_moe_lowm_gu_paired_kernel<true, false>,
        dim3(grid_ctas), dim3(trellis::kLowMThreads), trellis::kLowMDynSmemBytes, stream, pdl,
        gu_metas, plan, x_bf16, h4, t2, t3, t4, t5, act_bf16, rg_splits, gate_cap, up_cap);
  }
  return launch_kernel_pdl(
      trellis::trellis_moe_lowm_gu_paired_kernel<false, false>,
      dim3(grid_ctas), dim3(trellis::kLowMThreads), trellis::kLowMDynSmemBytes, stream, pdl,
      gu_metas, plan, x_bf16, h4, t2, t3, t4, t5, act_bf16, rg_splits, gate_cap, up_cap);
}

template <bool FUSED_SCONV>
static cudaError_t launch_trellis_paired_dn(
    bool b3_scalar, bool exact_f32, int grid_ctas, int rg_splits, cudaStream_t stream, bool pdl,
    const trellis::TrellisExpertMeta *dn_metas, const trellis::TrellisDedupPlan *plan,
    const float *topk_weights, const uint16_t *act_bf16, const trellis::TrellisH4Tables *h4,
    const float *t2, const float *t3, const float *t4, const float *t5,
    uint16_t *routed_bf16, float *dn_part, uint32_t *dn_cnt, const Sconv4DecodeArgs &sc,
    const uint16_t *attention, const uint16_t *partial, uint16_t *out_res)
{
  if (exact_f32) {
    return launch_kernel_pdl(
        trellis::trellis_moe_lowm_dn_paired_kernel<FUSED_SCONV, false, true>,
        dim3(grid_ctas), dim3(trellis::kLowMThreads), trellis::kLowMDynSmemBytesExactF32, stream, pdl,
        dn_metas, plan, topk_weights, act_bf16, h4, t2, t3, t4, t5,
        routed_bf16, dn_part, dn_cnt, sc, attention, partial, out_res, rg_splits);
  }
  if (b3_scalar) {
    return launch_kernel_pdl(
        trellis::trellis_moe_lowm_dn_paired_kernel<FUSED_SCONV, true, false>,
        dim3(grid_ctas), dim3(trellis::kLowMThreads), trellis::kLowMDynSmemBytes, stream, pdl,
        dn_metas, plan, topk_weights, act_bf16, h4, t2, t3, t4, t5,
        routed_bf16, dn_part, dn_cnt, sc, attention, partial, out_res, rg_splits);
  }
  return launch_kernel_pdl(
      trellis::trellis_moe_lowm_dn_paired_kernel<FUSED_SCONV, false, false>,
      dim3(grid_ctas), dim3(trellis::kLowMThreads), trellis::kLowMDynSmemBytes, stream, pdl,
      dn_metas, plan, topk_weights, act_bf16, h4, t2, t3, t4, t5,
      routed_bf16, dn_part, dn_cnt, sc, attention, partial, out_res, rg_splits);
}

static mega::DecodeB1ModelDesc g_host_mega_model[16];
static std::atomic<int> g_host_mega_model_ready[16];
static std::mutex g_host_mega_model_mu;

static cudaError_t launch_trellis_b1_fused_gu_dn(
    bool b3_scalar, bool exact_f32, int grid_ctas, cudaStream_t stream, bool pdl,
    const trellis::TrellisExpertMeta *gu_metas, const trellis::TrellisExpertMeta *dn_metas,
    const int32_t *topk_ids, const float *topk_weights, const uint16_t *x_bf16,
    const trellis::TrellisH4Tables *h4,
    const float *t2, const float *t3, const float *t4, const float *t5,
    uint16_t *act_bf16, float *dn_part, uint32_t *dn_cnt, uint32_t *slot_bar,
    const Sconv4DecodeArgs &sc, const uint16_t *attention, const uint16_t *partial,
    uint16_t *out_res, float gate_cap, float up_cap)
{
  if (exact_f32) {
    return launch_kernel_pdl(
        trellis::trellis_moe_b1_fused_gu_dn_kernel<false, true>,
        dim3(grid_ctas), dim3(trellis::kLowMThreads), trellis::kLowMDynSmemBytesExactF32, stream, pdl,
        gu_metas, dn_metas, topk_ids, topk_weights, x_bf16, h4, t2, t3, t4, t5,
        act_bf16, dn_part, dn_cnt, slot_bar, sc, attention, partial, out_res, gate_cap, up_cap);
  }
  if (b3_scalar) {
    return launch_kernel_pdl(
        trellis::trellis_moe_b1_fused_gu_dn_kernel<true, false>,
        dim3(grid_ctas), dim3(trellis::kLowMThreads), trellis::kLowMDynSmemBytes, stream, pdl,
        gu_metas, dn_metas, topk_ids, topk_weights, x_bf16, h4, t2, t3, t4, t5,
        act_bf16, dn_part, dn_cnt, slot_bar, sc, attention, partial, out_res, gate_cap, up_cap);
  }
  return launch_kernel_pdl(
      trellis::trellis_moe_b1_fused_gu_dn_kernel<false, false>,
      dim3(grid_ctas), dim3(trellis::kLowMThreads), trellis::kLowMDynSmemBytes, stream, pdl,
      gu_metas, dn_metas, topk_ids, topk_weights, x_bf16, h4, t2, t3, t4, t5,
      act_bf16, dn_part, dn_cnt, slot_bar, sc, attention, partial, out_res, gate_cap, up_cap);
}

struct Sp72Kernels {
  decltype(&trellis::trellis_moe_quad_gu_h2_sp72_kernel<true>) gu;
  decltype(&verify_moe::trellis_moe_quad_dn_h2_sp72_verify_sconv4_kernel<true, true>) dn;
  decltype(&verify_moe::sp72_seq_verify_kernel<true, 9>) seq_gu, seq_dn;
};

// Capture one of the W9 decoders; keep the original PIPE variants for mode 0.
template <int D>
static Sp72Kernels sp72_kernels() {
  return {trellis::trellis_moe_quad_gu_h2_sp72_kernel<true, D>,
          verify_moe::trellis_moe_quad_dn_h2_sp72_verify_sconv4_kernel<true, true, D>,
          verify_moe::sp72_seq_verify_kernel<true, 9, D>,
          verify_moe::sp72_seq_verify_kernel<false, 9, D>};
}

static Sp72Kernels sp72_select(int decode) {
  switch (decode) {
    case 1: return sp72_kernels<1>(); // shared scalar b3
    case 2: return sp72_kernels<2>(); // all tables through L1
    case 3: return sp72_kernels<3>(); // shared exact b3 pairs
    case 4: return sp72_kernels<4>(); // only b3 through L1
    default: return sp72_kernels<0>();
  }
}

static cudaError_t sp72_decode_attrs(const Sp72Kernels &k, int decode) {
  if (decode != 2 && decode != 3) return cudaSuccess;
  int dev;
  auto err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  static std::atomic<unsigned> configured[16]{};
  const unsigned bit = 1u << decode;
  auto *slot = unsigned(dev) < 16 ? &configured[dev] : nullptr;
  if (slot && (slot->load(std::memory_order_acquire) & bit)) return cudaSuccess;
  auto configure = [&](auto fn, int tile_bytes) {
    return decode == 2
        ? cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1)
        : cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               trellis::sp72_lut_bytes(decode) + tile_bytes);
  };
  if ((err = configure(k.gu, trellis::kSp72TileBytes)) != cudaSuccess ||
      (err = configure(k.dn, trellis::kSp72TileBytes)) != cudaSuccess ||
      (err = configure(k.seq_gu, 0)) != cudaSuccess ||
      (err = configure(k.seq_dn, 0)) != cudaSuccess) return err;
  if (slot) slot->fetch_or(bit, std::memory_order_release);
  return cudaSuccess;
}

// Only the batched branch reads this knob. A captured graph retains the
// selected specialization. Unknown values act like "auto".
static int trellis_batch_bm(int tokens) {
  const char *s = std::getenv("SGLANG_TRELLIS_MOE_BM");
  if (s && !std::strcmp(s, "16")) return 16;
  if (s && !std::strcmp(s, "32")) return 32;
  if (s && !std::strcmp(s, "64")) return 64;
  // The eight-warp BM64 wins by B=512 with the shared LUT.
  return tokens >= 480 ? 64 : tokens >= 96 ? 32 : 16;
}

template <int BM, bool LUT_L1>
static int launch_trellis_batch(
    const trellis::TrellisExpertMeta *gu, const trellis::TrellisExpertMeta *dn,
    const trellis::TrellisH4Tables *tables, const uint16_t *x, const int32_t *ids,
    const float *weights, uint16_t *act, uint16_t *routed, trellis::TrellisDedupPlan *plan,
    int slots, float gate_cap, float up_cap, bool scalar, float *acc, cudaStream_t stream, bool pdl) {
  constexpr int log_bm = BM == 64 ? 6 : BM == 32 ? 5 : 4;
  constexpr int warps = trellis::kBatchWarps<BM>;
  constexpr int splits = trellis::kH / (32 * warps);
  // Give each active expert a slot before counting additional full tiles.
  const int experts = slots < trellis::kExperts ? slots : trellis::kExperts;
  const int max_tiles = experts + (slots - experts) / BM;
  const dim3 grid(max_tiles * splits), block(32 * warps);
  // Only the BM64 q8 shared table needs the >48 KiB opt-in.
  const size_t smem = LUT_L1 ? 0 : (scalar ? trellis::kMmaDynSmemBytes / 2 : trellis::kMmaDynSmemBytes);
  cudaError_t err = launch_kernel_pdl(
      trellis::trellis_build_dedup_plan_kernel, dim3(1), dim3(256), 0, stream, pdl,
      ids, plan, slots, log_bm);
  if (err != cudaSuccess) return -20;
  auto gu_kernel = scalar ? trellis::trellis_moe_mma_kernel<false, true, BM, LUT_L1>
                          : trellis::trellis_moe_mma_kernel<false, false, BM, LUT_L1>;
  auto dn_kernel = scalar ? trellis::trellis_moe_mma_kernel<true, true, BM, LUT_L1>
                          : trellis::trellis_moe_mma_kernel<true, false, BM, LUT_L1>;
  err = launch_kernel_pdl(gu_kernel, grid, block, smem, stream, pdl,
                          gu, plan, weights, x, tables, act, gate_cap, up_cap, static_cast<float *>(nullptr));
  if (err != cudaSuccess) return -21;
  err = launch_kernel_pdl(dn_kernel, grid, block, smem, stream, pdl,
                          dn, plan, weights, act, tables, routed, gate_cap, up_cap, acc);
  return err == cudaSuccess ? 0 : -22;
}

} // namespace

extern "C" {

// ---------------------------------------------------------------------------
// 0. Device & Occupancy Query + Table Precomputation
// ---------------------------------------------------------------------------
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
  if (out_b5c_lowm_blocks_per_sm) {
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ, b5c::b5c_hmma_linear_kernel<1, 3, false>, 96, 0);
    *out_b5c_lowm_blocks_per_sm = occ;
  }
  if (out_trellis_lowm_blocks_per_sm) {
    ensure_trellis_smem_attrs();
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ, trellis::trellis_moe_b1_gu_kernel<false, false>,
        trellis::kB1Threads, trellis::kLowMDynSmemBytes);
    *out_trellis_lowm_blocks_per_sm = occ;
  }
  if (out_trellis_mma_blocks_per_sm) {
    ensure_trellis_smem_attrs();
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ, trellis::trellis_moe_mma_kernel<false, false>,
        trellis::kMmaThreads, trellis::kMmaDynSmemBytes);
    *out_trellis_mma_blocks_per_sm = occ;
  }
  return 0;
}

void st_prepare_trellis_h4_tables(
    const float *tbl2_f32,
    const float *tbl3_f32,
    const float *tbl4_f32,
    const float *tbl5_f32,
    void *out_h4_host)
{
  trellis::prepare_trellis_h4_tables_host(
      tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32,
      reinterpret_cast<trellis::TrellisH4Tables *>(out_h4_host));
}

size_t st_trellis_h4_tables_bytes() {
  return sizeof(trellis::TrellisH4Tables);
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
  trellis::swizzle_trellis_packed(planes_flat, eb, rows, cols, bits, out_words);
}

// ---------------------------------------------------------------------------
// 2. 5-bit b5c `rg16` Linear (unembed & generic linear: low-M + M-parallel)
// ---------------------------------------------------------------------------
int st_b5c_linear(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    float *part_y,
    uint32_t *sk_cnt,
    uint16_t *out_bf16,
    float *out_f32,
    int B,
    int rows,
    int cols,
    float softcap_val,
    int vocab_mask_from,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  (void)part_y; (void)sk_cnt;
  if (!words || !scales || !x_bf16 || (!out_bf16 && !out_f32)) return -1;
  if (B <= 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -2;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const bool pin = (l2_pin != 0);
  const int rg16 = (rows + 15) / 16;
  const int cc4_count = ((cols / 32) + 3) / 4;

  if (B <= 8) {
    if (rg16 < caps.sm_count * 2 && cc4_count >= 16 && (cc4_count % 8) == 0) {
      cudaError_t err = launch_b5c_linear_dispatch<1, 8>(
          pin, dim3(rg16, 1, 1), stream, pdl,
          words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
      return (err == cudaSuccess) ? 0 : -10;
    }
    if (rg16 < caps.sm_count * 2 && cc4_count >= 12) {
      cudaError_t err = launch_b5c_linear_dispatch<1, 6>(
          pin, dim3(rg16, 1, 1), stream, pdl,
          words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
      return (err == cudaSuccess) ? 0 : -11;
    }
    cudaError_t err = launch_b5c_linear_dispatch<1, 3>(
        pin, dim3(rg16, 1, 1), stream, pdl,
        words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
    return (err == cudaSuccess) ? 0 : -12;
  }

  if (B > 32) {
    const bool lm_head = rg16 >= caps.sm_count * 4;
    static const bool head_bn4 = []() {
      const char *v = std::getenv("SGLANG_TRELLIS_B5C_LMHEAD_BN");
      return !v || std::strcmp(v, "2") != 0;
    }();
    const int bm = b5c_mpar_bm(B, rg16, caps.sm_count, lm_head, head_bn4);
    auto launch = [&](auto fn) {
      return fn(pin, stream, pdl, words, scales, x_bf16, out_bf16, out_f32,
                B, rows, cols, softcap_val, vocab_mask_from);
    };
    cudaError_t err;
    if (bm == 512) err = launch(launch_b5c_mpar_linear_dispatch<1, 512>);
    else if (lm_head && B > 128 && head_bn4)
      err = bm == 256 ? launch(launch_b5c_mpar_linear_dispatch<4, 256>)
                      : launch(launch_b5c_mpar_linear_dispatch<4, 128>);
    else if (lm_head) err = bm == 256 ? launch(launch_b5c_mpar_linear_dispatch<2, 256>)
                                      : launch(launch_b5c_mpar_linear_dispatch<2, 128>);
    else err = bm == 256 ? launch(launch_b5c_mpar_linear_dispatch<1, 256>)
                         : launch(launch_b5c_mpar_linear_dispatch<1, 128>);
    return (err == cudaSuccess) ? 0 : (lm_head ? -21 : -22);
  }

  if (B <= 16) {
    // M_GROUPS=2 (kTileM=16) for B=9..16 (halves DSPARK B=9 verify padding vs kTileM=32!).
    if (rg16 < caps.sm_count * 2 && cc4_count >= 12) {
      cudaError_t err = launch_b5c_linear_dispatch<2, 6>(
          pin, dim3(rg16, 1, 1), stream, pdl,
          words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
      return (err == cudaSuccess) ? 0 : -25;
    }
    cudaError_t err = launch_b5c_linear_dispatch<2, 3>(
        pin, dim3(rg16, 1, 1), stream, pdl,
        words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
    return (err == cudaSuccess) ? 0 : -26;
  }

  const int m_tiles = (B + 31) / 32;
  if (rg16 * m_tiles < caps.sm_count * 2 && cc4_count >= 12) {
    cudaError_t err = launch_b5c_linear_dispatch<4, 6>(
        pin, dim3(rg16, m_tiles, 1), stream, pdl,
        words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
    return (err == cudaSuccess) ? 0 : -23;
  }
  cudaError_t err = launch_b5c_linear_dispatch<4, 3>(
      pin, dim3(rg16, m_tiles, 1), stream, pdl,
      words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val, vocab_mask_from);
  return (err == cudaSuccess) ? 0 : -24;
}

// ---------------------------------------------------------------------------
// 2B. Dedicated `RG8` b5c Linear & Fused `wo_ud + static W=4 attn_sconv`!
// ---------------------------------------------------------------------------
int st_b5c_linear_rg8(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    uint16_t *out_bf16,
    float *out_f32,
    int B,
    int rows,
    int cols,
    float softcap_val,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  if (!words || !scales || !x_bf16 || (!out_bf16 && !out_f32)) return -1;
  if (B <= 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -2;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const bool pin = (l2_pin != 0);
  const int rg8 = (rows + 7) / 8;
  const int cc4_count = ((cols / 32) + 3) / 4;
  const Sconv4DecodeArgs dummy_sc{};

  if (B <= 16) {
    if (cc4_count >= 12) {
      cudaError_t err = launch_b5c_rg8_lowm_dispatch<false, 6>(
          pin, dim3(rg8, 1, 1), stream, pdl,
          words, scales, x_bf16, dummy_sc, out_bf16, out_f32, B, rows, cols, softcap_val);
      return (err == cudaSuccess) ? 0 : -10;
    }
    cudaError_t err = launch_b5c_rg8_lowm_dispatch<false, 3>(
        pin, dim3(rg8, 1, 1), stream, pdl,
        words, scales, x_bf16, dummy_sc, out_bf16, out_f32, B, rows, cols, softcap_val);
    return (err == cudaSuccess) ? 0 : -11;
  }
  if (B >= 256) {
    const int forced = b5c_bm_override(false);
    if (forced >= 256 || (!forced && b5c_enough_ctas(B, 256, rg8, caps.sm_count))) {
      auto fn = pin ? b5c::b5c_rg8_mpar_256_kernel<true> : b5c::b5c_rg8_mpar_256_kernel<false>;
      cudaError_t err = launch_kernel_pdl(fn, dim3(rg8, 1 + (B - 1) / 256), dim3(256),
          0, stream, pdl, words, scales, x_bf16, out_bf16, out_f32, B, rows, cols, softcap_val);
      return (err == cudaSuccess) ? 0 : -20;
    }
  }
  const int m_tiles = (B + 63) / 64;
  cudaError_t err = launch_b5c_rg8_mpar_dispatch<false>(
      pin, dim3(rg8, m_tiles, 1), stream, pdl,
      words, scales, x_bf16, dummy_sc, out_bf16, out_f32, B, rows, cols, softcap_val);
  return (err == cudaSuccess) ? 0 : -20;
}

int st_b5c_linear_rg8_sconv4_decode(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    const uint16_t *sconv_w_bf16,
    const float *sconv_w_f32,
    int64_t sw0,
    int64_t sw1,
    uint16_t *cache_bf16,
    int64_t sc0,
    int64_t sc1,
    const int64_t *indices,
    const uint8_t *mask,
    const uint8_t *track_mask,
    const int64_t *track_indices,
    float sconv_scale,
    uint16_t *out_bf16,
    int B,
    int rows,
    int cols,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  if (!words || !scales || !x_bf16 || (!sconv_w_bf16 && !sconv_w_f32) ||
      !cache_bf16 || !indices || !mask || !out_bf16) return -1;
  if (B <= 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -2;

  const Sconv4DecodeArgs sc{
      sconv_w_bf16, sconv_w_f32, sw0, sw1, cache_bf16, sc0, sc1,
      indices, mask, track_mask, track_indices, sconv_scale};
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const bool pin = (l2_pin != 0);
  const int rg8 = (rows + 7) / 8;
  const int cc4_count = ((cols / 32) + 3) / 4;

  if (B <= 16) {
    if (cc4_count >= 12) {
      cudaError_t err = launch_b5c_rg8_lowm_dispatch<true, 6>(
          pin, dim3(rg8, 1, 1), stream, pdl,
          words, scales, x_bf16, sc, out_bf16, nullptr, B, rows, cols, 0.0f);
      return (err == cudaSuccess) ? 0 : -10;
    }
    cudaError_t err = launch_b5c_rg8_lowm_dispatch<true, 3>(
        pin, dim3(rg8, 1, 1), stream, pdl,
        words, scales, x_bf16, sc, out_bf16, nullptr, B, rows, cols, 0.0f);
    return (err == cudaSuccess) ? 0 : -11;
  }
  const int m_tiles = (B + 63) / 64;
  cudaError_t err = launch_b5c_rg8_mpar_dispatch<true>(
      pin, dim3(rg8, m_tiles, 1), stream, pdl,
      words, scales, x_bf16, sc, out_bf16, nullptr, B, rows, cols, 0.0f);
  return (err == cudaSuccess) ? 0 : -20;
}

int st_b5c_linear_rg16_sconv4_decode(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    const uint16_t *sconv_w_bf16,
    const float *sconv_w_f32,
    int64_t sw0,
    int64_t sw1,
    uint16_t *cache_bf16,
    int64_t sc0,
    int64_t sc1,
    const int64_t *indices,
    const uint8_t *mask,
    const uint8_t *track_mask,
    const int64_t *track_indices,
    float sconv_scale,
    uint16_t *out_bf16,
    int B,
    int rows,
    int cols,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  if (!words || !scales || !x_bf16 || (!sconv_w_bf16 && !sconv_w_f32) ||
      !cache_bf16 || !indices || !mask || !out_bf16) return -1;
  if (B <= 0 || B > 16 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -2;

  const Sconv4DecodeArgs sc{
      sconv_w_bf16, sconv_w_f32, sw0, sw1, cache_bf16, sc0, sc1,
      indices, mask, track_mask, track_indices, sconv_scale};
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const bool pin = (l2_pin != 0);
  const int rg16 = (rows + 15) / 16;
  cudaError_t err;
  if (B == 1) {
    if (pin) {
      err = launch_kernel_pdl(
          b5c::b5c_hmma_linear_sconv4_kernel<1, 6, true, true>,
          dim3(rg16, 1, 1), dim3(6 * 32), 0, stream, pdl,
          words, scales, x_bf16, sc, out_bf16, B, rows, cols);
    } else {
      err = launch_kernel_pdl(
          b5c::b5c_hmma_linear_sconv4_kernel<1, 6, false, true>,
          dim3(rg16, 1, 1), dim3(6 * 32), 0, stream, pdl,
          words, scales, x_bf16, sc, out_bf16, B, rows, cols);
    }
  } else if (B <= 8) {
    if (pin) {
      err = launch_kernel_pdl(
          b5c::b5c_hmma_linear_sconv4_kernel<1, 6, true, false>,
          dim3(rg16, 1, 1), dim3(6 * 32), 0, stream, pdl,
          words, scales, x_bf16, sc, out_bf16, B, rows, cols);
    } else {
      err = launch_kernel_pdl(
          b5c::b5c_hmma_linear_sconv4_kernel<1, 6, false, false>,
          dim3(rg16, 1, 1), dim3(6 * 32), 0, stream, pdl,
          words, scales, x_bf16, sc, out_bf16, B, rows, cols);
    }
  } else {
    if (pin) {
      err = launch_kernel_pdl(
          b5c::b5c_hmma_linear_sconv4_kernel<2, 6, true, false>,
          dim3(rg16, 1, 1), dim3(6 * 32), 0, stream, pdl,
          words, scales, x_bf16, sc, out_bf16, B, rows, cols);
    } else {
      err = launch_kernel_pdl(
          b5c::b5c_hmma_linear_sconv4_kernel<2, 6, false, false>,
          dim3(rg16, 1, 1), dim3(6 * 32), 0, stream, pdl,
          words, scales, x_bf16, sc, out_bf16, B, rows, cols);
    }
  }
  return (err == cudaSuccess) ? 0 : -10;
}

// ---------------------------------------------------------------------------
// 3. 1-Launch 3-Source KVQR (+ Vectorized 4-Row/CTA BF16 Sink) for ALL Batch Sizes!
// ---------------------------------------------------------------------------
static bool verify_option(const char *name, const char *value = "1") {
  const char *s = std::getenv(name);
  return s && !std::strcmp(s, value);
}

static bool verify_default_on(const char *name) {
  const char *s = std::getenv(name);
  return !s || std::strcmp(s, "0") != 0;
}

int st_b5c_kvqr_3src(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *sink_w,
    const uint16_t *x_k,
    const uint16_t *x_v,
    const uint16_t *x_q,
    float *part_y,
    uint32_t *sk_cnt,
    uint16_t *out_bf16,
    int B,
    int cols,
    int k_rg16,
    int v_rg16,
    int b5c_rg16,
    int sink_rows,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  (void)part_y; (void)sk_cnt;
  if (!words || !scales || !x_k || !x_v || !x_q || !out_bf16) return -1;
  if (B <= 0 || cols <= 0 || (cols % 32) != 0 || b5c_rg16 <= 0 || sink_rows < 0) return -2;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const bool pin = (l2_pin != 0);
  const int sink_ctas_lowm = (sink_rows > 0 && sink_w != nullptr)
                           ? ((sink_rows + b5c::kLowmSinkRowsPerCta - 1) / b5c::kLowmSinkRowsPerCta) : 0;
  const int sink_ctas_mpar = (sink_rows > 0 && sink_w != nullptr)
                           ? ((sink_rows + b5c::kSinkRowsPerCta - 1) / b5c::kSinkRowsPerCta) : 0;
  const int total_ctas = b5c_rg16 + sink_ctas_lowm;
  const int total_ctas_mpar = b5c_rg16 + sink_ctas_mpar;
  const int cc4_count = ((cols / 32) + 3) / 4;

  if (B <= 8) {
    const bool stream_weights = B >= 2 && verify_default_on("SGLANG_TRELLIS_KVQR_EVICT");
    static const int kvqr_kwarps = []() {
      const char *e = std::getenv("SGLANG_TRELLIS_KVQR_KWARPS");
      return (e && std::atoi(e) == 3) ? 3 : 6;
    }();
    if (cc4_count >= 12 && kvqr_kwarps == 6) {
      cudaError_t err = launch_b5c_kvqr_dispatch<1, 6>(
          pin && !stream_weights, dim3(total_ctas, 1, 1), stream, pdl,
          words, scales, sink_w, x_k, x_v, x_q, out_bf16,
          B, cols, k_rg16, v_rg16, b5c_rg16, sink_rows);
      return (err == cudaSuccess) ? 0 : -10;
    }
    cudaError_t err = launch_b5c_kvqr_dispatch<1, 3>(
        pin && !stream_weights, dim3(total_ctas, 1, 1), stream, pdl,
        words, scales, sink_w, x_k, x_v, x_q, out_bf16,
        B, cols, k_rg16, v_rg16, b5c_rg16, sink_rows);
    return (err == cudaSuccess) ? 0 : -11;
  }

  if (B > 32) {
    static const int bn = []() {
      const char *v = std::getenv("SGLANG_TRELLIS_B5C_KVQR_BN");
      if (v && !std::strcmp(v, "1")) return 1;
      if (v && !std::strcmp(v, "2")) return 2;
      return 0;
    }();
    // Only pair complete RG16s using the same X. A forced BM512 keeps BN1.
    const int forced = B > 128 ? b5c_bm_override(false) : 0;
    const bool paired = B > 128 && forced != 512 && ((k_rg16 | v_rg16 | b5c_rg16) & 1) == 0 &&
                        (bn == 2 || (bn == 0 && B >= 256));
    const int n = paired ? b5c_rg16 / 2 + sink_ctas_mpar : total_ctas_mpar;
    const int bm = paired ? (forced ? forced : (B <= 896 ? 128 : 256))
                          : b5c_mpar_bm(B, n, caps.sm_count);
    auto launch = paired ? (bm == 256 ? launch_b5c_mpar_kvqr_dispatch<256, 2>
                                      : launch_b5c_mpar_kvqr_dispatch<128, 2>)
                : bm == 512 ? launch_b5c_mpar_kvqr_dispatch<512>
                : bm == 256 ? launch_b5c_mpar_kvqr_dispatch<256>
                            : launch_b5c_mpar_kvqr_dispatch<128>;
    cudaError_t err = launch(pin, n, stream, pdl,
        words, scales, sink_w, x_k, x_v, x_q, out_bf16,
        B, cols, k_rg16, v_rg16, b5c_rg16, sink_rows);
    return (err == cudaSuccess) ? 0 : -21;
  }

  if (B <= 16) {
    cudaError_t err = launch_b5c_kvqr_dispatch<2, 3>(
        pin, dim3(total_ctas, 1, 1), stream, pdl,
        words, scales, sink_w, x_k, x_v, x_q, out_bf16,
        B, cols, k_rg16, v_rg16, b5c_rg16, sink_rows);
    return (err == cudaSuccess) ? 0 : -23;
  }

  const int m_tiles = (B + 31) / 32;
  cudaError_t err = launch_b5c_kvqr_dispatch<4, 3>(
      pin, dim3(total_ctas, m_tiles, 1), stream, pdl,
      words, scales, sink_w, x_k, x_v, x_q, out_bf16,
      B, cols, k_rg16, v_rg16, b5c_rg16, sink_rows);
  return (err == cudaSuccess) ? 0 : -22;
}

// ---------------------------------------------------------------------------
// 3B. Fused 1-Launch Inkling2Gate (`router_linear + top-8 + logsigmoid_renorm8`)
// ---------------------------------------------------------------------------
int st_inkling2_fused_gate_topk(
    const uint16_t *x_bf16,
    const uint16_t *w_bf16,
    const float *bias_f32,
    float *gate_logits,
    uint32_t *gate_cnt,
    int32_t *out_ids,
    float *out_weights,
    float route_scale,
    int B,
    int use_pdl,
    void *stream_ptr)
{
  if (!x_bf16 || !w_bf16 || !gate_logits || !gate_cnt || !out_ids || !out_weights) return -1;
  if (B <= 0) return 0;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  cudaError_t err = b5c::launch_gate_topk(stream, pdl,
      x_bf16, w_bf16, bias_f32, gate_logits, gate_cnt, out_ids, out_weights, route_scale, B);
  return (err == cudaSuccess) ? 0 : -10;
}

// ---------------------------------------------------------------------------
// 4. `glob8_k4_v3_pk8` TurboQuant Global KV Store & Fused-Combine Attention
// ---------------------------------------------------------------------------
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
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  cudaError_t err = launch_kernel_pdl(
      tq::tq_store_slots_kernel, dim3(num_tokens), dim3(256), 0, stream, pdl,
      k_bf16, v_bf16, out_cache_loc, positions, signs, tq_words, tq_scales,
      loc_to_pk, pk_bitmap, pk_hint, pk_k_rot, pk_v_rot, pk_cap, manage_pk);
  return (err == cudaSuccess) ? 0 : -10;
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

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;

  const bool use_group1 = (num_q_tokens <= 4);
  const int head_blocks = use_group1 ? tq::kNumQHeads : tq::kNumKVHeads;

  if (num_splits == 1) {
    cudaError_t err;
    if (use_group1) {
      err = launch_kernel_pdl(
          tq::tq_attn_split_gqa3_kernel<1, true>, dim3(num_q_tokens, head_blocks, 1), dim3(128), 0, stream, pdl,
          q_bf16, tq_words, tq_scales, req_to_token, query_req_idx, query_pos, query_seq_len,
          signs, loc_to_pk, pk_k_rot, pk_v_rot, rel_bias, sinks, gate,
          nullptr, nullptr, nullptr, nullptr, out_bf16, req_stride, 1);
    } else {
      err = launch_kernel_pdl(
          tq::tq_attn_split_gqa3_kernel<3, true>, dim3(num_q_tokens, head_blocks, 1), dim3(128), 0, stream, pdl,
          q_bf16, tq_words, tq_scales, req_to_token, query_req_idx, query_pos, query_seq_len,
          signs, loc_to_pk, pk_k_rot, pk_v_rot, rel_bias, sinks, gate,
          nullptr, nullptr, nullptr, nullptr, out_bf16, req_stride, 1);
    }
    return (err == cudaSuccess) ? 0 : -10;
  }

  if (!part_m || !part_l || !part_o) return -3;
  cudaError_t err;
  if (use_group1) {
    err = launch_kernel_pdl(
        tq::tq_attn_split_gqa3_kernel<1, false>, dim3(num_q_tokens, head_blocks, num_splits), dim3(128), 0, stream, pdl,
        q_bf16, tq_words, tq_scales, req_to_token, query_req_idx, query_pos, query_seq_len,
        signs, loc_to_pk, pk_k_rot, pk_v_rot, rel_bias, sinks, gate,
        part_m, part_l, part_o, split_cnt, out_bf16, req_stride, num_splits);
  } else {
    err = launch_kernel_pdl(
        tq::tq_attn_split_gqa3_kernel<3, false>, dim3(num_q_tokens, head_blocks, num_splits), dim3(128), 0, stream, pdl,
        q_bf16, tq_words, tq_scales, req_to_token, query_req_idx, query_pos, query_seq_len,
        signs, loc_to_pk, pk_k_rot, pk_v_rot, rel_bias, sinks, gate,
        part_m, part_l, part_o, split_cnt, out_bf16, req_stride, num_splits);
  }
  if (err != cudaSuccess) return -11;
  if (split_cnt != nullptr) return 0;

  err = launch_kernel_pdl(
      tq::tq_combine_inv_rht_gate_sink_kernel, dim3(num_q_tokens, tq::kNumQHeads), dim3(32), 0, stream, pdl,
      part_m, part_l, part_o, sinks, gate, signs, out_bf16, num_splits);
  return (err == cudaSuccess) ? 0 : -12;
}

// ---------------------------------------------------------------------------
// 5. Mixed-Bit Trellis MoE Forward (B=1 / B=2..8 3-CTA/SM Low-M & BM=16/32/64 MMA)
// ---------------------------------------------------------------------------
int st_trellis_moe_forward(
    const trellis::TrellisExpertMeta *gu_metas,
    const trellis::TrellisExpertMeta *dn_metas,
    const trellis::TrellisH4Tables *h4_tables,
    const float *tbl2_f32,
    const float *tbl3_f32,
    const float *tbl4_f32,
    const float *tbl5_f32,
    const uint16_t *x_bf16,
    const int32_t *topk_ids,
    const float *topk_weights,
    uint16_t *act_bf16,
    uint16_t *routed_bf16,
    uint16_t *out_bf16,
    void *dedup_plan_buf,
    int B,
    float gate_cap,
    float up_cap,
    int combine,
    int exact_f32_tables,
    int b3_scalar_mode,
    int use_pdl,
    void *stream_ptr)
{
  if (!gu_metas || !dn_metas || !h4_tables || !tbl2_f32 || !tbl3_f32 || !tbl4_f32 || !tbl5_f32 ||
      !x_bf16 || !topk_ids || !topk_weights || !act_bf16 || !routed_bf16)
    return -1;
  if (combine != 0 && !out_bf16) return -2;
  if (B <= 0) return 0;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const bool exact_f32 = (exact_f32_tables != 0);
  const bool b3_scalar = (b3_scalar_mode != 0);
  cudaError_t attr_err = ensure_trellis_smem_attrs();
  if (attr_err != cudaSuccess) return -9;

  const Sconv4DecodeArgs dummy_sc{};

  const char *legacy_env = std::getenv("SGLANG_TRELLIS_LEGACY_MOE");
  const bool use_quad_h2 =
      (!exact_f32)
      && (dedup_plan_buf != nullptr)
      && (B >= 2 && B <= trellis::kLowMMaxTokens)
      && !(legacy_env && legacy_env[0] == '1');

  if (use_quad_h2) {
    auto *plan = reinterpret_cast<trellis::TrellisDedupPlan *>(dedup_plan_buf);
    const char *fast_env = std::getenv("SGLANG_TRELLIS_FAST_MOE");
    const bool use_fast_moe = (fast_env && fast_env[0] == '1');
    if (use_fast_moe) {
      ensure_verify_b8_smem_attrs();
      cudaError_t err = launch_kernel_pdl(
          verify_moe::trellis_build_quad_h2_bitgrouped_plan_kernel, dim3(1), dim3(256), 0, stream, pdl,
          topk_ids, x_bf16, gu_metas, dn_metas, plan, B);
      if (err != cudaSuccess) return -16;
      const int num_ctas = (caps.sm_count > 0 ? caps.sm_count : 188) * 3;
      err = launch_kernel_pdl(
          verify_moe::trellis_moe_quad_gu_h2_fast_kernel,
          dim3(num_ctas), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
          gu_metas, plan, plan->x_f16, h4_tables, act_bf16, gate_cap, up_cap);
      if (err != cudaSuccess) return -17;
      err = launch_kernel_pdl(
          verify_moe::trellis_moe_quad_dn_h2_fast_kernel<false>,
          dim3(num_ctas), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
          dn_metas, plan, topk_weights, act_bf16, h4_tables, routed_bf16,
          nullptr, nullptr, dummy_sc, nullptr, nullptr, nullptr);
      if (err != cudaSuccess) return -18;
    } else {
      const int total_slots = B * trellis::kTopK;
      int gu_splits = 72;
      int dn_splits = 72;
      if (const char *sp_env = std::getenv("SGLANG_TRELLIS_QUAD_SPLITS")) {
        const int v = std::atoi(sp_env);
        if (v > 0 && (72 % v) == 0) { gu_splits = v; dn_splits = v; }
      }
      if (const char *gu_env = std::getenv("SGLANG_TRELLIS_GU_SPLITS")) {
        const int v = std::atoi(gu_env);
        if (v > 0 && (72 % v) == 0) gu_splits = v;
      }
      if (const char *dn_env = std::getenv("SGLANG_TRELLIS_DN_SPLITS")) {
        const int v = std::atoi(dn_env);
        if (v > 0 && (72 % v) == 0) dn_splits = v;
      }
      cudaError_t err;
      if (B >= 2 && B <= 8 && gu_splits == 72 && dn_splits == 72) {
        err = launch_kernel_pdl(trellis::trellis_build_quad_h2_plan_kernel<true>,
            dim3(trellis::sp72_plan_ctas(B)), dim3(256), 0, stream, pdl, topk_ids, x_bf16, plan, B);
      } else {
        err = launch_kernel_pdl(
            verify_moe::trellis_build_quad_h2_bitgrouped_plan_kernel, dim3(1), dim3(256), 0, stream, pdl,
            topk_ids, x_bf16, gu_metas, dn_metas, plan, B);
      }
      if (err != cudaSuccess) return -16;
      const int mma_min = trellis::sp72_mma_min();
      if (gu_splits == 72) {
        err = launch_kernel_pdl(
            trellis::trellis_moe_quad_gu_h2_sp72_kernel<false>,
            dim3(total_slots * 72), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
            gu_metas, plan, plan->x_f16, h4_tables, act_bf16, gate_cap, up_cap, mma_min);
      } else {
        err = launch_kernel_pdl(
            trellis::trellis_moe_quad_gu_h2_mrg_kernel,
            dim3(total_slots * gu_splits), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
            gu_metas, plan, plan->x_f16, h4_tables, act_bf16, gu_splits, gate_cap, up_cap);
      }
      if (err != cudaSuccess) return -17;
      if (dn_splits == 72) {
        err = launch_kernel_pdl(
            trellis::trellis_moe_quad_dn_h2_sp72_kernel<false>,
            dim3(total_slots * 72), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
            dn_metas, plan, topk_weights, act_bf16, h4_tables, routed_bf16,
            nullptr, nullptr, dummy_sc, nullptr, nullptr, nullptr, mma_min);
      } else {
        err = launch_kernel_pdl(
            trellis::trellis_moe_quad_dn_h2_mrg_kernel<false>,
            dim3(total_slots * dn_splits), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
            dn_metas, plan, topk_weights, act_bf16, h4_tables, routed_bf16,
            nullptr, nullptr, dummy_sc, nullptr, nullptr, nullptr, dn_splits);
      }
      if (err != cudaSuccess) return -18;
    }
  } else if (B == 1) {
    cudaError_t err = launch_trellis_b1_gu(
        b3_scalar, exact_f32, stream, pdl,
        gu_metas, topk_ids, x_bf16, h4_tables, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32,
        act_bf16, gate_cap, up_cap);
    if (err != cudaSuccess) return -10;
    err = launch_trellis_b1_dn<false>(
        b3_scalar, exact_f32, stream, pdl,
        dn_metas, topk_ids, topk_weights, act_bf16, h4_tables, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32,
        routed_bf16, nullptr, nullptr, dummy_sc, nullptr, nullptr, nullptr);
    if (err != cudaSuccess) return -11;
  } else if (B <= trellis::kLowMMaxTokens) {
    if (!dedup_plan_buf) return -3;
    auto *plan = reinterpret_cast<trellis::TrellisDedupPlan *>(dedup_plan_buf);
    const int total_slots = B * trellis::kTopK;
    const int rg_splits = (B == 2) ? 36 : (B <= 4) ? 24 : (B <= 8) ? 18 : 12;
    const int grid_ctas = total_slots * rg_splits;

    cudaError_t err = launch_kernel_pdl(
        trellis::trellis_build_lowm_pair_plan_kernel, dim3(1), dim3(128), 0, stream, pdl,
        topk_ids, plan, total_slots);
    if (err != cudaSuccess) return -12;
    err = launch_trellis_paired_gu(
        b3_scalar, exact_f32, grid_ctas, rg_splits, stream, pdl,
        gu_metas, plan, x_bf16, h4_tables, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32,
        act_bf16, gate_cap, up_cap);
    if (err != cudaSuccess) return -13;
    err = launch_trellis_paired_dn<false>(
        b3_scalar, exact_f32, grid_ctas, rg_splits, stream, pdl,
        dn_metas, plan, topk_weights, act_bf16, h4_tables, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32,
        routed_bf16, nullptr, nullptr, dummy_sc, nullptr, nullptr, nullptr);
    if (err != cudaSuccess) return -14;
  } else {
    if (!dedup_plan_buf) return -3;
    auto *plan = reinterpret_cast<trellis::TrellisDedupPlan *>(dedup_plan_buf);
    const char *lut = std::getenv("SGLANG_TRELLIS_MMA_LUT_L1");
    const bool l1 = lut && !std::strcmp(lut, "1");
    const char *atomic = std::getenv("SGLANG_TRELLIS_MOE_DN_ATOMIC");
    // Combined output doesn't expose routed. Its [B,8,H] BF16 storage fits
    // [B,H] FP32; act is still live throughout DN and can't be reused here.
    float *acc = nullptr;
    if (combine && B >= 128 && atomic && !std::strcmp(atomic, "1") &&
        reinterpret_cast<uintptr_t>(routed_bf16) % alignof(float4) == 0) {
      acc = reinterpret_cast<float *>(routed_bf16);
      if (cudaMemsetAsync(acc, 0, size_t(B) * trellis::kH * sizeof(float), stream) != cudaSuccess)
        return -23;
    }
    for (int b0 = 0; b0 < B; b0 += trellis::kMaxChunkTokens) {
      const int bc = (B - b0 < trellis::kMaxChunkTokens) ? (B - b0) : trellis::kMaxChunkTokens;
      const int slots_c = bc * trellis::kTopK;
      const int bm = trellis_batch_bm(bc);
      auto launch = bm == 64 ? (l1 ? launch_trellis_batch<64, true> : launch_trellis_batch<64, false>) :
                    bm == 32 ? (l1 ? launch_trellis_batch<32, true> : launch_trellis_batch<32, false>) :
                               (l1 ? launch_trellis_batch<16, true> : launch_trellis_batch<16, false>);
      const size_t slot0 = size_t(b0) * trellis::kTopK;
      const int rc = launch(gu_metas, dn_metas, h4_tables, x_bf16 + size_t(b0) * trellis::kH,
                            topk_ids + slot0, topk_weights + slot0, act_bf16,
                            acc ? nullptr : routed_bf16 + slot0 * trellis::kH, plan, slots_c,
                            gate_cap, up_cap, b3_scalar, acc ? acc + size_t(b0) * trellis::kH : nullptr,
                            stream, pdl);
      if (rc) return rc;
    }
    if (acc) {
      constexpr int threads = trellis::kH / 8;
      return launch_kernel_pdl(trellis::trellis_cast_dn_kernel, dim3(2 * B), dim3(threads),
                               0, stream, pdl, acc, out_bf16) == cudaSuccess ? 0 : -24;
    }
  }

  if (combine != 0) {
    cudaError_t err = launch_kernel_pdl(
        trellis::trellis_combine_topk_kernel,
        dim3(B), dim3(trellis::kH / 8), 0, stream, pdl,
        routed_bf16, out_bf16, B);
    if (err != cudaSuccess) return -30;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// 5B. Fused S=1..8 Decode Trellis MoE (1-Launch Persistent GU->DN+sconv at B=1!)
// ---------------------------------------------------------------------------
int st_trellis_moe_decode_fused_sconv4(
    const trellis::TrellisExpertMeta *gu_metas,
    const trellis::TrellisExpertMeta *dn_metas,
    const trellis::TrellisH4Tables *h4_tables,
    const float *tbl2_f32,
    const float *tbl3_f32,
    const float *tbl4_f32,
    const float *tbl5_f32,
    const uint16_t *x_bf16,
    const int32_t *topk_ids,
    const float *topk_weights,
    uint16_t *act_bf16,
    float *dn_part,
    uint32_t *dn_cnt,
    uint32_t *slot_bar,
    void *dedup_plan_buf,
    const uint16_t *sconv_w_bf16,
    const float *sconv_w_f32,
    int64_t sw0,
    int64_t sw1,
    uint16_t *cache_bf16,
    int64_t sc0,
    int64_t sc1,
    const int64_t *indices,
    const uint8_t *mask,
    const uint8_t *track_mask,
    const int64_t *track_indices,
    float sconv_scale,
    const uint16_t *attention,
    const uint16_t *partial,
    uint16_t *out_res,
    int B,
    float gate_cap,
    float up_cap,
    int exact_f32_tables,
    int b3_scalar_mode,
    int use_pdl,
    void *stream_ptr)
{
  if (!gu_metas || !dn_metas || !h4_tables || !tbl2_f32 || !tbl3_f32 || !tbl4_f32 || !tbl5_f32 ||
      !x_bf16 || !topk_ids || !topk_weights || !act_bf16 || !dn_part || !dn_cnt ||
      (!sconv_w_bf16 && !sconv_w_f32) || !cache_bf16 || !indices || !mask || !attention || !out_res)
    return -1;
  if (B <= 0 || B > trellis::kLowMMaxTokens) return -2;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const bool exact_f32 = (exact_f32_tables != 0);
  const bool b3_scalar = (b3_scalar_mode != 0);
  cudaError_t attr_err = ensure_trellis_smem_attrs();
  if (attr_err != cudaSuccess) return -9;

  const Sconv4DecodeArgs sc{
      sconv_w_bf16, sconv_w_f32, sw0, sw1, cache_bf16, sc0, sc1,
      indices, mask, track_mask, track_indices, sconv_scale};

  const char *legacy_env = std::getenv("SGLANG_TRELLIS_LEGACY_MOE");
  const bool use_quad_h2 =
      (!exact_f32)
      && (dedup_plan_buf != nullptr)
      && (B >= 2 && B <= trellis::kLowMMaxTokens)
      && !(legacy_env && legacy_env[0] == '1');

  if (use_quad_h2) {
    auto *plan = reinterpret_cast<trellis::TrellisDedupPlan *>(dedup_plan_buf);
    const char *fast_env = std::getenv("SGLANG_TRELLIS_FAST_MOE");
    const bool use_fast_moe = (fast_env && fast_env[0] == '1');
    if (use_fast_moe) {
      ensure_verify_b8_smem_attrs();
      cudaError_t err = launch_kernel_pdl(
          verify_moe::trellis_build_quad_h2_bitgrouped_plan_kernel, dim3(1), dim3(256), 0, stream, pdl,
          topk_ids, x_bf16, gu_metas, dn_metas, plan, B);
      if (err != cudaSuccess) return -16;
      const int num_ctas = (caps.sm_count > 0 ? caps.sm_count : 188) * 3;
      err = launch_kernel_pdl(
          verify_moe::trellis_moe_quad_gu_h2_fast_kernel,
          dim3(num_ctas), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
          gu_metas, plan, plan->x_f16, h4_tables, act_bf16, gate_cap, up_cap);
      if (err != cudaSuccess) return -17;
      err = launch_kernel_pdl(
          verify_moe::trellis_moe_quad_dn_h2_fast_kernel<true>,
          dim3(num_ctas), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
          dn_metas, plan, topk_weights, act_bf16, h4_tables, nullptr,
          dn_part, dn_cnt, sc, attention, partial, out_res);
      if (err != cudaSuccess) return -18;
    } else {
      const int total_slots = B * trellis::kTopK;
      int gu_splits = 72;
      int dn_splits = 72;
      if (const char *sp_env = std::getenv("SGLANG_TRELLIS_QUAD_SPLITS")) {
        const int v = std::atoi(sp_env);
        if (v > 0 && (72 % v) == 0) { gu_splits = v; dn_splits = v; }
      }
      if (const char *gu_env = std::getenv("SGLANG_TRELLIS_GU_SPLITS")) {
        const int v = std::atoi(gu_env);
        if (v > 0 && (72 % v) == 0) gu_splits = v;
      }
      if (const char *dn_env = std::getenv("SGLANG_TRELLIS_DN_SPLITS")) {
        const int v = std::atoi(dn_env);
        if (v > 0 && (72 % v) == 0) dn_splits = v;
      }
      cudaError_t err;
      if (B >= 2 && B <= 8 && gu_splits == 72 && dn_splits == 72) {
        err = launch_kernel_pdl(trellis::trellis_build_quad_h2_plan_kernel<true>,
            dim3(trellis::sp72_plan_ctas(B)), dim3(256), 0, stream, pdl, topk_ids, x_bf16, plan, B);
      } else {
        err = launch_kernel_pdl(
            verify_moe::trellis_build_quad_h2_bitgrouped_plan_kernel, dim3(1), dim3(256), 0, stream, pdl,
            topk_ids, x_bf16, gu_metas, dn_metas, plan, B);
      }
      if (err != cudaSuccess) return -16;
      const int mma_min = trellis::sp72_mma_min();
      if (gu_splits == 72) {
        err = launch_kernel_pdl(
            trellis::trellis_moe_quad_gu_h2_sp72_kernel<false>,
            dim3(total_slots * 72), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
            gu_metas, plan, plan->x_f16, h4_tables, act_bf16, gate_cap, up_cap, mma_min);
      } else {
        err = launch_kernel_pdl(
            trellis::trellis_moe_quad_gu_h2_mrg_kernel,
            dim3(total_slots * gu_splits), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
            gu_metas, plan, plan->x_f16, h4_tables, act_bf16, gu_splits, gate_cap, up_cap);
      }
      if (err != cudaSuccess) return -17;
      if (dn_splits == 72) {
        err = launch_kernel_pdl(
            trellis::trellis_moe_quad_dn_h2_sp72_kernel<true>,
            dim3(total_slots * 72), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
            dn_metas, plan, topk_weights, act_bf16, h4_tables, nullptr,
            dn_part, dn_cnt, sc, attention, partial, out_res, mma_min);
      } else {
        err = launch_kernel_pdl(
            trellis::trellis_moe_quad_dn_h2_mrg_kernel<true>,
            dim3(total_slots * dn_splits), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
            dn_metas, plan, topk_weights, act_bf16, h4_tables, nullptr,
            dn_part, dn_cnt, sc, attention, partial, out_res, dn_splits);
      }
      if (err != cudaSuccess) return -18;
    }
    return 0;
  }

  if (B == 1) {
    // 1-Launch persistent bit-weighted co-resident GU->DN+combine+mlp_sconv+residual!
    if (slot_bar != nullptr) {
      int occ = 0;
      if (exact_f32) {
        occ = query_cached_occ_blocks(
            0, trellis::trellis_moe_b1_fused_gu_dn_kernel<false, true>,
            trellis::kLowMThreads, trellis::kLowMDynSmemBytesExactF32);
      } else if (b3_scalar) {
        occ = query_cached_occ_blocks(
            1, trellis::trellis_moe_b1_fused_gu_dn_kernel<true, false>,
            trellis::kLowMThreads, trellis::kLowMDynSmemBytes);
      } else {
        occ = query_cached_occ_blocks(
            2, trellis::trellis_moe_b1_fused_gu_dn_kernel<false, false>,
            trellis::kLowMThreads, trellis::kLowMDynSmemBytes);
      }
      const int max_resident = caps.sm_count * occ;
      constexpr int kFullGrid = trellis::kTopK * (trellis::kH / 32); // 576 exact (1 RG/CTA!)
      const int grid_ctas = (max_resident >= kFullGrid) ? kFullGrid : max_resident;
      if (grid_ctas >= trellis::kTopK) {
        cudaError_t err = launch_trellis_b1_fused_gu_dn(
            b3_scalar, exact_f32, grid_ctas, stream, pdl,
            gu_metas, dn_metas, topk_ids, topk_weights, x_bf16, h4_tables,
            tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32, act_bf16, dn_part, dn_cnt, slot_bar,
            sc, attention, partial, out_res, gate_cap, up_cap);
        return (err == cudaSuccess) ? 0 : -15;
      }
    }
    cudaError_t err = launch_trellis_b1_gu(
        b3_scalar, exact_f32, stream, pdl,
        gu_metas, topk_ids, x_bf16, h4_tables, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32,
        act_bf16, gate_cap, up_cap);
    if (err != cudaSuccess) return -10;
    err = launch_trellis_b1_dn<true>(
        b3_scalar, exact_f32, stream, pdl,
        dn_metas, topk_ids, topk_weights, act_bf16, h4_tables, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32,
        nullptr, dn_part, dn_cnt, sc, attention, partial, out_res);
    if (err != cudaSuccess) return -11;
    return 0;
  }

  if (!dedup_plan_buf) return -3;
  auto *plan = reinterpret_cast<trellis::TrellisDedupPlan *>(dedup_plan_buf);
  const int total_slots = B * trellis::kTopK;
  const int rg_splits = (B == 2) ? 36 : (B <= 4) ? 24 : (B <= 8) ? 18 : 12;
  const int grid_ctas = total_slots * rg_splits;

  cudaError_t err = launch_kernel_pdl(
      trellis::trellis_build_lowm_pair_plan_kernel, dim3(1), dim3(128), 0, stream, pdl,
      topk_ids, plan, total_slots);
  if (err != cudaSuccess) return -12;
  err = launch_trellis_paired_gu(
      b3_scalar, exact_f32, grid_ctas, rg_splits, stream, pdl,
      gu_metas, plan, x_bf16, h4_tables, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32,
      act_bf16, gate_cap, up_cap);
  if (err != cudaSuccess) return -13;
  err = launch_trellis_paired_dn<true>(
      b3_scalar, exact_f32, grid_ctas, rg_splits, stream, pdl,
      dn_metas, plan, topk_weights, act_bf16, h4_tables, tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32,
      nullptr, dn_part, dn_cnt, sc, attention, partial, out_res);
  if (err != cudaSuccess) return -14;
  return 0;
}

size_t st_trellis_dedup_plan_bytes() {
  return sizeof(trellis::TrellisDedupPlan);
}

size_t st_trellis_expert_meta_bytes() {
  return sizeof(trellis::TrellisExpertMeta);
}

// ---------------------------------------------------------------------------
// 6. 1-Launch Fused GROUP=3 Sliding SWA Decode (`prologue+kv_store+attn+combine+gate+sink`)
// ---------------------------------------------------------------------------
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
  if (!projected || !k_sconv_w || !v_sconv_w || !k_sconv_cache || !v_sconv_cache ||
      !sconv_indices || !sconv_mask || !q_scale || !r_scale || !rel_proj_T ||
      !k_cache || !v_cache || !page_table || !seq_lens || !write_locs || !out_bf16)
    return -1;
  if (B <= 0 || page_size <= 0 || num_splits <= 0) return -2;
  if (num_splits > 1 && (!part_o || !part_m || !part_l || !split_cnt)) return -3;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;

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

  cudaError_t err = launch_kernel_pdl(
      swa::swa_decode_fused_gqa3_kernel,
      dim3(B * swa::kSwaHkv, num_splits, 1), dim3(swa::kSwaThreads), 0, stream, pdl, args);
  return (err == cudaSuccess) ? 0 : -10;
}

// Single-request TARGET_VERIFY: B counts tokens, not sequences.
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
  if (!projected || !k_sconv_w || !v_sconv_w || !k_sconv_cache || !v_sconv_cache ||
      !k_window || !v_window || !sconv_indices || !sconv_mask || !q_scale || !r_scale || !rel_proj_T ||
      !k_cache || !v_cache || !page_table || !seq_lens || !write_locs || !out_bf16)
    return -1;
  if (B < 1 || B > swa::kVerifyMaxV || page_size <= 0 || num_splits < 1 || num_splits > 64 ||
      proj_stride < swa::kOffSinks + swa::kSwaHq || proj_stride % 4 || window_size < 0 ||
      window_size >= swa::kSwaRelExtent) return -2;
  if (num_splits > 1 && (!part_o || !part_m || !part_l || !split_cnt)) return -3;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;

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

  cudaError_t err = launch_kernel_pdl(
      swa::swa_verify_fused_gqa3_kernel,
      dim3(swa::kSwaHkv, num_splits, 1), dim3(swa::kSwaThreads), 0, stream, pdl, args);
  return (err == cudaSuccess) ? 0 : -10;
}

// ---------------------------------------------------------------------------
// 7. 1-Launch Fused SM120 Norm/Controller + Router/Top-8 (B=1 decode)
// ---------------------------------------------------------------------------
int st_attn_res_norm_gate_topk_b1(
    const uint16_t *b0,
    const uint16_t *b1,
    const uint16_t *b2,
    const uint16_t *b3,
    int n_stack,
    const uint16_t *partial,
    const uint16_t *addend,
    const float *mlp_q,
    const uint16_t *norm_w,
    const uint16_t *gate_w,
    const float *gate_bias,
    float eps,
    float norm_eps,
    float route_scale,
    uint16_t *out_mlp_input,
    float *gate_logits_scratch,
    uint32_t *gate_cnt,
    float *out_topk_weights,
    int32_t *out_topk_ids,
    int use_pdl,
    void *stream_ptr)
{
  if (!partial || !mlp_q || !norm_w || !gate_w || !out_mlp_input ||
      !gate_logits_scratch || !gate_cnt || !out_topk_weights || !out_topk_ids)
    return -1;
  if (n_stack < 0 || n_stack > 4) return -2;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const norm_ctrl::StackPtr4 sp{{b0, b1, b2, b3}};
  const bool has_add = (addend != nullptr);

  auto go = [&](auto fn) -> int {
    cudaError_t err = launch_kernel_pdl(
        fn, dim3(norm_ctrl::kExperts), dim3(norm_ctrl::kBlock), 0, stream, pdl,
        sp, partial, addend, mlp_q, norm_w, gate_w, gate_bias,
        eps, norm_eps, route_scale,
        out_mlp_input, gate_logits_scratch, gate_cnt, out_topk_weights, out_topk_ids);
    return (err == cudaSuccess) ? 0 : -10;
  };
  if (!has_add) {
    if (n_stack == 0) return go(norm_ctrl::attn_res_norm_gate_topk_b1_kernel<false, 0>);
    if (n_stack == 1) return go(norm_ctrl::attn_res_norm_gate_topk_b1_kernel<false, 1>);
    if (n_stack == 2) return go(norm_ctrl::attn_res_norm_gate_topk_b1_kernel<false, 2>);
    if (n_stack == 3) return go(norm_ctrl::attn_res_norm_gate_topk_b1_kernel<false, 3>);
    return go(norm_ctrl::attn_res_norm_gate_topk_b1_kernel<false, 4>);
  }
  if (n_stack == 0) return go(norm_ctrl::attn_res_norm_gate_topk_b1_kernel<true, 0>);
  if (n_stack == 1) return go(norm_ctrl::attn_res_norm_gate_topk_b1_kernel<true, 1>);
  if (n_stack == 2) return go(norm_ctrl::attn_res_norm_gate_topk_b1_kernel<true, 2>);
  if (n_stack == 3) return go(norm_ctrl::attn_res_norm_gate_topk_b1_kernel<true, 3>);
  return go(norm_ctrl::attn_res_norm_gate_topk_b1_kernel<true, 4>);
}

int st_loop_pre_attn_fused_b1(
    const uint16_t *b0,
    const uint16_t *b1,
    const uint16_t *b2,
    int n_stack,
    const uint16_t *partial,
    const float *attn_q,
    const uint16_t *prev0,
    const uint16_t *prev1,
    const float *cross_q,
    const uint16_t *W_down,
    const uint16_t *W_gain,
    const uint16_t *W_forget,
    const uint16_t *norm_w,
    int is_local,
    float eps,
    float norm_eps,
    float *ctrl_mix_f32,
    float *ctrl_msg_f32,
    uint16_t *ctrl_h_bf16,
    float *ctrl_merged_f32,
    float *ctrl_sq_part,
    uint32_t *ctrl_bar,
    uint16_t *out_bf16,
    int use_pdl,
    void *stream_ptr)
{
  if (!b0 || !partial || !attn_q || !prev0 || !prev1 || !cross_q ||
      !W_down || !W_gain || !W_forget || !norm_w ||
      !ctrl_mix_f32 || !ctrl_msg_f32 || !ctrl_h_bf16 || !ctrl_merged_f32 ||
      !ctrl_sq_part || !ctrl_bar || !out_bf16)
    return -1;
  if (n_stack < 1 || n_stack > 3) return -2;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const int occ = query_cached_occ_blocks(
      3, norm_ctrl::loop_pre_attn_fused_b1_kernel<1>, norm_ctrl::kBlock, 0);
  if (caps.sm_count * occ < 192) return -50; // co-residency guard

  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const norm_ctrl::StackPtr4 sp{{b0, b1, b2, nullptr}};

  auto go = [&](auto fn) -> int {
    cudaError_t err = launch_kernel_pdl(
        fn, dim3(192), dim3(norm_ctrl::kBlock), 0, stream, pdl,
        sp, partial, attn_q, prev0, prev1, cross_q, W_down, W_gain, W_forget, norm_w,
        is_local, eps, norm_eps,
        ctrl_mix_f32, ctrl_msg_f32, ctrl_h_bf16, ctrl_merged_f32, ctrl_sq_part, ctrl_bar, out_bf16);
    return (err == cudaSuccess) ? 0 : -10;
  };
  if (n_stack == 1) return go(norm_ctrl::loop_pre_attn_fused_b1_kernel<1>);
  if (n_stack == 2) return go(norm_ctrl::loop_pre_attn_fused_b1_kernel<2>);
  return go(norm_ctrl::loop_pre_attn_fused_b1_kernel<3>);
}

int st_loop_pre_mlp_gate_topk_fused_b1(
    const uint16_t *b0,
    const uint16_t *b1,
    const uint16_t *b2,
    int n_stack,
    const uint16_t *partial,
    const uint16_t *addend,
    const float *mlp_q,
    const float *mlp_msg_f32,
    const uint16_t *W_down_mlp,
    const uint16_t *W_gain_mlp,
    const uint16_t *W_forget_mlp,
    const uint16_t *norm_w,
    const uint16_t *gate_w,
    const float *gate_bias,
    float eps,
    float norm_eps,
    float route_scale,
    float *ctrl_mix_f32,
    float *ctrl_merged_f32,
    float *ctrl_sq_part,
    uint32_t *mlp_bar,
    float *gate_logits_scratch,
    uint16_t *out_mlp_input,
    float *out_topk_weights,
    int32_t *out_topk_ids,
    int use_pdl,
    void *stream_ptr)
{
  if (!b0 || !partial || !mlp_q || !mlp_msg_f32 ||
      !W_down_mlp || !W_gain_mlp || !W_forget_mlp || !norm_w || !gate_w ||
      !ctrl_mix_f32 || !ctrl_merged_f32 || !ctrl_sq_part || !mlp_bar ||
      !gate_logits_scratch || !out_mlp_input || !out_topk_weights || !out_topk_ids)
    return -1;
  if (n_stack < 1 || n_stack > 3) return -2;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const int occ = query_cached_occ_blocks(
      4, norm_ctrl::loop_pre_mlp_gate_topk_fused_b1_kernel<true, 1>, norm_ctrl::kBlock, 0);
  if (caps.sm_count * occ < 128) return -50; // co-residency guard

  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const norm_ctrl::StackPtr4 sp{{b0, b1, b2, nullptr}};
  const bool has_add = (addend != nullptr);

  auto go = [&](auto fn) -> int {
    cudaError_t err = launch_kernel_pdl(
        fn, dim3(norm_ctrl::kExperts), dim3(norm_ctrl::kBlock), 0, stream, pdl,
        sp, partial, addend, mlp_q, mlp_msg_f32, W_down_mlp, W_gain_mlp, W_forget_mlp, norm_w,
        gate_w, gate_bias, eps, norm_eps, route_scale,
        ctrl_mix_f32, ctrl_merged_f32, ctrl_sq_part, mlp_bar, gate_logits_scratch,
        out_mlp_input, out_topk_weights, out_topk_ids);
    return (err == cudaSuccess) ? 0 : -10;
  };
  if (!has_add) {
    if (n_stack == 1) return go(norm_ctrl::loop_pre_mlp_gate_topk_fused_b1_kernel<false, 1>);
    if (n_stack == 2) return go(norm_ctrl::loop_pre_mlp_gate_topk_fused_b1_kernel<false, 2>);
    return go(norm_ctrl::loop_pre_mlp_gate_topk_fused_b1_kernel<false, 3>);
  }
  if (n_stack == 1) return go(norm_ctrl::loop_pre_mlp_gate_topk_fused_b1_kernel<true, 1>);
  if (n_stack == 2) return go(norm_ctrl::loop_pre_mlp_gate_topk_fused_b1_kernel<true, 2>);
  return go(norm_ctrl::loop_pre_mlp_gate_topk_fused_b1_kernel<true, 3>);
}

// ---------------------------------------------------------------------------
// 8. 1-Launch Fused Global TQ Attention (Dynamic sconv4 + RHT/TQ store + GROUP=3 TQ + combine)
// ---------------------------------------------------------------------------
// Per-layer TARGET_VERIFY. Descriptors live on the host and CUDA copies them
// by value into the launch. Only their tensor pointers survive graph capture.
int st_b5c_wo_verify_sconv4(
    const uint32_t *words, const uint32_t *scales, const uint16_t *x,
    const verify_moe::Sconv4VerifyArgs *sc, uint16_t *out,
    int V, int rg8, int pin, int use_pdl, void *stream_ptr)
{
  if (!words || !scales || !x || !sc || !out || V < 1 || V > verify_moe::kVerifyMaxB) return -1;
  const bool pdl = use_pdl && query_current_device_caps().supports_pdl;
  auto launch = verify_moe::launch_wo_verify_sconv4<8, false>;
  if (!rg8 && V >= 2) {
    const bool parallel = verify_default_on("SGLANG_TRELLIS_WO_PARALLEL");
    // Twelve warps shorten the K loop but change the FP32 reduction tree.
    if (verify_option("SGLANG_TRELLIS_WO_KWARPS", "12"))
      launch = parallel ? verify_moe::launch_wo_verify_sconv4<12, true>
                        : verify_moe::launch_wo_verify_sconv4<12, false>;
    else if (parallel)
      launch = verify_moe::launch_wo_verify_sconv4<8, true>;
    if (verify_default_on("SGLANG_TRELLIS_WO_EVICT")) pin = 0;
  }
  return int(launch(words, scales, x, *sc, out, V, rg8, pin, pdl,
                    reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int st_fused_add_rmsnorm_bf16(uint16_t *x, uint16_t *residual, const uint16_t *weight,
    float eps, int B, int use_pdl, void *stream_ptr)
{
  if (!x || !residual || !weight || B < 1 || B > 16 ||
      ((uintptr_t(x) | uintptr_t(residual) | uintptr_t(weight)) & 15)) return -1;
  const bool pdl = use_pdl && query_current_device_caps().supports_pdl;
  return int(launch_kernel_pdl(b5c::fused_add_rmsnorm_bf16_kernel, dim3(B), dim3(256), 0,
      reinterpret_cast<cudaStream_t>(stream_ptr), pdl, reinterpret_cast<uint4 *>(x),
      reinterpret_cast<uint4 *>(residual), reinterpret_cast<const uint4 *>(weight), eps));
}

int st_gate_topk_and_build_oct_plan(
    const uint16_t *x, const uint16_t *w, const float *bias, float *logits, uint32_t *cnt,
    int32_t *ids, float *weights, float scale, int B, trellis::TrellisDedupPlan *plan,
    int mode, int use_pdl, void *stream_ptr)
{
  if (!x || !w || !logits || !cnt || !ids || !weights || !plan || B < 2 || B > 8 ||
      (mode != 1 && mode != 2)) return -1;
  const auto caps = query_current_device_caps();
  if (caps.cc_major < 8) return -2;
  auto kernel = mode == 2 ? b5c::gate_topk_and_build_oct_plan_kernel<true>
                          : b5c::gate_topk_and_build_oct_plan_kernel<false>;
  return int(launch_kernel_pdl(kernel, dim3(mode == 2 ? 16 : 32), dim3(256), 0,
      reinterpret_cast<cudaStream_t>(stream_ptr), use_pdl && caps.supports_pdl,
      x, w, bias, logits, cnt, ids, weights, scale, B, plan));
}

// Separate ABI so the cooperative entry point keeps its original signature.
int st_verify_ctrl_bottleneck_pdl(
    const uint16_t *cat, const uint16_t *down, const uint16_t *gain, const uint16_t *forget,
    const float *mix, const float *msg, const uint16_t *norm, uint16_t *h, float *fg, uint16_t *out,
    int streams, int tokens, int mix_streams, int norm_streams, float eps,
    int mode, int use_pdl, void *stream_ptr) {
  using namespace verify_nc;
  if (!cat || !down || !gain || !forget || !mix || !msg || !norm || !h || !fg || !out ||
      (streams != 1 && streams != 3) || tokens < 2 || tokens > kMaxB ||
      (mix_streams != 1 && mix_streams != streams) || (norm_streams != 1 && norm_streams != streams) ||
      (mode != 2 && mode != 3)) return -1;
  const auto caps = query_current_device_caps();
  if (caps.cc_major < 8) return -2;
  const bool pdl = use_pdl && caps.supports_pdl;
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  Bottleneck a{cat, down, gain, forget, mix, msg, norm, h, fg, out, tokens, mix_streams, norm_streams, eps};
  auto down_kernel = mode == 2 ? verify_ctrl_down_pdl_kernel<4> : verify_ctrl_down_pdl_kernel<2>;
  const int tiles = kRank / (mode == 2 ? 4 : 2);
  auto err = launch_kernel_pdl(down_kernel, dim3(tiles, streams), dim3(kBlock), 0, stream, pdl, a);
  if (err != cudaSuccess) return int(err);
  return int(launch_kernel_pdl(verify_ctrl_up_merge_rmsnorm_pdl_kernel,
      dim3(kBottleneckTiles, streams), dim3(kBlock), 0, stream, pdl, a));
}

// Return -2 before launching if this device cannot schedule the grid.
int st_verify_ctrl_bottleneck(
    const uint16_t *cat, const uint16_t *down, const uint16_t *gain, const uint16_t *forget,
    const float *mix, const float *msg, const uint16_t *norm, uint16_t *h, float *fg, uint16_t *out,
    int streams, int tokens, int mix_streams, int norm_streams, float eps, void *stream_ptr) {
  using namespace verify_nc;
  if (!cat || !down || !gain || !forget || !mix || !msg || !norm || !h || !fg || !out ||
      (streams != 1 && streams != 3) || tokens < 2 || tokens > kMaxB ||
      (mix_streams != 1 && mix_streams != streams) || (norm_streams != 1 && norm_streams != streams))
    return -1;
  int dev, coop, active;
  auto err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return int(err);
  err = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
  if (err != cudaSuccess) return int(err);
  const auto caps = query_current_device_caps();
  if (!coop || caps.cc_major != 12) return -2;
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, verify_ctrl_bottleneck_kernel, kBlock, 0);
  if (err != cudaSuccess) return int(err);
  if (caps.sm_count * active < streams * kBottleneckTiles) return -2;
  Bottleneck a{cat, down, gain, forget, mix, msg, norm, h, fg, out, tokens, mix_streams, norm_streams, eps};
  void *args[] = {&a};
  return int(cudaLaunchCooperativeKernel(verify_ctrl_bottleneck_kernel, dim3(kBottleneckTiles, streams),
      dim3(kBlock), args, 0, reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int st_trellis_moe_verify_fused_sconv4(
    const trellis::TrellisExpertMeta *gu_metas, const trellis::TrellisExpertMeta *dn_metas,
    const trellis::TrellisH4Tables *h4, const uint16_t *x, const int32_t *ids, const float *weights,
    trellis::TrellisDedupPlan *plan, uint16_t *act, uint16_t *dn_part, uint32_t *dn_cnt,
    const verify_moe::Sconv4VerifyArgs *sc, const uint16_t *attention, const uint16_t *partial,
    uint16_t *out, int V, float gate_cap, float up_cap, int plan_ready, int use_pdl, void *stream_ptr)
{
  if (!gu_metas || !dn_metas || !h4 || !x || !ids || !weights || !plan || !act || !dn_part ||
      !dn_cnt || !sc || !attention || !out || V < 1 || V > verify_moe::kVerifyMaxB) return -1;
  const bool pdl = use_pdl && query_current_device_caps().supports_pdl;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const dim3 grid(V * trellis::kTopK * (trellis::kH / 32)), block(trellis::kB1Threads);
  cudaError_t err = cudaSuccess;
  if (plan_ready) {
    if (V < 2 || V > 8) return -2;
  } else if (V >= 2 && V <= 8) {
    err = launch_kernel_pdl(trellis::trellis_build_quad_h2_plan_kernel<true>,
        dim3(trellis::sp72_plan_ctas(V)), dim3(256), 0, stream, pdl, ids, x, plan, V);
  } else {
    err = launch_kernel_pdl(
        verify_moe::trellis_build_quad_h2_bitgrouped_plan_kernel, dim3(1), dim3(256), 0, stream, pdl,
        ids, x, gu_metas, dn_metas, plan, V);
  }
  if (err != cudaSuccess) return int(err);
  const int mma_min = trellis::sp72_mma_min();
  // Bit 0: span GU. Bit 1: span DN. Freeze the selection at graph capture.
  const char *s = std::getenv("SGLANG_TRELLIS_SP72_SPAN");
  int span = s && s[0] >= '1' && s[0] <= '3' && !s[1] && V >= 2 ? s[0] - '0' : 0;
  int blocks = 0;
  if (span) {
    const auto caps = query_current_device_caps();
    blocks = caps.sm_count * verify_moe::kPersistentCtasPerSm;
    if (caps.cc_major < 8 || blocks <= 0) span = 0;
  }
  // Verify-only bit mask: GU lookahead, DN lookahead, parallel DN tail (default 7).
  const char *p = std::getenv("SGLANG_TRELLIS_SP72_PIPE");
  const char *d = std::getenv("SGLANG_TRELLIS_SP72_DECODE");
  int decode = d && *d >= '1' && *d <= '4' && !d[1] ? *d - '0' : 0;
  if (!p) p = "7";
  const int pipe = !span && V >= 2 && p && *p >= '1' && *p <= '7' && !p[1] &&
      query_current_device_caps().cc_major >= 8 ? *p - '0' : 0;
  // New geometry is an A/B against PIPE=7 only (also excludes SPAN and SM75).
  const bool six = pipe == 7 && verify_option("SGLANG_TRELLIS_SP72_WARPS", "6");
  const int count = six || pipe != 7 ? 1 :
      verify_option("SGLANG_TRELLIS_SP72_SEQ_RG", "2") ? 2 :
      verify_option("SGLANG_TRELLIS_SP72_SEQ_RG", "4") ? 4 : 1;
  if (six || pipe != 7) decode = 0;
  const auto kernels = sp72_select(decode);
  err = sp72_decode_attrs(kernels, decode);
  if (err != cudaSuccess) return int(err);
  const int seq_bytes = trellis::sp72_lut_bytes(decode);
  const int rg_bytes = seq_bytes + (decode ? trellis::kSp72TileBytes : 0);
  const bool seq = six || count > 1;
  const dim3 seq_grid(verify_moe::kQuadRgs / count, V * trellis::kTopK);
  const dim3 seq_block(six ? 6 * 32 : trellis::kB1Threads);
  if (seq && !verify_option("SGLANG_TRELLIS_SP72_SEQ_ONLY", "dn")) {
    err = launch_kernel_pdl(
        six ? verify_moe::sp72_seq_verify_kernel<true, 6> : kernels.seq_gu,
        seq_grid, seq_block, seq_bytes, stream, pdl, gu_metas, plan,
        plan->x_f16, h4, mma_min, act, gate_cap, up_cap, weights, dn_cnt, *sc, attention,
        partial, out, V, count);
  } else if (span & 1) {
    err = launch_kernel_pdl(
        verify_moe::sp72_span_verify_kernel<true>, dim3(blocks), block,
        trellis::kLowMDynSmemBytes, stream, pdl, gu_metas, plan, plan->x_f16, h4,
        mma_min, act, gate_cap, up_cap, weights, dn_cnt, *sc, attention, partial, out, V);
  } else {
    err = launch_kernel_pdl(
        (pipe & 1) ? kernels.gu : trellis::trellis_moe_quad_gu_h2_sp72_kernel<false>,
        grid, block, rg_bytes, stream, pdl,
        gu_metas, plan, plan->x_f16, h4, act, gate_cap, up_cap, mma_min);
  }
  if (err != cudaSuccess) return int(err);
  if (seq && !verify_option("SGLANG_TRELLIS_SP72_SEQ_ONLY", "gu"))
    return int(launch_kernel_pdl(
        six ? verify_moe::sp72_seq_verify_kernel<false, 6> : kernels.seq_dn,
        seq_grid, seq_block, seq_bytes, stream, pdl, dn_metas, plan,
        act, h4, mma_min, dn_part, gate_cap, up_cap, weights, dn_cnt, *sc, attention,
        partial, out, V, count));
  if (span & 2)
    return int(launch_kernel_pdl(
        verify_moe::sp72_span_verify_kernel<false>, dim3(blocks), block,
        trellis::kLowMDynSmemBytes, stream, pdl, dn_metas, plan, act, h4,
        mma_min, dn_part, gate_cap, up_cap, weights, dn_cnt, *sc, attention, partial, out, V));
  const auto dn = (pipe & 2)
      ? ((pipe & 4) ? kernels.dn
                    : verify_moe::trellis_moe_quad_dn_h2_sp72_verify_sconv4_kernel<true, false>)
      : ((pipe & 4) ? verify_moe::trellis_moe_quad_dn_h2_sp72_verify_sconv4_kernel<false, true>
                    : verify_moe::trellis_moe_quad_dn_h2_sp72_verify_sconv4_kernel<false, false>);
  return int(launch_kernel_pdl(dn,
      grid, block, rg_bytes, stream, pdl,
      dn_metas, plan, weights, act, h4, dn_part, dn_cnt, *sc, attention, partial, out, V, mma_min));
}

int st_tq_verify_fused_gqa3(const tq_verify::TqVerifyArgs *args, int use_pdl, void *stream_ptr)
{
  if (!args || args->V < 1 || args->V > verify_moe::kVerifyMaxB || args->proj_stride < 8600 ||
      args->num_splits < 1 || args->num_splits > 64) return -1;
  const bool pdl = use_pdl && query_current_device_caps().supports_pdl;
  return int(launch_kernel_pdl(
      tq_verify::tq_verify_fused_gqa3_kernel, dim3(tq_verify::kTqVerifyHkv, args->num_splits),
      dim3(tq_verify::kTqVerifyThreads), 0, reinterpret_cast<cudaStream_t>(stream_ptr), pdl, *args));
}

int st_tq_decode_fused_gqa3(
    const uint16_t *projected,
    int proj_stride,
    const uint16_t *src_k,
    const uint16_t *src_v,
    const uint16_t *k_wproj,
    const uint16_t *v_wproj,
    const void *k_static_w,
    const void *v_static_w,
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
    const int32_t *req_to_token,
    int req_stride,
    const int32_t *req_idx,
    const int64_t *positions,
    const int32_t *seq_lens,
    const int64_t *out_cache_loc,
    float softmax_scale,
    float qk_threshold,
    float rel_threshold,
    float clip_eps,
    float norm_eps,
    float tau_floor_rcp,
    float tau_alpha,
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
  if (!projected || !src_k || !src_v || !k_wproj || !v_wproj ||
      !k_static_w || !v_static_w || !k_sconv_cache || !v_sconv_cache ||
      !sconv_indices || !sconv_mask || !q_scale || !r_scale || !rel_proj_T ||
      !signs || !tq_words || !tq_scales || !req_to_token || !req_idx ||
      !positions || !seq_lens || !out_cache_loc || !out_bf16)
    return -1;
  if (B <= 0 || num_splits <= 0 || proj_stride < 8600) return -2;
  if (num_splits > 1 && (!part_o || !part_m || !part_l || !split_cnt)) return -3;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const tq_fused::TqDecodeFusedArgs args{
      projected, proj_stride, src_k, src_v, k_wproj, v_wproj,
      k_static_w, v_static_w, sw0, sw1, w_is_f32,
      k_sconv_cache, v_sconv_cache, sc0, sc1,
      sconv_indices, sconv_mask, track_mask, track_indices,
      q_scale, r_scale, scale_is_f32, rel_proj_T, signs,
      tq_words, tq_scales, loc_to_pk, pk_bitmap, pk_hint, pk_k_rot, pk_v_rot,
      pk_cap, manage_pk, req_to_token, req_stride, req_idx, positions, seq_lens, out_cache_loc,
      softmax_scale, qk_threshold, rel_threshold, clip_eps, norm_eps, tau_floor_rcp, tau_alpha,
      part_o, part_m, part_l, split_cnt, out_bf16, B, num_splits};

  cudaError_t err = launch_kernel_pdl(
      tq_fused::tq_decode_fused_gqa3_kernel,
      dim3(B * tq_fused::kTqHkv, num_splits, 1), dim3(tq_fused::kTqStandaloneThreads),
      0, stream, pdl, args);
  return (err == cudaSuccess) ? 0 : -10;
}

// ---------------------------------------------------------------------------
// 9. 100%-Ours SM120 Provider Runtime for B=1 Decode (`V2-Split2` & `V2-Mega`)
// ---------------------------------------------------------------------------
void st_mega_b1_desc_sizes(
    size_t *out_model_bytes,
    size_t *out_visit_bytes,
    size_t *out_args_bytes)
{
  if (out_model_bytes) *out_model_bytes = sizeof(mega::DecodeB1ModelDesc);
  if (out_visit_bytes) *out_visit_bytes = sizeof(mega::VisitDescB1);
  if (out_args_bytes)  *out_args_bytes  = sizeof(mega::DecodeB1RuntimeArgs);
}

int st_mega_b1_upload_model_desc(const void *host_model_desc, void *stream_ptr)
{
  if (!host_model_desc) return -1;
  if (ensure_trellis_smem_attrs() != cudaSuccess) return -3;
  int dev = 0;
  cudaGetDevice(&dev);
  const int slot = (dev >= 0 && dev < 16) ? dev : 0;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  {
    std::lock_guard<std::mutex> lock(g_host_mega_model_mu);
    memcpy(&g_host_mega_model[slot], host_model_desc, sizeof(mega::DecodeB1ModelDesc));
  }
  cudaError_t err = cudaMemcpyToSymbolAsync(
      mega::c_mega_model, &g_host_mega_model[slot], sizeof(mega::DecodeB1ModelDesc),
      0, cudaMemcpyHostToDevice, stream);
  if (err != cudaSuccess) return -10;
  g_host_mega_model_ready[slot].store(1, std::memory_order_release);
  return 0;
}

// Executes the ENTIRE 48-visit Inkling-2-Mini B=1 decode (`embed + embed_norm -> 48 visits
// -> final_attn_res_norm -> out_hidden[1, 2304]`) with ZERO SGLang compute modules!
//   mode == 0: `V2-Split2` (0 B stack / 0 spills, 97 PDL launches + lm_head = 98 launches/tok)
//   mode == 1: `V2-Mega`   (1 persistent 564-CTA launch + lm_head = 2 launches/tok)
int st_mega_b1_decode_step(
    const void *host_runtime_args,
    int mode,
    int b3_scalar,
    int exact_f32,
    int use_pdl,
    void *stream_ptr)
{
  if (!host_runtime_args) return -1;
  if (ensure_trellis_smem_attrs() != cudaSuccess) return -3;
  int dev = 0;
  cudaGetDevice(&dev);
  const int slot = (dev >= 0 && dev < 16) ? dev : 0;
  if (g_host_mega_model_ready[slot].load(std::memory_order_acquire) == 0) return -4;

  mega::DecodeB1RuntimeArgs ra{};
  memcpy(&ra, host_runtime_args, sizeof(mega::DecodeB1RuntimeArgs));
  const mega::DecodeB1ModelDesc &gm = g_host_mega_model[slot];
  if (gm.num_visits <= 0 || gm.num_visits > mega::kMegaVisits) return -2;

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const bool b3s = (b3_scalar != 0);
  const bool exf = (exact_f32 != 0);

  if (mode == 1) {
    // V2-Mega: 1 persistent co-resident launch across all 48 visits (16 KiB dyn SMEM -> 3 CTAs/SM = 564 CTAs!).
    const size_t mega_smem = exf ? trellis::kLowMDynSmemBytesExactF32 : trellis::kLowMDynSmemBytes;
    int occ = 0;
    if (exf) {
      occ = query_cached_occ_blocks(
          10, mega::inkling2_b1_decode_megakernel<false, true>, mega::kMegaThreads, mega_smem);
    } else if (b3s) {
      occ = query_cached_occ_blocks(
          11, mega::inkling2_b1_decode_megakernel<true, false>, mega::kMegaThreads, mega_smem);
    } else {
      occ = query_cached_occ_blocks(
          12, mega::inkling2_b1_decode_megakernel<false, false>, mega::kMegaThreads, mega_smem);
    }
    const int max_co = caps.sm_count * occ;
    if (max_co < mega::kKvqrCtas) return -50; // co-residency guard
    constexpr int kFullMoE = trellis::kTopK * (trellis::kH / 32); // 576
    const int grid_ctas = (max_co >= kFullMoE) ? kFullMoE : max_co;
    if (int(ra.swa_splits) * swa::kSwaHkv > grid_ctas)
      ra.swa_splits = uint8_t(grid_ctas / swa::kSwaHkv);
    if (int(ra.tq_splits) * tq_fused::kTqHkv > grid_ctas)
      ra.tq_splits = uint8_t(grid_ctas / tq_fused::kTqHkv);

    cudaError_t err;
    if (exf) {
      err = launch_kernel_pdl(
          mega::inkling2_b1_decode_megakernel<false, true>,
          dim3(grid_ctas), dim3(mega::kMegaThreads), mega_smem, stream, pdl, ra);
    } else if (b3s) {
      err = launch_kernel_pdl(
          mega::inkling2_b1_decode_megakernel<true, false>,
          dim3(grid_ctas), dim3(mega::kMegaThreads), mega_smem, stream, pdl, ra);
    } else {
      err = launch_kernel_pdl(
          mega::inkling2_b1_decode_megakernel<false, false>,
          dim3(grid_ctas), dim3(mega::kMegaThreads), mega_smem, stream, pdl, ra);
    }
    return (err == cudaSuccess) ? 0 : -10;
  }

  // V2-Split2 (mode == 0 persistent MoE, mode == 2 separate 576-CTA GU->DN MoE):
  // Separate attention residency (564 CTAs) from MoE residency (576 CTAs at 4 CTAs/SM!).
  const int occ_loc = query_cached_occ_blocks(
      7, mega::inkling2_b1_local_visit_attn_to_router_kernel, mega::kMegaThreads, 12288);
  const int occ_glb = query_cached_occ_blocks(
      8, mega::inkling2_b1_global_visit_attn_to_router_kernel, mega::kMegaThreads, 16384);
  const int attn_occ = (occ_loc < occ_glb) ? occ_loc : occ_glb;
  const int attn_max_co = caps.sm_count * attn_occ;
  if (attn_max_co < mega::kKvqrCtas) return -50;
  const int grid_ctas = (attn_max_co < 564) ? attn_max_co : 564;

  const bool use_sep_moe = (mode == 2);
  int moe_ctas = 576;
  if (!use_sep_moe) {
    int occ_moe = 0;
    if (exf) {
      occ_moe = query_cached_occ_blocks(
          0, trellis::trellis_moe_b1_fused_gu_dn_kernel<false, true>,
          trellis::kLowMThreads, trellis::kLowMDynSmemBytesExactF32);
    } else if (b3s) {
      occ_moe = query_cached_occ_blocks(
          1, trellis::trellis_moe_b1_fused_gu_dn_kernel<true, false>,
          trellis::kLowMThreads, trellis::kLowMDynSmemBytes);
    } else {
      occ_moe = query_cached_occ_blocks(
          2, trellis::trellis_moe_b1_fused_gu_dn_kernel<false, false>,
          trellis::kLowMThreads, trellis::kLowMDynSmemBytes);
    }
    const int moe_max_co = caps.sm_count * occ_moe;
    if (moe_max_co < trellis::kTopK) return -50;
    moe_ctas = (moe_max_co >= 576) ? 576 : moe_max_co;
  }
  if (int(ra.swa_splits) * swa::kSwaHkv > grid_ctas)
    ra.swa_splits = uint8_t(grid_ctas / swa::kSwaHkv);
  if (int(ra.tq_splits) * tq_fused::kTqHkv > grid_ctas)
    ra.tq_splits = uint8_t(grid_ctas / tq_fused::kTqHkv);

  for (int v = 0; v < gm.num_visits; ++v) {
    const mega::VisitDescB1 &vd = gm.visits[v];
    const int run_embed = (v == 0) ? 1 : 0;
    cudaError_t err;
    if (vd.is_local) {
      err = launch_kernel_pdl(
          mega::inkling2_b1_local_visit_attn_to_router_kernel,
          dim3(grid_ctas), dim3(mega::kMegaThreads), 12288, stream, pdl,
          ra, v, run_embed);
    } else {
      tq_fused::TqDecodeFusedArgs ta{};
      ta.projected = ra.projected;
      ta.proj_stride = mega::kKvqrTotalRows;
      ta.src_k = ra.x_qkv + 1 * mega::kMegaD;
      ta.src_v = ra.x_qkv + 2 * mega::kMegaD;
      ta.k_wproj = vd.k_wproj;
      ta.v_wproj = vd.v_wproj;
      ta.k_static_w = vd.k_sconv_w;
      ta.v_static_w = vd.v_sconv_w;
      ta.sw0 = vd.kv_sw0;
      ta.sw1 = vd.kv_sw1;
      ta.w_is_f32 = int(vd.kv_sconv_w_f32);
      ta.k_sconv_cache = vd.k_sconv_cache;
      ta.v_sconv_cache = vd.v_sconv_cache;
      ta.sc0 = vd.kv_sc0;
      ta.sc1 = vd.kv_sc1;
      ta.sconv_indices = ra.sconv_indices;
      ta.sconv_mask = ra.sconv_mask;
      ta.track_mask = ra.track_mask;
      ta.track_indices = ra.track_indices;
      ta.q_scale = vd.q_scale;
      ta.r_scale = vd.r_scale;
      ta.scale_is_f32 = int(vd.qr_scale_f32);
      ta.rel_proj_T = vd.rel_proj_T;
      ta.signs = vd.tq_signs;
      ta.tq_words = vd.tq_words;
      ta.tq_scales = vd.tq_scales;
      ta.loc_to_pk = gm.loc_to_pk;
      ta.pk_bitmap = gm.pk_bitmap;
      ta.pk_hint = gm.pk_hint;
      ta.pk_k_rot = vd.pk_k_rot;
      ta.pk_v_rot = vd.pk_v_rot;
      ta.pk_cap = gm.pk_cap;
      ta.manage_pk = int(vd.manage_pk);
      ta.req_to_token = ra.tq_req_to_token;
      ta.req_stride = ra.tq_req_stride;
      ta.req_idx = ra.tq_req_idx;
      ta.positions = ra.positions;
      ta.seq_lens = ra.seq_lens;
      ta.out_cache_loc = ra.tq_out_cache_loc;
      ta.softmax_scale = gm.softmax_scale;
      ta.qk_threshold = gm.qk_threshold;
      ta.rel_threshold = gm.rel_threshold;
      ta.clip_eps = gm.clip_eps;
      ta.norm_eps = gm.v_norm_eps;
      ta.tau_floor_rcp = gm.tau_floor_rcp;
      ta.tau_alpha = gm.tau_alpha;
      ta.part_o = ra.attn_part_o;
      ta.part_m = ra.attn_part_m;
      ta.part_l = ra.attn_part_l;
      ta.split_cnt = ra.attn_split_cnt;
      ta.out_bf16 = ra.attn_out;
      ta.B = 1;
      ta.num_splits = int(ra.tq_splits);

      err = launch_kernel_pdl(
          mega::inkling2_b1_global_visit_attn_to_router_kernel,
          dim3(grid_ctas), dim3(mega::kMegaThreads), 16384, stream, pdl,
          ra, ta, v, run_embed);
    }
    if (err != cudaSuccess) return -20;

    Sconv4DecodeArgs msc{};
    msc.weight_bf16 = vd.mlp_sconv_w_f32 ? nullptr : static_cast<const uint16_t *>(vd.mlp_sconv_w);
    msc.weight_f32  = vd.mlp_sconv_w_f32 ? static_cast<const float *>(vd.mlp_sconv_w) : nullptr;
    msc.sw0 = vd.mlp_sw0; msc.sw1 = vd.mlp_sw1;
    msc.cache_bf16 = vd.mlp_sconv_cache;
    msc.sc0 = vd.mlp_sc0; msc.sc1 = vd.mlp_sc1;
    msc.indices = ra.sconv_indices;
    msc.mask = ra.sconv_mask;
    msc.track_mask = ra.track_mask;
    msc.track_indices = ra.track_indices;
    msc.scale = gm.sconv_scale;
    const uint16_t *part_p = vd.mlp_is_boundary
        ? nullptr
        : (ra.h_slots + size_t(vd.attn_partial_idx) * mega::kMegaD);
    uint16_t *out_p = ra.h_slots + size_t(vd.out_partial_idx) * mega::kMegaD;

    if (use_sep_moe) {
      err = launch_trellis_b1_gu(
          b3s, exf, stream, pdl,
          vd.gu_metas, ra.topk_ids, ra.mlp_in,
          gm.h4_tables, gm.tbl2_f32, gm.tbl3_f32, gm.tbl4_f32, gm.tbl5_f32,
          ra.moe_act, vd.gate_cap, vd.up_cap);
      if (err != cudaSuccess) return -21;
      err = launch_trellis_b1_dn<true>(
          b3s, exf, stream, pdl,
          vd.dn_metas, ra.topk_ids, ra.topk_weights, ra.moe_act,
          gm.h4_tables, gm.tbl2_f32, gm.tbl3_f32, gm.tbl4_f32, gm.tbl5_f32,
          nullptr, ra.moe_dn_part, ra.moe_dn_cnt,
          msc, ra.attention, part_p, out_p);
      if (err != cudaSuccess) return -21;
    } else {
      err = launch_trellis_b1_fused_gu_dn(
          b3s, exf, moe_ctas, stream, pdl,
          vd.gu_metas, vd.dn_metas, ra.topk_ids, ra.topk_weights, ra.mlp_in,
          gm.h4_tables, gm.tbl2_f32, gm.tbl3_f32, gm.tbl4_f32, gm.tbl5_f32,
          ra.moe_act, ra.moe_dn_part, ra.moe_dn_cnt, ra.moe_slot_bar,
          msc, ra.attention, part_p, out_p, vd.gate_cap, vd.up_cap);
      if (err != cudaSuccess) return -21;
    }
  }

  cudaError_t err = launch_kernel_pdl(
      mega::inkling2_b1_final_norm_kernel,
      dim3(1), dim3(mega::kMegaThreads), 0, stream, pdl, ra);
  return (err == cudaSuccess) ? 0 : -22;
}

// ---------------------------------------------------------------------------
// 9. Group-32 INT4 Draft GEMV + Fused K=256 Markov Head Argmax
// ---------------------------------------------------------------------------
int st_draft_w4_pack_bf16(
    const uint16_t *w_bf16,
    uint32_t *q_words,
    uint16_t *scales_f16,
    int rows,
    int cols,
    void *stream_ptr)
{
  if (!w_bf16 || !q_words || !scales_f16 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -1;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const int total_groups = rows * (cols >> 5);
  const int warps_per_cta = 8;
  const int grid = (total_groups + warps_per_cta - 1) / warps_per_cta;
  draft_w4::draft_w4_pack_bf16_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
      w_bf16, q_words, scales_f16, rows, cols);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
}

int st_draft_w4_lowm(
    const uint32_t *q_words,
    const uint16_t *scales_f16,
    const uint16_t *x_bf16,
    const uint16_t *bias_bf16,
    uint16_t *out_bf16,
    int B,
    int rows,
    int cols,
    int use_pdl,
    void *stream_ptr)
{
  if (!q_words || !scales_f16 || !x_bf16 || !out_bf16) return -1;
  if (B <= 0 || B > 8 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -2;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const dim3 grid((rows + 3) / 4, 1, 1);
  const dim3 block(128);
  const bool has_bias = (bias_bf16 != nullptr);
  cudaError_t err;
  if (B == 1) {
    err = has_bias
        ? launch_kernel_pdl(draft_w4::draft_w4_lowm_kernel<1, true>, grid, block, 0, stream, pdl,
                            q_words, scales_f16, x_bf16, bias_bf16, out_bf16, B, rows, cols)
        : launch_kernel_pdl(draft_w4::draft_w4_lowm_kernel<1, false>, grid, block, 0, stream, pdl,
                            q_words, scales_f16, x_bf16, bias_bf16, out_bf16, B, rows, cols);
  } else if (B <= 4) {
    err = has_bias
        ? launch_kernel_pdl(draft_w4::draft_w4_lowm_kernel<4, true>, grid, block, 0, stream, pdl,
                            q_words, scales_f16, x_bf16, bias_bf16, out_bf16, B, rows, cols)
        : launch_kernel_pdl(draft_w4::draft_w4_lowm_kernel<4, false>, grid, block, 0, stream, pdl,
                            q_words, scales_f16, x_bf16, bias_bf16, out_bf16, B, rows, cols);
  } else {
    err = has_bias
        ? launch_kernel_pdl(draft_w4::draft_w4_lowm_kernel<8, true>, grid, block, 0, stream, pdl,
                            q_words, scales_f16, x_bf16, bias_bf16, out_bf16, B, rows, cols)
        : launch_kernel_pdl(draft_w4::draft_w4_lowm_kernel<8, false>, grid, block, 0, stream, pdl,
                            q_words, scales_f16, x_bf16, bias_bf16, out_bf16, B, rows, cols);
  }
  return (err == cudaSuccess) ? 0 : -10;
}

int st_draft_w4_markov_k256(
    const uint32_t *q_words,
    const uint16_t *scales_f16,
    const uint16_t *latent_bf16,
    const uint16_t *bias_bf16,
    const uint16_t *base_bf16,
    uint16_t *out_bf16,
    int B,
    int rows,
    int base_stride,
    int use_pdl,
    void *stream_ptr)
{
  if (!q_words || !scales_f16 || !latent_bf16 || !out_bf16 || B <= 0 || rows <= 0) return -1;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  if (B >= 8) {
    const char *hmma = std::getenv("SGLANG_TRELLIS_MARKOV_HMMA");
    if (!hmma || std::strcmp(hmma, "0") != 0) {
      cudaError_t err = launch_kernel_pdl(
          draft_engine::draft_w4_markov_hmma_kernel, dim3((rows + 63) / 64, (B + 31) / 32),
          dim3(128), 0, stream, pdl, q_words, scales_f16, latent_bf16, bias_bf16,
          base_bf16, out_bf16, B, rows, base_stride);
      return err == cudaSuccess ? 0 : -10;
    }
  }
  const dim3 grid((rows + 31) / 32, B, 1);
  const dim3 block(256);
  cudaError_t err = (base_bf16 != nullptr)
      ? launch_kernel_pdl(draft_w4::draft_w4_markov_k256_kernel<true>, grid, block, 0, stream, pdl,
                          q_words, scales_f16, latent_bf16, bias_bf16, base_bf16, out_bf16, rows, base_stride)
      : launch_kernel_pdl(draft_w4::draft_w4_markov_k256_kernel<false>, grid, block, 0, stream, pdl,
                          q_words, scales_f16, latent_bf16, bias_bf16, base_bf16, out_bf16, rows, base_stride);
  return (err == cudaSuccess) ? 0 : -10;
}

int st_draft_w4_markov_k256_argmax(
    const uint32_t *q_words,
    const uint16_t *scales_f16,
    const uint16_t *latent_bf16,
    const uint16_t *bias_bf16,
    const uint16_t *base_bf16,
    float *part_val,
    int32_t *part_idx,
    int64_t *out_tokens,
    int B,
    int vocab_limit,
    int base_stride,
    int use_pdl,
    void *stream_ptr)
{
  if (!q_words || !scales_f16 || !latent_bf16 || !base_bf16 || !part_val || !part_idx || !out_tokens) return -1;
  if (B <= 0 || vocab_limit <= 0) return -2;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  const int num_parts = (vocab_limit + 127) / 128;
  cudaError_t err = launch_kernel_pdl(
      draft_w4::draft_w4_markov_k256_argmax_stage1_kernel,
      dim3(num_parts, B, 1), dim3(256), 0, stream, pdl,
      q_words, scales_f16, latent_bf16, bias_bf16, base_bf16,
      part_val, part_idx, vocab_limit, base_stride);
  if (err != cudaSuccess) return -10;
  err = launch_kernel_pdl(
      draft_w4::draft_w4_argmax_stage2_kernel,
      dim3(B, 1, 1), dim3(256), 0, stream, pdl,
      part_val, part_idx, out_tokens, num_parts);
  return (err == cudaSuccess) ? 0 : -11;
}

// ---------------------------------------------------------------------------
// 10. Tensor-Core HMMA Draft Engine (`draft_engine_w4.cuh`) C ABI
// ---------------------------------------------------------------------------
int st_draft_w4_pack_bf16_hmma(
    const uint16_t *w_bf16,
    uint32_t *out_words,
    uint32_t *out_scales,
    int rows,
    int cols,
    float scale_mul,
    void *stream_ptr)
{
  if (!w_bf16 || !out_words || !out_scales || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -1;
  cudaError_t err = draft_engine::launch_draft_w4_pack_bf16_hmma(
      w_bf16, out_words, out_scales, rows, cols, scale_mul, reinterpret_cast<cudaStream_t>(stream_ptr));
  return (err == cudaSuccess) ? 0 : -10;
}

int st_draft_w3_pack_bf16_hmma(
    const uint16_t *w_bf16,
    uint32_t *out_words,
    uint32_t *out_scales,
    int rows,
    int cols,
    float clip_ratio,
    float scale_mul,
    void *stream_ptr)
{
  if (!w_bf16 || !out_words || !out_scales || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -1;
  cudaError_t err = draft_engine::launch_draft_w3_pack_bf16_hmma(
      w_bf16, out_words, out_scales, rows, cols, clip_ratio, scale_mul, reinterpret_cast<cudaStream_t>(stream_ptr));
  return (err == cudaSuccess) ? 0 : -10;
}

int st_draft_pack_from_b5c_hmma(
    const uint32_t *b5c_words,
    const uint32_t *b5c_scales,
    uint32_t *out_words,
    uint32_t *out_scales,
    int rows,
    int cols,
    int is_w3,
    float clip_ratio,
    float scale_mul,
    void *stream_ptr)
{
  if (!b5c_words || !b5c_scales || !out_words || !out_scales || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -1;
  cudaError_t err = draft_engine::launch_draft_pack_from_b5c_hmma(
      b5c_words, b5c_scales, out_words, out_scales, rows, cols, is_w3 != 0, clip_ratio, scale_mul,
      reinterpret_cast<cudaStream_t>(stream_ptr));
  return (err == cudaSuccess) ? 0 : -10;
}

int st_draft_w8_hmma_linear(
    const uint2 *words, const uint32_t *scales, const uint16_t *x,
    const uint16_t *bias, uint16_t *out, int B, int rows, int cols,
    int use_pdl, void *stream_ptr) {
  if (!words || !scales || !x || !out || B < 1 || B > 8 ||
      rows <= 0 || cols <= 0 || rows % 16 || cols % 16) return -1;
  const bool pdl = use_pdl && query_current_device_caps().supports_pdl;
  cudaError_t err = launch_kernel_pdl(draft_engine::draft_w8_hmma_linear_kernel,
      dim3(rows / 16), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream_ptr), pdl,
      words, scales, x, bias, out, B, rows, cols);
  return err == cudaSuccess ? 0 : -10;
}

int st_draft_w4_hmma_linear(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    const uint16_t *bias_bf16,
    uint16_t *out_bf16,
    float *out_f32,
    int B,
    int rows,
    int cols,
    int out_stride,
    float logit_scale,
    int vocab_mask_from,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  if (!words || !scales || !x_bf16 || (!out_bf16 && !out_f32) || B <= 0 || B > 16 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return -1;
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  cudaError_t err = draft_engine::launch_draft_w4_hmma_linear(
      words, scales, x_bf16, bias_bf16, out_bf16, out_f32,
      B, rows, cols, out_stride, logit_scale, vocab_mask_from,
      l2_pin != 0, pdl, reinterpret_cast<cudaStream_t>(stream_ptr));
  return (err == cudaSuccess) ? 0 : -10;
}

int st_draft_w3_lmhead_k2304(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    uint16_t *out_bf16,
    int B,
    int rows,
    int out_stride,
    float logit_scale,
    int use_pdl,
    void *stream_ptr)
{
  if (!words || !scales || !x_bf16 || !out_bf16 || B <= 0 || B > 16 || rows <= 0) return -1;
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  cudaError_t err = draft_engine::launch_draft_w3_lmhead_k2304(
      words, scales, x_bf16, out_bf16, B, rows, out_stride, logit_scale,
      pdl, reinterpret_cast<cudaStream_t>(stream_ptr));
  return (err == cudaSuccess) ? 0 : -10;
}

int st_draft_rnn_step_fused_w4(
    const uint32_t *rnn_q_words,
    const uint16_t *rnn_scales_f16,
    const uint16_t *rnn_bias_bf16,
    const uint16_t *state_bf16,
    const int64_t *prev_tokens,
    const uint16_t *markov_w1_bf16,
    const uint16_t *hidden_bf16,
    const uint16_t *f_rnn_bf16,
    uint16_t *new_state_bf16,
    uint16_t *latent_bf16,
    int B,
    int state_stride,
    int token_stride,
    int hidden_stride,
    int l2_pin,
    int use_pdl,
    void *stream_ptr)
{
  if (!rnn_q_words || !rnn_scales_f16 || !state_bf16 || !prev_tokens || !markov_w1_bf16 ||
      !hidden_bf16 || !f_rnn_bf16 || !new_state_bf16 || !latent_bf16 || B <= 0) return -1;
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  cudaError_t err = draft_engine::launch_draft_rnn_step_fused_w4(
      rnn_q_words, rnn_scales_f16, rnn_bias_bf16, state_bf16, prev_tokens,
      markov_w1_bf16, hidden_bf16, f_rnn_bf16, new_state_bf16, latent_bf16,
      B, state_stride, token_stride, hidden_stride,
      l2_pin != 0, pdl, reinterpret_cast<cudaStream_t>(stream_ptr));
  return (err == cudaSuccess) ? 0 : -10;
}

size_t st_draft_markov_walk_desc_size() {
  return sizeof(draft_engine::MarkovWalkArgs);
}

int st_draft_markov_walk_fused_w4(
    const void *args_ptr,
    int max_part_slots,
    int use_pdl,
    void *stream_ptr)
{
  if (!args_ptr || max_part_slots <= 0) return -1;
  const auto &args = *reinterpret_cast<const draft_engine::MarkovWalkArgs *>(args_ptr);
  const DeviceCaps caps = query_current_device_caps();
  const bool pdl = (use_pdl != 0) && caps.supports_pdl;
  cudaError_t err = draft_engine::launch_draft_markov_walk_fused_w4(
      args, max_part_slots, pdl, reinterpret_cast<cudaStream_t>(stream_ptr));
  return (err == cudaSuccess) ? 0 : -10;
}

} // extern "C"

// ---------------------------------------------------------------------------
// 11. Full 48-Visit C++/CUDA TARGET_VERIFY (`bs=1, V in 1..8`) Engine C ABI
// ---------------------------------------------------------------------------
static_assert(sizeof(verify_nc::CtrlScratch) <= 1024 * 1024,
              "verify_nc::CtrlScratch must fit inside 1 MiB ctrl_workspace");

static constexpr int kMaxVerifyB8Models = 8;
static verify_b8::VerifyB8ModelDesc g_verify_b8_models[kMaxVerifyB8Models];
static std::atomic<int> g_verify_b8_count{0};
static std::mutex g_verify_b8_mu;

static bool vb8_env_flag(const char *name, bool default_val) {
  const char *v = std::getenv(name);
  if (!v || !v[0]) return default_val;
  return v[0] != '0';
}

static cudaError_t vb8_plugin_pre_attn(
    const verify_b8::VerifyB8ModelDesc &model,
    const verify_b8::VerifyB8VisitDesc &vd,
    const verify_b8::VerifyB8RuntimeArgs &args,
    uint16_t *aux_capture_dst,
    size_t aux_row_stride,
    bool pdl,
    cudaStream_t stream)
{
  return verify_nc::pre_attn_norm_ctrl_b8<true>(
      model, vd, args, aux_capture_dst, aux_row_stride, pdl, stream);
}

static cudaError_t vb8_plugin_wo_ud_sconv4(
    const verify_b8::VerifyB8ModelDesc &model,
    const verify_b8::VerifyB8VisitDesc &vd,
    const verify_b8::VerifyB8RuntimeArgs &args,
    bool pdl,
    cudaStream_t stream)
{
  return verify_moe::wo_ud_sconv4_verify_b8<8>(model, vd, args, pdl, stream);
}

static cudaError_t vb8_plugin_pre_mlp_gate_plan(
    const verify_b8::VerifyB8ModelDesc &model,
    const verify_b8::VerifyB8VisitDesc &vd,
    const verify_b8::VerifyB8RuntimeArgs &args,
    bool pdl,
    cudaStream_t stream)
{
  const bool sp72 = args.moe_quad_splits <= 0 || args.moe_quad_splits == 72 || (72 % args.moe_quad_splits) != 0;
  const bool oct = sp72 && args.V >= 5 && args.V <= 8 && !vb8_env_flag("SGLANG_TRELLIS_FAST_MOE", false);
  return verify_nc::pre_mlp_gate_plan_b8<true, true>(model, vd, args, pdl, stream, oct);
}

static cudaError_t vb8_plugin_moe_gu(
    const verify_b8::VerifyB8ModelDesc &model,
    const verify_b8::VerifyB8VisitDesc &vd,
    const verify_b8::VerifyB8RuntimeArgs &args,
    int /*quad_splits*/,
    bool pdl,
    cudaStream_t stream)
{
  const DeviceCaps caps = query_current_device_caps();
  const int num_ctas = (caps.sm_count > 0 ? caps.sm_count : 188) * 3;
  return launch_kernel_pdl(
      verify_moe::trellis_moe_quad_gu_h2_fast_kernel,
      dim3(num_ctas), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
      vd.gu_metas, args.dedup_plan, args.dedup_plan->x_f16, model.h4_tables,
      args.moe_act, vd.gate_cap, vd.up_cap);
}

static cudaError_t vb8_plugin_moe_dn_sconv4(
    const verify_b8::VerifyB8ModelDesc &model,
    const verify_b8::VerifyB8VisitDesc &vd,
    const verify_b8::VerifyB8RuntimeArgs &args,
    const uint16_t *prev_partial,
    uint16_t *out_partial,
    int /*quad_splits*/,
    bool pdl,
    cudaStream_t stream)
{
  const DeviceCaps caps = query_current_device_caps();
  const int num_ctas = (caps.sm_count > 0 ? caps.sm_count : 188) * 3;
  verify_moe::Sconv4VerifyArgs sc{};
  sc.weight_bf16 = vd.mlp_sconv_w_f32 ? nullptr : static_cast<const uint16_t *>(vd.mlp_sconv_w);
  sc.weight_f32  = vd.mlp_sconv_w_f32 ? static_cast<const float *>(vd.mlp_sconv_w) : nullptr;
  sc.sw0 = vd.mlp_sw0;
  sc.sw1 = vd.mlp_sw1;
  sc.cache_bf16 = vd.mlp_sconv_cache;
  sc.sc0 = vd.mlp_sc0;
  sc.sc1 = vd.mlp_sc1;
  sc.indices = args.sconv_indices;
  sc.mask = args.sconv_mask;
  sc.window_bf16 = vd.mlp_window;
  sc.swb = vd.mlp_wb;
  sc.swt = vd.mlp_wt;
  sc.sww = vd.mlp_ww;
  sc.window_rows = args.window_rows;
  sc.scale = model.sconv_scale;
  return launch_kernel_pdl(
      verify_moe::trellis_moe_quad_dn_h2_verify_sconv4_kernel,
      dim3(num_ctas), dim3(trellis::kB1Threads), trellis::kLowMDynSmemBytes, stream, pdl,
      vd.dn_metas, args.dedup_plan, args.topk_weights, args.moe_act, model.h4_tables,
      args.moe_dn_part, args.moe_dn_cnt, sc, args.attention, prev_partial, out_partial, args.V);
}

extern "C" {

void st_verify_b8_desc_sizes(size_t *model_bytes, size_t *visit_bytes, size_t *args_bytes) {
  if (model_bytes) *model_bytes = sizeof(verify_b8::VerifyB8ModelDesc);
  if (visit_bytes) *visit_bytes = sizeof(verify_b8::VerifyB8VisitDesc);
  if (args_bytes)  *args_bytes  = sizeof(verify_b8::VerifyB8RuntimeArgs);
}

int st_verify_b8_register_model(const void *model_desc_ptr) {
  if (!model_desc_ptr) return -1;
  ensure_trellis_smem_attrs();
  ensure_verify_b8_smem_attrs();
  std::lock_guard<std::mutex> lk(g_verify_b8_mu);
  int idx = g_verify_b8_count.load(std::memory_order_relaxed);
  int slot = idx % kMaxVerifyB8Models;
  g_verify_b8_models[slot] = *reinterpret_cast<const verify_b8::VerifyB8ModelDesc *>(model_desc_ptr);
  g_verify_b8_count.store(idx + 1, std::memory_order_relaxed);
  return slot;
}

int st_verify_b8_step(
    int handle,
    const void *runtime_args_ptr,
    int use_plugins,
    void *stream_ptr)
{
  if (handle < 0 || handle >= kMaxVerifyB8Models || !runtime_args_ptr) return -1;
  const auto &model = g_verify_b8_models[handle];
  const auto &args = *reinterpret_cast<const verify_b8::VerifyB8RuntimeArgs *>(runtime_args_ptr);
  verify_b8::VerifyB8PluginOps plugins{};
  const verify_b8::VerifyB8PluginOps *plug_ptr = nullptr;
  if (use_plugins != 0) {
    plugins.pre_attn_norm_ctrl_b8 = vb8_plugin_pre_attn;
    plugins.wo_ud_sconv4_verify_b8 = vb8_plugin_wo_ud_sconv4;
    plugins.pre_mlp_gate_plan_b8 = vb8_plugin_pre_mlp_gate_plan;
    if (vb8_env_flag("SGLANG_TRELLIS_FAST_MOE", false)) {
      plugins.moe_quad_gu_verify_b8 = vb8_plugin_moe_gu;
      plugins.moe_quad_dn_sconv4_verify_b8 = vb8_plugin_moe_dn_sconv4;
    }
    plug_ptr = &plugins;
  }
  cudaError_t err = verify_b8::run_verify_b8_step(
      model, args, reinterpret_cast<cudaStream_t>(stream_ptr), plug_ptr);
  return (err == cudaSuccess) ? 0 : -20;
}

} // extern "C"
