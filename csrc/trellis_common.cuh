// SPDX-License-Identifier: FSL-1.1-ALv2
// Standalone NVIDIA CUDA (sm_80..sm_120) primitives for Trellis MoE, 5-bit b5c, and
// glob8_k4_v3_pk8 TurboQuant KV. No framework dependencies; parameterized at runtime by SM & L2 size.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace sglang_trellis {

// ---------------------------------------------------------------------------
// Safe zero-SGXT unsigned bitfield extraction & fused LOP3
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t ubfe_u32(uint32_t src, uint32_t offset, uint32_t width) {
  if (offset >= 32u || width == 0u) return 0u;
  const uint32_t mask = (width >= 32u) ? ~0u : ((1u << width) - 1u);
  return (src >> offset) & mask;
}

// Single-instruction (a & mask) | bias using PTX lop3 (truth table 0xEA = (A & B) | C).
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t mask, uint32_t bias) {
#if defined(__CUDA_ARCH__)
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(mask), "r"(bias));
  return r;
#else
  return (a & mask) | bias;
#endif
}

// Single-instruction 3-input XOR (a ^ b ^ c) using PTX lop3 (truth table 0x96 = A ^ B ^ C).
__device__ __forceinline__ uint32_t lop3_xor3(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
#else
  return a ^ b ^ c;
#endif
}

// Exact bf16x2(u0 - 16, u1 - 16) from a dual-half packed word where u0 is in [4:0] and u1 is in [20:16].
// Because every integer in [-16, +15] has <= 4 significant bits and bf16 has 7 mantissa bits,
// this conversion has 0.000% numerical error (bit-for-bit exact to float(u - 16)).
__device__ __forceinline__ uint32_t u5_dual_to_bf16x2(uint32_t packed_u5) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint32_t raw = lop3_and_or(packed_u5, 0x001F001Fu, 0x43004300u);
  uint32_t pair;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(pair) : "r"(raw), "r"(0x43104310u));
  return pair;
#else
  const uint32_t u0 = packed_u5 & 31u;
  const uint32_t u1 = (packed_u5 >> 16) & 31u;
  const uint32_t f0 = __float_as_uint(__uint_as_float(0x4B400000u | u0) + (-12582928.0f));
  const uint32_t f1 = __float_as_uint(__uint_as_float(0x4B400000u | u1) + (-12582928.0f));
#if defined(__CUDA_ARCH__)
  return __byte_perm(f0, f1, 0x7632u);
#else
  return (f0 >> 16) | (f1 & 0xFFFF0000u);
#endif
#endif
}

// ---------------------------------------------------------------------------
// Exact BF16 / FP32 / FP16 bit helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  uint32_t u = __float_as_uint(x);
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t bias = 0x7FFFu + lsb;
  return static_cast<uint16_t>((u + bias) >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2_f32(float f0, float f1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t pair;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(f0), "f"(f1));
  return pair;
#else
  return uint32_t(f32_to_bf16(f0)) | (uint32_t(f32_to_bf16(f1)) << 16);
#endif
}

__device__ __forceinline__ uint32_t pack_f16x2_f32(float f0, float f1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t pair;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(f0), "f"(f1));
  return pair;
#else
  const __half2 h = __floats2half2_rn(f0, f1);
  return *reinterpret_cast<const uint32_t *>(&h);
#endif
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t pair) {
  return make_float2(
      __uint_as_float(pair << 16),
      __uint_as_float(pair & 0xFFFF0000u));
}

__device__ __forceinline__ float2 f16x2_to_f32x2(uint32_t pair) {
  return __half22float2(*reinterpret_cast<const __half2 *>(&pair));
}

// Convert packed bf16x2 -> packed f16x2 (clamped to FP16 finite range) for Turing sm_75 MMA.
__device__ __forceinline__ uint32_t bf16x2_to_f16x2_sat(uint32_t pair) {
  const float2 f = bf16x2_to_f32x2(pair);
  const float x = fmaxf(-65504.0f, fminf(65504.0f, f.x));
  const float y = fmaxf(-65504.0f, fminf(65504.0f, f.y));
  const __half2 h = __floats2half2_rn(x, y);
  return *reinterpret_cast<const uint32_t *>(&h);
}

// Portable m16n8k16 BF16 Tensor-Core MMA:
//   - sm_80+ (Ampere/Ada/Hopper/Blackwell): native 1-insn BF16 m16n8k16.
//   - sm_75  (Turing T4): exact fragment-matched 2x native FP16 m16n8k8 (65 TFLOPS TC!).
__device__ __forceinline__ void mma_m16n8k16_bf16_portable(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t ha0 = bf16x2_to_f16x2_sat(a0);
  const uint32_t ha1 = bf16x2_to_f16x2_sat(a1);
  const uint32_t ha2 = bf16x2_to_f16x2_sat(a2);
  const uint32_t ha3 = bf16x2_to_f16x2_sat(a3);
  const uint32_t hb0 = bf16x2_to_f16x2_sat(b0);
  const uint32_t hb1 = bf16x2_to_f16x2_sat(b1);
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(ha0), "r"(ha1), "r"(hb0));
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(ha2), "r"(ha3), "r"(hb1));
#endif
}

__device__ __forceinline__ void cp_async_commit_portable() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_portable() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if constexpr (N == 0) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
  } else {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
  }
#endif
}

// ---------------------------------------------------------------------------
// Blackwell / Hopper L2-policy non-allocating weight streaming loads
// ---------------------------------------------------------------------------
// L2_LAST == true:  keep pinned core looped weights (e.g. layers 6..10 b5c = 93 MB <= 128 MB L2)
//                   hot in L2 across all 3 loop passes and across tokens via L2::evict_last.
// L2_LAST == false: mark single-use streamed weights (MoE, unembed, non-pinned layers, KV)
//                   with L2::evict_first so they never evict pinned L2 weights or activations.
// On sm_90+/sm_120 the policy descriptor lives in a uniform register (0 per-thread register cost).
struct alignas(32) u32x8 {
  uint32_t v[8];
};

template <bool L2_LAST>
__device__ __forceinline__ uint64_t make_l2_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint64_t pol;
  if constexpr (L2_LAST) {
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  } else {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  }
  return pol;
#else
  return 0ull;
#endif
}

template <bool L2_LAST = false>
__device__ __forceinline__ uint32_t ld_w_u32(const void *ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t pol = make_l2_policy<L2_LAST>();
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b32 %0, [%1], %2;"
               : "=r"(v) : "l"(ptr), "l"(pol));
  return v;
#elif defined(__CUDA_ARCH__)
  if constexpr (L2_LAST) {
    return __ldg(static_cast<const uint32_t *>(ptr));
  } else {
    uint32_t v;
    asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
  }
#else
  return *static_cast<const uint32_t *>(ptr);
#endif
}

template <bool L2_LAST = false>
__device__ __forceinline__ uint32_t ld_w_u32_noprefetch(const void *ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t pol = make_l2_policy<L2_LAST>();
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;"
               : "=r"(v) : "l"(ptr), "l"(pol));
  return v;
#elif defined(__CUDA_ARCH__)
  if constexpr (L2_LAST) {
    return __ldg(static_cast<const uint32_t *>(ptr));
  } else {
    uint32_t v;
    asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
  }
#else
  return *static_cast<const uint32_t *>(ptr);
#endif
}

template <bool L2_LAST = false>
__device__ __forceinline__ uint16_t ld_w_u16(const void *ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t pol = make_l2_policy<L2_LAST>();
  uint16_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u16 %0, [%1], %2;"
               : "=h"(v) : "l"(ptr), "l"(pol));
  return v;
#elif defined(__CUDA_ARCH__)
  return __ldg(static_cast<const uint16_t *>(ptr));
#else
  return *static_cast<const uint16_t *>(ptr);
#endif
}

template <bool L2_LAST = false>
__device__ __forceinline__ uint2 ld_w_v2(const void *ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t pol = make_l2_policy<L2_LAST>();
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.b32 {%0, %1}, [%2], %3;"
               : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
  return v;
#elif defined(__CUDA_ARCH__)
  if constexpr (L2_LAST) {
    return __ldg(static_cast<const uint2 *>(ptr));
  } else {
    uint2 v;
    asm volatile("ld.global.cs.v2.b32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
  }
#else
  return *static_cast<const uint2 *>(ptr);
#endif
}

template <bool L2_LAST = false>
__device__ __forceinline__ uint4 ld_w_v4(const void *ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t pol = make_l2_policy<L2_LAST>();
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
  return v;
#elif defined(__CUDA_ARCH__)
  if constexpr (L2_LAST) {
    return __ldg(static_cast<const uint4 *>(ptr));
  } else {
    uint4 v;
    asm volatile("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
  }
#else
  return *static_cast<const uint4 *>(ptr);
#endif
}

template <bool L2_LAST = false>
__device__ __forceinline__ u32x8 ld_w_v8(const void *ptr) {
  u32x8 r{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  const uint64_t pol = make_l2_policy<L2_LAST>();
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr), "l"(pol));
#elif defined(__CUDA_ARCH__)
  const uint8_t *p = static_cast<const uint8_t *>(ptr);
  uint4 a = ld_w_v4<L2_LAST>(p);
  uint4 b = ld_w_v4<L2_LAST>(p + 16);
  r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
  r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
#else
  memcpy(&r, ptr, sizeof(r));
#endif
  return r;
}

// ---------------------------------------------------------------------------
// Warp reductions
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum32(float v) {
  #pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  return v;
}

__device__ __forceinline__ float warp_max32(float v) {
  #pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  return v;
}

// ---------------------------------------------------------------------------
// Programmatic Dependent Launch (PDL) for SM90+ / Blackwell SM120
// ---------------------------------------------------------------------------
// Call pdl_wait() only right before reading predecessor outputs, after preloading
// weights/LUTs, and call pdl_launch_dependents() right after pdl_wait() so the
// successor kernel's pre-wait prologue overlaps with our main loop.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

#if defined(__CUDACC__)
template <typename KernelFn, typename... Args>
inline cudaError_t launch_kernel_pdl(
    KernelFn fn,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    Args... args)
{
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
  if (enable_pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, fn, args...);
  }
#endif
  fn<<<grid, block, smem_bytes, stream>>>(args...);
  return cudaGetLastError();
}
#endif

// Coherent L2-bypassing scratch store/load + GPU-scope release/acquire fence for
// self-resetting last-CTA reducers reusing scratch buffers across layers inside CUDA Graphs.
__device__ __forceinline__ void st_global_cg_f32(float *p, float v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#else
  *p = v;
#endif
}

__device__ __forceinline__ void st_global_cg_f32x4(float *p, float4 v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
  *reinterpret_cast<float4 *>(p) = v;
#endif
}

__device__ __forceinline__ float ld_global_cg_f32(const float *p) {
#if defined(__CUDA_ARCH__)
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ float4 ld_global_cg_f32x4(const float *p) {
#if defined(__CUDA_ARCH__)
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p)
               : "memory");
  return v;
#else
  return *reinterpret_cast<const float4 *>(p);
#endif
}

__device__ __forceinline__ void st_global_cg_u16(uint16_t *p, uint16_t v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.cg.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory");
#else
  *p = v;
#endif
}

__device__ __forceinline__ uint16_t ld_global_cg_u16(const uint16_t *p) {
#if defined(__CUDA_ARCH__)
  uint16_t v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_global_cg_u32(const uint32_t *p) {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ int32_t ld_global_cg_i32(const int32_t *p) {
#if defined(__CUDA_ARCH__)
  int32_t v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ void st_global_cg_u32(uint32_t *p, uint32_t v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  *p = v;
#endif
}

__device__ __forceinline__ void st_global_cg_i32(int32_t *p, int32_t v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.cg.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  *p = v;
#endif
}

__device__ __forceinline__ uint2 ld_global_cg_v2(const uint2 *p) {
#if defined(__CUDA_ARCH__)
  uint2 r;
  asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];"
               : "=r"(r.x), "=r"(r.y) : "l"(p) : "memory");
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ uint4 ld_global_cg_v4(const uint4 *p) {
#if defined(__CUDA_ARCH__)
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p)
               : "memory");
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ int32_t ld_global_acq_i32(const int32_t *p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  int32_t v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#else
  return *reinterpret_cast<const volatile int32_t *>(p);
#endif
}

__device__ __forceinline__ void st_global_rel_i32(int32_t *p, int32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  *reinterpret_cast<volatile int32_t *>(p) = v;
#endif
}

__device__ __forceinline__ uint32_t ld_global_acq_u32(const uint32_t *p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#else
  return *reinterpret_cast<const volatile uint32_t *>(p);
#endif
}

__device__ __forceinline__ void st_global_rel_u32(uint32_t *p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  *reinterpret_cast<volatile uint32_t *>(p) = v;
#endif
}

__device__ __forceinline__ uint32_t atom_acq_rel_add_u32(uint32_t *p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev) : "l"(p), "r"(v) : "memory");
  return prev;
#else
  __threadfence();
  return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
#elif defined(__CUDA_ARCH__)
  __threadfence();
#endif
}

// ---------------------------------------------------------------------------
// Shared Decode Static-W=4 Short-Convolution + Cache Shift Helper
// ---------------------------------------------------------------------------
// Matches SGLang's `inkling2/sconv.cuh` bit-for-bit for decode (`W=4, DYNAMIC=false,
// RESIDUAL=true, scale=rsqrt(5)`), including padding-row `slot <= 0` guard and
// optional Mamba persistent-cache tracking (`track_mask` / `track_indices`).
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
    if (sc.track_mask != nullptr && sc.track_mask[tok] != 0u) {
      uint16_t *dst = sc.cache_bf16 + sc.track_indices[tok] * sc.sc0 + ch;
      dst[0 * sc.sc1] = c1_b;
      dst[1 * sc.sc1] = c2_b;
      dst[2 * sc.sc1] = cur_bf16;
    }
  }
  return acc;
}

} // namespace sglang_trellis
