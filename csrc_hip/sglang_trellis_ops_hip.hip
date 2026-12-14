// ROCm entry point. Keep the five implementation headers in a single TU so
// the Python JIT needs neither relocatable device code nor a torch extension.
#include "hip_common.cuh"
#include "b5c_hip.cuh"
#include "trellis_moe_hip.cuh"
#include "tq_swa_hip.cuh"
#include "draft_hip.cuh"

// Zero-copy pinned-host BF16 embedding gather (frees ~922 MB GPU VRAM on <=24 GB ROCm GPUs).
namespace sglang_trellis::hip_embed {
template <bool I32>
__global__ __launch_bounds__(256) void embed_gather_bf16_kernel(
    const uint4 *__restrict__ table, const void *__restrict__ ids,
    uint4 *__restrict__ out, int vocab_size, int vecs_per_row) {
  const int tok = int(blockIdx.x);
  const int64_t id = I32 ? int64_t(static_cast<const int32_t *>(ids)[tok])
                         : static_cast<const int64_t *>(ids)[tok];
  const bool valid = (id >= 0 && id < int64_t(vocab_size));
  const size_t src_off = valid ? (size_t(id) * size_t(vecs_per_row)) : 0u;
  const size_t dst_off = size_t(tok) * size_t(vecs_per_row);
  for (int v = int(threadIdx.x); v < vecs_per_row; v += 256) {
    out[dst_off + v] = valid ? table[src_off + v] : make_uint4(0u, 0u, 0u, 0u);
  }
}
} // namespace sglang_trellis::hip_embed

// Optional CUDA paths still bind at library load time. Match the ctypes
// signatures exactly and fail explicitly if a caller enables one on HIP.
extern "C" {
int st_hip_embed_gather_bf16(
    const void *table_dev_ptr, const void *ids_ptr, int ids_is_i32,
    void *out_bf16, int n_tokens, int vocab_size, int hidden, void *stream_ptr) {
  if (!table_dev_ptr || !ids_ptr || !out_bf16 || vocab_size <= 0 || hidden <= 0 || (hidden & 7) != 0)
    return -1;
  if (n_tokens <= 0) return 0;
  auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
  const int vecs = hidden >> 3;
  if (ids_is_i32) {
    sglang_trellis::hip_embed::embed_gather_bf16_kernel<true><<<n_tokens, 256, 0, stream>>>(
        static_cast<const uint4 *>(table_dev_ptr), ids_ptr, static_cast<uint4 *>(out_bf16),
        vocab_size, vecs);
  } else {
    sglang_trellis::hip_embed::embed_gather_bf16_kernel<false><<<n_tokens, 256, 0, stream>>>(
        static_cast<const uint4 *>(table_dev_ptr), ids_ptr, static_cast<uint4 *>(out_bf16),
        vocab_size, vecs);
  }
  return hipGetLastError() == hipSuccess ? 0 : -10;
}

int st_hip_host_get_device_ptr(const void *host_ptr, void **dev_ptr_out) {
  if (!host_ptr || !dev_ptr_out) return -1;
  return hipHostGetDevicePointer(dev_ptr_out, const_cast<void *>(host_ptr), 0) == hipSuccess ? 0 : -2;
}

int st_attn_res_norm_gate_topk_b1(
    void *, void *, void *, void *, int, void *, void *, void *, void *, void *, void *,
    float, float, float, void *, void *, void *, void *, void *, int, void *) { return -99; }

int st_loop_pre_attn_fused_b1(
    void *, void *, void *, int, void *, void *, void *, void *, void *, void *, void *,
    void *, void *, int, float, float, void *, void *, void *, void *, void *, void *,
    void *, int, void *) { return -99; }

int st_loop_pre_mlp_gate_topk_fused_b1(
    void *, void *, void *, int, void *, void *, void *, void *, void *, void *, void *,
    void *, void *, void *, float, float, float, void *, void *, void *, void *, void *,
    void *, void *, void *, int, void *) { return -99; }

int st_verify_ctrl_bottleneck(
    void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, int,
    int, int, int, float, void *) { return -99; }

int st_verify_ctrl_bottleneck_pdl(
    void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, int,
    int, int, int, float, int, int, void *) { return -99; }

int st_tq_verify_fused_gqa3(
    void *, int, void *) { return -99; }

int st_tq_decode_fused_gqa3(
    void *, int, void *, void *, void *, void *, void *, void *, int64_t, int64_t, int,
    void *, void *, int64_t, int64_t, void *, void *, void *, void *, void *, void *,
    int, void *, void *, void *, void *, void *, void *, void *, void *, void *, int,
    int, void *, int, void *, void *, void *, void *, float, float, float, float, float,
    float, float, void *, void *, void *, void *, void *, int, int, int, void *) { return -99; }

int st_mega_b1_upload_model_desc(
    void *, void *) { return -99; }

int st_mega_b1_decode_step(
    void *, int, int, int, int, void *) { return -99; }

int st_verify_b8_register_model(
    void *) { return -99; }

int st_verify_b8_step(
    int, void *, int, void *) { return -99; }

// LP64 sizes of the model, visit and runtime ctypes structures in ops.py.
// Only the size queries are supported; the functions above never read them.
void st_mega_b1_desc_sizes(size_t *model, size_t *visit, size_t *args) {
  if (model) *model = 21672; // DecodeB1ModelDesc
  if (visit) *visit = 448; // VisitDescB1
  if (args) *args = 296; // DecodeB1RuntimeArgs
}
void st_verify_b8_desc_sizes(size_t *model, size_t *visit, size_t *args) {
  if (model) *model = 27880; // VerifyB8ModelDesc
  if (visit) *visit = 576; // VerifyB8VisitDesc
  if (args) *args = 336; // VerifyB8RuntimeArgs
}
} // extern "C"
