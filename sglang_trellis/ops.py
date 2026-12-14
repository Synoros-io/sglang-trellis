# SPDX-License-Identifier: FSL-1.1-ALv2
"""Standalone, framework-agnostic Python/ctypes bindings for `csrc/sglang_trellis_ops.cu`.

Usable directly from SGLang, vLLM, plain PyTorch, or standalone benchmarks.
No hardcoded paths, hosts, or SM/L2 counts; build cache defaults to `<repo>/.build`
or `SGLANG_TRELLIS_BUILD_DIR`.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Optional

import torch

_CSRC_DIR = Path(__file__).resolve().parent.parent / "csrc"
_CSRC_HIP_DIR = Path(__file__).resolve().parent.parent / "csrc_hip"
_SOURCE_FILES = (
    "trellis_common.cuh",
    "b5c_kernels.cuh",
    "draft_w4_gemv.cuh",
    "draft_engine_w4.cuh",
    "tq_global_kv.cuh",
    "trellis_moe_kernels.cuh",
    "swa_decode_fused.cuh",
    "swa_verify_fused.cuh",
    "norm_ctrl_fused.cuh",
    "tq_decode_fused.cuh",
    "tq_verify_fused.cuh",
    "decode_b1_megakernel.cuh",
    "verify_norm_ctrl.cuh",
    "trellis_moe_verify_sconv.cuh",
    "verify_engine_b8.cuh",
    "sglang_trellis_ops.cu",
)
_HIP_SOURCE_FILES = (
    "hip_common.cuh",
    "b5c_hip.cuh",
    "trellis_moe_hip.cuh",
    "tq_swa_hip.cuh",
    "draft_hip.cuh",
    "sglang_trellis_ops_hip.hip",
)

_LIB_LOCK = threading.Lock()
_CACHED_LIB: Optional[ctypes.CDLL] = None
# dev_idx -> (sm_count, cc_major, cc_minor, l2_bytes, supports_pdl)
_CACHED_CAPS: dict[int, tuple[int, int, int, int, bool]] = {}


def _is_hip() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _source_digest() -> str:
    h = hashlib.sha256()
    if _is_hip():
        h.update(f"hip:{getattr(torch.version, 'hip', '')}".encode("utf-8"))
        src_dir = _CSRC_HIP_DIR
        files = _HIP_SOURCE_FILES
    else:
        src_dir = _CSRC_DIR
        files = _SOURCE_FILES
    for name in files:
        p = src_dir / name
        h.update(name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _default_build_dir() -> Path:
    env = os.environ.get("SGLANG_TRELLIS_BUILD_DIR")
    if env:
        return Path(env)
    return _CSRC_DIR.parent / ".build"


def _detect_nvcc_arch() -> str:
    env_arch = os.environ.get("SGLANG_TRELLIS_CUDA_ARCH")
    if env_arch:
        return env_arch
    if torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability()
        return f"sm_{maj}{min_}"
    return "sm_80"


def _detect_hip_arch() -> str:
    env_arch = os.environ.get("SGLANG_TRELLIS_HIP_ARCH")
    if env_arch:
        return env_arch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gcn = getattr(props, "gcnArchName", "") or ""
        if gcn:
            return gcn.split(":")[0]
    return "gfx1200"


def _build_or_load_lib() -> ctypes.CDLL:
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB

    with _LIB_LOCK:
        if _CACHED_LIB is not None:
            return _CACHED_LIB

        is_hip = _is_hip()
        arch = _detect_hip_arch() if is_hip else _detect_nvcc_arch()
        digest = _source_digest()
        build_dir = _default_build_dir()
        build_dir.mkdir(parents=True, exist_ok=True)
        so_path = build_dir / f"libsglang_trellis_ops_{arch}_{digest}.so"

        if not so_path.exists():
            tmp_so = build_dir / f".tmp_{os.getpid()}_{so_path.name}"
            if is_hip:
                hipcc = (
                    os.environ.get("HIPCC")
                    or shutil.which("hipcc")
                    or ("/opt/rocm/bin/hipcc" if os.path.exists("/opt/rocm/bin/hipcc") else None)
                )
                if not hipcc:
                    raise RuntimeError(
                        "hipcc not found in PATH or /opt/rocm/bin/hipcc (set HIPCC or install ROCm to build sglang-trellis HIP ops)"
                    )
                rocm_path = os.environ.get("ROCM_PATH") or "/opt/rocm"
                torch_lib = Path(torch.__file__).resolve().parent / "lib"
                link_flags = (
                    [f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}"]
                    if (torch_lib / "libamdhip64.so").exists()
                    else [f"-L{rocm_path}/lib"]
                )
                cmd = [
                    hipcc,
                    "-O3",
                    "-std=c++17",
                    f"--offload-arch={arch}",
                    "-shared",
                    "-fPIC",
                    "-fopenmp",
                    "-fno-math-errno",
                    "-mllvm",
                    "-amdgpu-sched-strategy=max-memory-clause",
                    f"-I{rocm_path}/include",
                    *link_flags,
                    "-I",
                    str(_CSRC_HIP_DIR),
                    str(_CSRC_HIP_DIR / "sglang_trellis_ops_hip.hip"),
                    "-o",
                    str(tmp_so),
                ]
            else:
                nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
                if not nvcc:
                    raise RuntimeError(
                        "nvcc not found in PATH (set NVCC or install CUDA toolkit to build sglang-trellis CUDA ops)"
                    )
                cmd = [
                    nvcc,
                    "-O3",
                    "-std=c++17",
                    "--extended-lambda",
                    "--expt-relaxed-constexpr",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC,-fopenmp",
                    f"-arch={arch}",
                    "-I",
                    str(_CSRC_DIR),
                    str(_CSRC_DIR / "sglang_trellis_ops.cu"),
                    "-o",
                    str(tmp_so),
                ]
            subprocess.run(cmd, check=True)
            os.replace(tmp_so, so_path)

        lib = ctypes.CDLL(str(so_path))
        _bind_signatures(lib)
        _CACHED_LIB = lib
        return lib


def _bind_signatures(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    ip = ctypes.POINTER(ctypes.c_int)
    ci = ctypes.c_int
    cf = ctypes.c_float
    csz = ctypes.c_size_t

    lib.st_query_device_caps.argtypes = [ip, ip, ip, ip, ip, ip, ip, ip]
    lib.st_query_device_caps.restype = ci

    if hasattr(lib, "st_hip_embed_gather_bf16"):
        lib.st_hip_embed_gather_bf16.argtypes = [vp, vp, ci, vp, ci, ci, ci, vp]
        lib.st_hip_embed_gather_bf16.restype = ci
    if hasattr(lib, "st_hip_host_get_device_ptr"):
        lib.st_hip_host_get_device_ptr.argtypes = [vp, ctypes.POINTER(vp)]
        lib.st_hip_host_get_device_ptr.restype = ci

    lib.st_prepare_trellis_h4_tables.argtypes = [vp, vp, vp, vp, vp]
    lib.st_prepare_trellis_h4_tables.restype = None

    lib.st_trellis_h4_tables_bytes.argtypes = []
    lib.st_trellis_h4_tables_bytes.restype = csz

    lib.st_swizzle_b5c_hmma.argtypes = [vp, vp, ci, ci, vp, vp]
    lib.st_swizzle_b5c_hmma.restype = None

    lib.st_swizzle_b5c_rg8.argtypes = [vp, vp, ci, ci, vp, vp]
    lib.st_swizzle_b5c_rg8.restype = None

    lib.st_swizzle_trellis_packed.argtypes = [vp, ci, ci, ci, ci, vp]
    lib.st_swizzle_trellis_packed.restype = None

    lib.st_b5c_linear.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, cf, ci, ci, ci, vp
    ]
    lib.st_b5c_linear.restype = ci

    lib.st_b5c_linear_rg8.argtypes = [
        vp, vp, vp, vp, vp, ci, ci, ci, cf, ci, ci, vp
    ]
    lib.st_b5c_linear_rg8.restype = ci

    ci64 = ctypes.c_int64
    lib.st_b5c_linear_rg8_sconv4_decode.argtypes = [
        vp, vp, vp, vp, vp, ci64, ci64, vp, ci64, ci64,
        vp, vp, vp, vp, cf, vp, ci, ci, ci, ci, ci, vp,
    ]
    lib.st_b5c_linear_rg8_sconv4_decode.restype = ci

    lib.st_b5c_linear_rg16_sconv4_decode.argtypes = [
        vp, vp, vp, vp, vp, ci64, ci64, vp, ci64, ci64,
        vp, vp, vp, vp, cf, vp, ci, ci, ci, ci, ci, vp,
    ]
    lib.st_b5c_linear_rg16_sconv4_decode.restype = ci

    lib.st_b5c_kvqr_3src.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, vp
    ]
    lib.st_b5c_kvqr_3src.restype = ci

    lib.st_inkling2_fused_gate_topk.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, cf, ci, ci, vp
    ]
    lib.st_inkling2_fused_gate_topk.restype = ci
    lib.st_gate_topk_and_build_oct_plan.argtypes = [vp] * 7 + [cf, ci, vp, ci, ci, vp]
    lib.st_gate_topk_and_build_oct_plan.restype = ci
    lib.st_fused_add_rmsnorm_bf16.argtypes = [vp, vp, vp, cf, ci, ci, vp]
    lib.st_fused_add_rmsnorm_bf16.restype = ci

    lib.st_tq_store_slots.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp
    ]
    lib.st_tq_store_slots.restype = ci

    lib.st_tq_attn_gqa3.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, ci, ci, ci, ci, vp,
    ]
    lib.st_tq_attn_gqa3.restype = ci

    lib.st_trellis_moe_forward.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, cf, cf, ci, ci, ci, ci, vp,
    ]
    lib.st_trellis_moe_forward.restype = ci

    lib.st_trellis_moe_decode_fused_sconv4.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, ci64, ci64, vp, ci64, ci64, vp, vp, vp, vp, cf,
        vp, vp, vp, ci, cf, cf, ci, ci, ci, vp,
    ]
    lib.st_trellis_moe_decode_fused_sconv4.restype = ci

    lib.st_trellis_dedup_plan_bytes.argtypes = []
    lib.st_trellis_dedup_plan_bytes.restype = csz

    lib.st_trellis_expert_meta_bytes.argtypes = []
    lib.st_trellis_expert_meta_bytes.restype = csz

    lib.st_swa_verify_fused_gqa3.argtypes = [
        vp, ci, vp, vp, ci64, ci64, ci, vp, vp, ci64, ci64,
        vp, vp, vp, vp, ci64, ci64, ci64, ci64, ci64, ci64, vp,
        vp, vp, ci, vp, vp, vp, ci, vp, ci,
        vp, vp, ci, cf, cf, cf, cf, cf, ci,
        vp, vp, vp, vp, vp, ci, ci, ci, vp,
    ]
    lib.st_swa_verify_fused_gqa3.restype = ci

    lib.st_swa_decode_fused_gqa3.argtypes = [
        vp, ci, vp, vp, ci64, ci64, ci, vp, vp, ci64, ci64,
        vp, vp, vp, vp, vp, vp, ci, vp, vp, vp, ci, vp, ci,
        vp, vp, ci, cf, cf, cf, cf, cf, ci,
        vp, vp, vp, vp, vp, ci, ci, ci, vp,
    ]
    lib.st_swa_decode_fused_gqa3.restype = ci

    lib.st_attn_res_norm_gate_topk_b1.argtypes = [
        vp, vp, vp, vp, ci, vp, vp, vp, vp, vp, vp,
        cf, cf, cf, vp, vp, vp, vp, vp, ci, vp,
    ]
    lib.st_attn_res_norm_gate_topk_b1.restype = ci

    lib.st_loop_pre_attn_fused_b1.argtypes = [
        vp, vp, vp, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, cf, cf, vp, vp, vp, vp, vp, vp, vp, ci, vp,
    ]
    lib.st_loop_pre_attn_fused_b1.restype = ci

    lib.st_loop_pre_mlp_gate_topk_fused_b1.argtypes = [
        vp, vp, vp, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        cf, cf, cf, vp, vp, vp, vp, vp, vp, vp, vp, ci, vp,
    ]
    lib.st_loop_pre_mlp_gate_topk_fused_b1.restype = ci

    lib.st_b5c_wo_verify_sconv4.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.st_b5c_wo_verify_sconv4.restype = ci
    lib.st_verify_ctrl_bottleneck.argtypes = [vp] * 10 + [ci, ci, ci, ci, cf, vp]
    lib.st_verify_ctrl_bottleneck.restype = ci
    lib.st_verify_ctrl_bottleneck_pdl.argtypes = [vp] * 10 + [ci, ci, ci, ci, cf, ci, ci, vp]
    lib.st_verify_ctrl_bottleneck_pdl.restype = ci
    lib.st_trellis_moe_verify_fused_sconv4.argtypes = [vp] * 14 + [ci, cf, cf, ci, ci, vp]
    lib.st_trellis_moe_verify_fused_sconv4.restype = ci
    lib.st_tq_verify_fused_gqa3.argtypes = [vp, ci, vp]
    lib.st_tq_verify_fused_gqa3.restype = ci

    lib.st_tq_decode_fused_gqa3.argtypes = [
        vp, ci, vp, vp, vp, vp, vp, vp, ci64, ci64, ci, vp, vp, ci64, ci64,
        vp, vp, vp, vp, vp, vp, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci,
        vp, ci, vp, vp, vp, vp, cf, cf, cf, cf, cf, cf, cf,
        vp, vp, vp, vp, vp, ci, ci, ci, vp,
    ]
    lib.st_tq_decode_fused_gqa3.restype = ci

    szp = ctypes.POINTER(csz)
    lib.st_mega_b1_desc_sizes.argtypes = [szp, szp, szp]
    lib.st_mega_b1_desc_sizes.restype = None

    lib.st_mega_b1_upload_model_desc.argtypes = [vp, vp]
    lib.st_mega_b1_upload_model_desc.restype = ci

    lib.st_mega_b1_decode_step.argtypes = [vp, ci, ci, ci, ci, vp]
    lib.st_mega_b1_decode_step.restype = ci

    lib.st_draft_w4_pack_bf16.argtypes = [vp, vp, vp, ci, ci, vp]
    lib.st_draft_w4_pack_bf16.restype = ci

    lib.st_draft_w4_lowm.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.st_draft_w4_lowm.restype = ci

    lib.st_draft_w4_markov_k256.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.st_draft_w4_markov_k256.restype = ci

    lib.st_draft_w4_markov_k256_argmax.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp
    ]
    lib.st_draft_w4_markov_k256_argmax.restype = ci

    lib.st_verify_b8_desc_sizes.argtypes = [
        ctypes.POINTER(csz), ctypes.POINTER(csz), ctypes.POINTER(csz)
    ]
    lib.st_verify_b8_desc_sizes.restype = None

    lib.st_verify_b8_register_model.argtypes = [vp]
    lib.st_verify_b8_register_model.restype = ci

    lib.st_verify_b8_step.argtypes = [ci, vp, ci, vp]
    lib.st_verify_b8_step.restype = ci

    lib.st_draft_w4_pack_bf16_hmma.argtypes = [vp, vp, vp, ci, ci, cf, vp]
    lib.st_draft_w4_pack_bf16_hmma.restype = ci

    lib.st_draft_w3_pack_bf16_hmma.argtypes = [vp, vp, vp, ci, ci, cf, cf, vp]
    lib.st_draft_w3_pack_bf16_hmma.restype = ci

    lib.st_draft_pack_from_b5c_hmma.argtypes = [vp, vp, vp, vp, ci, ci, ci, cf, cf, vp]
    lib.st_draft_pack_from_b5c_hmma.restype = ci

    lib.st_draft_w8_hmma_linear.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.st_draft_w8_hmma_linear.restype = ci

    lib.st_draft_w4_hmma_linear.argtypes = [
        vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cf, ci, ci, ci, vp
    ]
    lib.st_draft_w4_hmma_linear.restype = ci

    lib.st_draft_w3_lmhead_k2304.argtypes = [
        vp, vp, vp, vp, ci, ci, ci, cf, ci, vp
    ]
    lib.st_draft_w3_lmhead_k2304.restype = ci

    lib.st_draft_rnn_step_fused_w4.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp
    ]
    lib.st_draft_rnn_step_fused_w4.restype = ci

    lib.st_draft_markov_walk_desc_size.argtypes = []
    lib.st_draft_markov_walk_desc_size.restype = csz

    lib.st_draft_markov_walk_fused_w4.argtypes = [vp, ci, ci, vp]
    lib.st_draft_markov_walk_fused_w4.restype = ci


def _cuda_stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def query_device_caps(device: Optional[torch.device] = None) -> dict[str, int | bool]:
    lib = _build_or_load_lib()
    dev_idx = torch.cuda.current_device() if device is None else (device.index or 0)
    with torch.cuda.device(dev_idx):
        sm = ctypes.c_int()
        maj = ctypes.c_int()
        min_ = ctypes.c_int()
        l2 = ctypes.c_int()
        pdl = ctypes.c_int()
        occ_b5c = ctypes.c_int()
        occ_lowm = ctypes.c_int()
        occ_mma = ctypes.c_int()
        lib.st_query_device_caps(
            ctypes.byref(sm), ctypes.byref(maj), ctypes.byref(min_), ctypes.byref(l2),
            ctypes.byref(pdl), ctypes.byref(occ_b5c), ctypes.byref(occ_lowm), ctypes.byref(occ_mma),
        )
    _CACHED_CAPS[dev_idx] = (sm.value, maj.value, min_.value, l2.value, bool(pdl.value))
    return {
        "sm_count": sm.value,
        "cc_major": maj.value,
        "cc_minor": min_.value,
        "l2_bytes": l2.value,
        "supports_pdl": bool(pdl.value),
        "b5c_lowm_blocks_per_sm": occ_b5c.value,
        "trellis_lowm_blocks_per_sm": occ_lowm.value,
        "trellis_mma_blocks_per_sm": occ_mma.value,
    }


def get_cached_l2_bytes(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    dev_idx = device.index or 0
    caps = _CACHED_CAPS.get(dev_idx)
    if caps is not None:
        return caps[3]
    try:
        return int(query_device_caps(device)["l2_bytes"])
    except RuntimeError:
        props = torch.cuda.get_device_properties(dev_idx)
        return int(getattr(props, "L2_cache_size", 0))


def _use_pdl(device: torch.device) -> int:
    if os.environ.get("SGLANG_TRELLIS_DISABLE_PDL") == "1":
        return 0
    dev_idx = device.index or 0
    caps = _CACHED_CAPS.get(dev_idx)
    if caps is None:
        info = query_device_caps(device)
        return 1 if info["supports_pdl"] else 0
    return 1 if caps[4] else 0


def _exact_f32_trellis_tables() -> int:
    return 1 if os.environ.get("SGLANG_TRELLIS_EXACT_F32_TABLES") == "1" else 0


def _b3_scalar_mode() -> int:
    return 0 if os.environ.get("SGLANG_TRELLIS_B3_SCALAR") == "0" else 1


# ---------------------------------------------------------------------------
# CUDA-Graph-safe per-device scratch arena (zero alloc inside graph capture)
# ---------------------------------------------------------------------------
class _DeviceScratch:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.part_b5c: Optional[torch.Tensor] = None
        self.sk_cnt_b5c: Optional[torch.Tensor] = None
        self.moe_act: Optional[torch.Tensor] = None
        self.moe_dedup: Optional[torch.Tensor] = None
        self.moe_dn_part: Optional[torch.Tensor] = None
        self.moe_dn_cnt: Optional[torch.Tensor] = None
        self.moe_slot_bar: Optional[torch.Tensor] = None
        self.gate_logits: Optional[torch.Tensor] = None
        self.gate_cnt: Optional[torch.Tensor] = None
        self.tq_part_m: Optional[torch.Tensor] = None
        self.tq_part_l: Optional[torch.Tensor] = None
        self.tq_part_o: Optional[torch.Tensor] = None
        self.tq_split_cnt: Optional[torch.Tensor] = None
        self.swa_part_o: Optional[torch.Tensor] = None
        self.swa_part_m: Optional[torch.Tensor] = None
        self.swa_part_l: Optional[torch.Tensor] = None
        self.swa_split_cnt: Optional[torch.Tensor] = None
        self.ctrl_mix_f32: Optional[torch.Tensor] = None
        self.ctrl_msg_f32: Optional[torch.Tensor] = None
        self.ctrl_h_bf16: Optional[torch.Tensor] = None
        self.ctrl_merged_f32: Optional[torch.Tensor] = None
        self.ctrl_sq_part: Optional[torch.Tensor] = None
        self.ctrl_bar: Optional[torch.Tensor] = None
        self.ctrl_attn_out: Optional[torch.Tensor] = None
        self.ctrl_mlp_in: Optional[torch.Tensor] = None
        self.ctrl_topk_w: Optional[torch.Tensor] = None
        self.ctrl_topk_ids: Optional[torch.Tensor] = None
        self.mega_h_slots: Optional[torch.Tensor] = None
        self.mega_x_qkv: Optional[torch.Tensor] = None
        self.mega_projected: Optional[torch.Tensor] = None
        self.mega_attn_out: Optional[torch.Tensor] = None
        self.mega_attention: Optional[torch.Tensor] = None
        self.mega_ctrl_sq_part: Optional[torch.Tensor] = None
        self.mega_grid_bar: Optional[torch.Tensor] = None
        self.mega_out_hidden: Optional[torch.Tensor] = None
        self.vb8_h_slots: Optional[torch.Tensor] = None
        self.vb8_x_qkv: Optional[torch.Tensor] = None
        self.vb8_projected: Optional[torch.Tensor] = None
        self.vb8_attn_out: Optional[torch.Tensor] = None
        self.vb8_wo_raw: Optional[torch.Tensor] = None
        self.vb8_attention: Optional[torch.Tensor] = None
        self.vb8_mlp_in: Optional[torch.Tensor] = None
        self.vb8_mlp_msg_f32: Optional[torch.Tensor] = None
        self.vb8_ctrl_workspace: Optional[torch.Tensor] = None
        self.vb8_topk_weights: Optional[torch.Tensor] = None
        self.vb8_topk_ids: Optional[torch.Tensor] = None
        self.vb8_moe_act: Optional[torch.Tensor] = None
        self.vb8_moe_routed: Optional[torch.Tensor] = None
        self.vb8_out_hidden: Optional[torch.Tensor] = None
        self.vb8_out_aux_flat: Optional[torch.Tensor] = None
        self.draft_walk_state: Optional[torch.Tensor] = None
        self.draft_walk_latent: Optional[torch.Tensor] = None
        self.draft_walk_part_val: Optional[torch.Tensor] = None
        self.draft_walk_part_sec: Optional[torch.Tensor] = None
        self.draft_walk_part_idx: Optional[torch.Tensor] = None
        self.draft_walk_barrier: Optional[torch.Tensor] = None
        self.draft_walk_out_tokens: Optional[torch.Tensor] = None
        self.identity_src2dst: Optional[torch.Tensor] = None

    def ensure_part_b5c(self, num_floats: int) -> torch.Tensor:
        if self.part_b5c is None or self.part_b5c.numel() < num_floats:
            self.part_b5c = torch.empty(num_floats, dtype=torch.float32, device=self.device)
        return self.part_b5c

    def ensure_sk_cnt_b5c(self, num_tiles: int) -> torch.Tensor:
        if self.sk_cnt_b5c is None or self.sk_cnt_b5c.numel() < num_tiles:
            self.sk_cnt_b5c = torch.zeros(num_tiles, dtype=torch.int32, device=self.device)
        return self.sk_cnt_b5c

    def ensure_moe_act(self, slots: int) -> torch.Tensor:
        need = slots * 1152
        if self.moe_act is None or self.moe_act.numel() < need:
            self.moe_act = torch.empty(need, dtype=torch.bfloat16, device=self.device)
        return self.moe_act

    def ensure_moe_dedup(self, nbytes: int) -> torch.Tensor:
        if self.moe_dedup is None or self.moe_dedup.numel() < nbytes:
            self.moe_dedup = torch.empty(nbytes, dtype=torch.uint8, device=self.device)
        return self.moe_dedup

    def ensure_moe_dn_fused(self, max_lowm_tokens: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        need_part = max_lowm_tokens * 72 * 8 * 32
        need_cnt = max_lowm_tokens * 72
        if self.moe_dn_part is None or self.moe_dn_part.numel() < need_part:
            self.moe_dn_part = torch.empty(need_part, dtype=torch.float32, device=self.device)
        if self.moe_dn_cnt is None or self.moe_dn_cnt.numel() < need_cnt:
            self.moe_dn_cnt = torch.zeros(need_cnt, dtype=torch.int32, device=self.device)
        return self.moe_dn_part, self.moe_dn_cnt

    def ensure_moe_slot_bar(self) -> torch.Tensor:
        if self.moe_slot_bar is None:
            self.moe_slot_bar = torch.zeros(16, dtype=torch.int32, device=self.device)
        return self.moe_slot_bar

    def ensure_swa_parts(self, max_b: int, num_splits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        stat = max_b * num_splits * 24
        if self.swa_part_m is None or self.swa_part_m.numel() < stat:
            self.swa_part_m = torch.empty(stat, dtype=torch.float32, device=self.device)
            self.swa_part_l = torch.empty(stat, dtype=torch.float32, device=self.device)
            self.swa_part_o = torch.empty(stat * 128, dtype=torch.float32, device=self.device)
        cnt_need = max_b * 8
        if self.swa_split_cnt is None or self.swa_split_cnt.numel() < cnt_need:
            self.swa_split_cnt = torch.zeros(cnt_need, dtype=torch.int32, device=self.device)
        return self.swa_part_o, self.swa_part_m, self.swa_part_l, self.swa_split_cnt

    def ensure_ctrl_b1(self) -> tuple[torch.Tensor, ...]:
        if self.ctrl_bar is None:
            self.ctrl_mix_f32 = torch.empty((3, 2304), dtype=torch.float32, device=self.device)
            self.ctrl_msg_f32 = torch.empty((4, 2304), dtype=torch.float32, device=self.device)
            self.ctrl_h_bf16 = torch.empty((3, 64), dtype=torch.bfloat16, device=self.device)
            self.ctrl_merged_f32 = torch.empty((3, 2304), dtype=torch.float32, device=self.device)
            self.ctrl_sq_part = torch.empty(256, dtype=torch.float32, device=self.device)
            self.ctrl_bar = torch.zeros(9, dtype=torch.int32, device=self.device)
            self.ctrl_attn_out = torch.empty((3, 1, 2304), dtype=torch.bfloat16, device=self.device)
            self.ctrl_mlp_in = torch.empty((1, 2304), dtype=torch.bfloat16, device=self.device)
            self.ctrl_topk_w = torch.empty((1, 8), dtype=torch.float32, device=self.device)
            self.ctrl_topk_ids = torch.empty((1, 8), dtype=torch.int32, device=self.device)
        return (
            self.ctrl_mix_f32,
            self.ctrl_msg_f32,
            self.ctrl_h_bf16,
            self.ctrl_merged_f32,
            self.ctrl_sq_part,
            self.ctrl_bar,
            self.ctrl_attn_out,
            self.ctrl_mlp_in,
            self.ctrl_topk_w,
            self.ctrl_topk_ids,
        )

    def ensure_gate_scratch(self, max_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        need_l = max_tokens * 128
        if self.gate_logits is None or self.gate_logits.numel() < need_l:
            self.gate_logits = torch.empty(need_l, dtype=torch.float32, device=self.device)
        if self.gate_cnt is None or self.gate_cnt.numel() < max_tokens:
            self.gate_cnt = torch.zeros(max_tokens, dtype=torch.int32, device=self.device)
        return self.gate_logits, self.gate_cnt

    def ensure_tq_parts(self, num_q: int, num_splits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ml = num_q * 24 * num_splits
        if self.tq_part_m is None or self.tq_part_m.numel() < ml:
            self.tq_part_m = torch.empty(ml, dtype=torch.float32, device=self.device)
            self.tq_part_l = torch.empty(ml, dtype=torch.float32, device=self.device)
            self.tq_part_o = torch.empty(ml * 128, dtype=torch.float32, device=self.device)
        cnt_need = num_q * 24
        if self.tq_split_cnt is None or self.tq_split_cnt.numel() < cnt_need:
            self.tq_split_cnt = torch.zeros(cnt_need, dtype=torch.int32, device=self.device)
        return self.tq_part_m, self.tq_part_l, self.tq_part_o, self.tq_split_cnt

    def ensure_mega_b1(self) -> dict[str, torch.Tensor]:
        if self.mega_grid_bar is None:
            self.mega_h_slots = torch.empty((8, 2304), dtype=torch.bfloat16, device=self.device)
            self.mega_x_qkv = torch.empty((3, 2304), dtype=torch.bfloat16, device=self.device)
            self.mega_projected = torch.empty(8608, dtype=torch.bfloat16, device=self.device)
            self.mega_attn_out = torch.empty(3072, dtype=torch.bfloat16, device=self.device)
            self.mega_attention = torch.empty(2304, dtype=torch.bfloat16, device=self.device)
            self.mega_ctrl_sq_part = torch.empty(768, dtype=torch.float32, device=self.device)
            self.mega_grid_bar = torch.zeros(4, dtype=torch.int32, device=self.device)
            self.mega_out_hidden = torch.empty((1, 2304), dtype=torch.bfloat16, device=self.device)
        mix_f32, msg_f32, _, merged_f32, _, _, _, mlp_in, topk_w, topk_ids = self.ensure_ctrl_b1()
        moe_act = self.ensure_moe_act(8)
        moe_dn_part, moe_dn_cnt = self.ensure_moe_dn_fused(8)
        moe_slot_bar = self.ensure_moe_slot_bar()
        attn_part_o, attn_part_m, attn_part_l, attn_split_cnt = self.ensure_swa_parts(1, 64)
        gate_logits, _ = self.ensure_gate_scratch(16)
        return {
            "h_slots": self.mega_h_slots,
            "x_qkv": self.mega_x_qkv,
            "projected": self.mega_projected,
            "attn_out": self.mega_attn_out,
            "attention": self.mega_attention,
            "mlp_in": mlp_in,
            "topk_weights": topk_w,
            "topk_ids": topk_ids,
            "moe_act": moe_act,
            "moe_dn_part": moe_dn_part,
            "moe_dn_cnt": moe_dn_cnt,
            "moe_slot_bar": moe_slot_bar,
            "attn_part_o": attn_part_o,
            "attn_part_m": attn_part_m,
            "attn_part_l": attn_part_l,
            "attn_split_cnt": attn_split_cnt,
            "ctrl_mix_f32": mix_f32,
            "ctrl_msg_f32": msg_f32,
            "ctrl_merged_f32": merged_f32,
            "ctrl_sq_part": self.mega_ctrl_sq_part,
            "gate_logits": gate_logits,
            "grid_bar": self.mega_grid_bar,
            "out_hidden": self.mega_out_hidden,
        }

    def ensure_verify_b8(self) -> dict[str, torch.Tensor]:
        if self.vb8_ctrl_workspace is None:
            self.vb8_h_slots = torch.empty((8, 8, 2304), dtype=torch.bfloat16, device=self.device)
            self.vb8_x_qkv = torch.empty((3, 8, 2304), dtype=torch.bfloat16, device=self.device)
            self.vb8_projected = torch.empty((8, 8608), dtype=torch.bfloat16, device=self.device)
            self.vb8_attn_out = torch.empty((8, 3072), dtype=torch.bfloat16, device=self.device)
            self.vb8_wo_raw = torch.empty((8, 2304), dtype=torch.bfloat16, device=self.device)
            self.vb8_attention = torch.empty((8, 2304), dtype=torch.bfloat16, device=self.device)
            self.vb8_mlp_in = torch.empty((8, 2304), dtype=torch.bfloat16, device=self.device)
            self.vb8_mlp_msg_f32 = torch.empty((8, 2304), dtype=torch.float32, device=self.device)
            # Zero-initialized workspace for verify_nc::CtrlScratch (~672 KB; 1 MB aligned headroom).
            self.vb8_ctrl_workspace = torch.zeros(1024 * 1024, dtype=torch.uint8, device=self.device)
            self.vb8_topk_weights = torch.empty((8, 8), dtype=torch.float32, device=self.device)
            self.vb8_topk_ids = torch.empty((8, 8), dtype=torch.int32, device=self.device)
            self.vb8_moe_act = torch.empty((64, 1152), dtype=torch.float16, device=self.device)
            self.vb8_moe_routed = torch.empty((64, 2304), dtype=torch.bfloat16, device=self.device)
            self.vb8_out_hidden = torch.empty((8, 2304), dtype=torch.bfloat16, device=self.device)
            self.vb8_out_aux_flat = torch.empty(8 * 8 * 2304, dtype=torch.bfloat16, device=self.device)
        dedup = self.ensure_moe_dedup(int(_build_or_load_lib().st_trellis_dedup_plan_bytes()))
        moe_dn_part, moe_dn_cnt = self.ensure_moe_dn_fused(8)
        attn_part_o, attn_part_m, attn_part_l, attn_split_cnt = self.ensure_swa_parts(8, 64)
        gate_logits, gate_cnt = self.ensure_gate_scratch(16)
        return {
            "h_slots": self.vb8_h_slots,
            "x_qkv": self.vb8_x_qkv,
            "projected": self.vb8_projected,
            "attn_out": self.vb8_attn_out,
            "wo_raw": self.vb8_wo_raw,
            "attention": self.vb8_attention,
            "mlp_in": self.vb8_mlp_in,
            "mlp_msg_f32": self.vb8_mlp_msg_f32,
            "ctrl_workspace": self.vb8_ctrl_workspace,
            "gate_logits": gate_logits,
            "gate_cnt": gate_cnt,
            "topk_weights": self.vb8_topk_weights,
            "topk_ids": self.vb8_topk_ids,
            "dedup_plan": dedup,
            "moe_act": self.vb8_moe_act,
            "moe_routed": self.vb8_moe_routed,
            "moe_dn_part": moe_dn_part,
            "moe_dn_cnt": moe_dn_cnt,
            "attn_part_o": attn_part_o,
            "attn_part_m": attn_part_m,
            "attn_part_l": attn_part_l,
            "attn_split_cnt": attn_split_cnt,
            "out_hidden": self.vb8_out_hidden,
            "out_aux_flat": self.vb8_out_aux_flat,
        }

    def ensure_draft_walk(self, max_part_slots: int = 1024, max_gamma: int = 16) -> dict[str, torch.Tensor]:
        if self.draft_walk_barrier is None:
            self.draft_walk_state = torch.empty(512, dtype=torch.bfloat16, device=self.device)
            self.draft_walk_latent = torch.empty(256, dtype=torch.bfloat16, device=self.device)
            self.draft_walk_part_val = torch.empty(max_part_slots, dtype=torch.float32, device=self.device)
            self.draft_walk_part_sec = torch.empty(max_part_slots, dtype=torch.float32, device=self.device)
            self.draft_walk_part_idx = torch.empty(max_part_slots, dtype=torch.int32, device=self.device)
            self.draft_walk_barrier = torch.zeros(2, dtype=torch.int32, device=self.device)
            self.draft_walk_out_tokens = torch.empty((1, max_gamma), dtype=torch.int64, device=self.device)
        return {
            "state_buf": self.draft_walk_state,
            "latent_buf": self.draft_walk_latent,
            "part_val": self.draft_walk_part_val,
            "part_sec": self.draft_walk_part_sec,
            "part_idx": self.draft_walk_part_idx,
            "barrier": self.draft_walk_barrier,
            "out_tokens": self.draft_walk_out_tokens,
            "max_part_slots": int(self.draft_walk_part_val.numel()),
        }

    def ensure_identity(self, n: int) -> torch.Tensor:
        if self.identity_src2dst is None or self.identity_src2dst.numel() < n:
            self.identity_src2dst = torch.arange(n, dtype=torch.int32, device=self.device)
        return self.identity_src2dst[:n]


_SCRATCH_BY_DEV: dict[int, _DeviceScratch] = {}
_H4_CACHE: dict[tuple[int, int, int, int, int], torch.Tensor] = {}


def get_scratch(device: torch.device) -> _DeviceScratch:
    idx = device.index or 0
    s = _SCRATCH_BY_DEV.get(idx)
    if s is None:
        s = _DeviceScratch(device)
        _SCRATCH_BY_DEV[idx] = s
    return s


_MOE_CHUNK_TOKENS = 1024  # trellis::kMaxChunkTokens


def preallocate_scratch(device: torch.device, max_tokens: int = _MOE_CHUNK_TOKENS, max_tq_splits: int = 64) -> None:
    """Pre-size static scratch buffers & zeroed self-resetting barrier counters before CUDA/HIP Graph capture."""
    s = get_scratch(device)
    hip = _is_hip()
    tq_splits = min(max_tq_splits, 16) if hip else max_tq_splits
    s.ensure_moe_act(min(max_tokens, _MOE_CHUNK_TOKENS) * 8)
    s.ensure_moe_dedup(int(_build_or_load_lib().st_trellis_dedup_plan_bytes()))
    s.ensure_moe_dn_fused(8)
    s.ensure_moe_slot_bar()
    s.ensure_gate_scratch(max(16, min(max_tokens, 32)))
    s.ensure_tq_parts(min(max(max_tokens, 8), 128), tq_splits)
    s.ensure_swa_parts(8, 16 if hip else 64)
    if not hip:
        s.ensure_ctrl_b1()
        s.ensure_mega_b1()
    s.ensure_verify_b8()
    s.ensure_draft_walk()
    s.ensure_identity(max_tokens * 8)


def prepare_trellis_h4_tables(
    tbl2_f32: torch.Tensor,
    tbl3_f32: torch.Tensor,
    tbl4_f32: torch.Tensor,
    tbl5_f32: torch.Tensor,
) -> torch.Tensor:
    """Build compact L2-resident `TrellisH4Tables` byte buffer (including exact b2/b3 pairs) from exact f32 tables."""
    t2 = tbl2_f32.detach().to(device="cpu", dtype=torch.float32).reshape(-1).contiguous()
    t3 = tbl3_f32.detach().to(device="cpu", dtype=torch.float32).reshape(-1).contiguous()
    t4 = tbl4_f32.detach().to(device="cpu", dtype=torch.float32).reshape(-1).contiguous()
    t5 = tbl5_f32.detach().to(device="cpu", dtype=torch.float32).reshape(-1).contiguous()
    try:
        lib = _build_or_load_lib()
        nbytes = int(lib.st_trellis_h4_tables_bytes())
        out = torch.empty(nbytes, dtype=torch.uint8)
        lib.st_prepare_trellis_h4_tables(
            t2.data_ptr(), t3.data_ptr(), t4.data_ptr(), t5.data_ptr(), out.data_ptr()
        )
        return out
    except RuntimeError:
        pass

    # Pure-PyTorch CPU fallback matching C++ `prepare_trellis_h4_tables_host` bit-for-bit.
    def _parity(v: torch.Tensor, mask: int) -> torch.Tensor:
        x = v & mask
        x = x ^ (x >> 8)
        x = x ^ (x >> 4)
        x = x ^ (x >> 2)
        x = x ^ (x >> 1)
        return x & 1

    def _f32_to_f16_u16(val: float) -> int:
        return int(torch.tensor(val, dtype=torch.float16).view(torch.uint16).item())

    def _f16_u16_to_f32(u: int) -> float:
        return float(torch.tensor(u, dtype=torch.uint16).view(torch.float16).to(torch.float32).item())

    def _f16_fma(a: float, b: float, c: float) -> float:
        return _f16_u16_to_f32(_f32_to_f16_u16(float(a) * float(b) + float(c)))

    def _f16_mul(a: float, b: float) -> float:
        return _f16_u16_to_f32(_f32_to_f16_u16(float(a) * float(b)))

    def _dup_h2(u: int) -> int:
        return u | (u << 16)

    s10 = torch.arange(1024, dtype=torch.int64)
    s0 = s10 >> 1
    s1 = s10 & 511
    lo01_2 = torch.arange(4, dtype=torch.int64)
    lo0_2 = (lo01_2 >> 1) & 1
    lo1_2 = lo01_2 & 1

    t2_f16 = t2.to(torch.float16).view(torch.uint16).to(torch.int64)
    b2_f16_pair = (
        t2_f16[(s0[:, None] << 1) | lo0_2[None, :]]
        | (t2_f16[(s1[:, None] << 1) | lo1_2[None, :]] << 16)
    ).to(torch.int32).reshape(-1)

    t2_bf = t2.to(torch.bfloat16).view(torch.uint16).to(torch.int64)
    b2_bf16_pair = (
        t2_bf[(s0[:, None] << 1) | lo0_2[None, :]]
        | (t2_bf[(s1[:, None] << 1) | lo1_2[None, :]] << 16)
    ).to(torch.int32).reshape(-1)

    b3_f16 = t3.to(torch.float16).view(torch.uint16).reshape(-1)
    b4_f16 = t4.to(torch.float16).view(torch.uint16).reshape(-1)
    b5_f16 = t5.to(torch.float16).view(torch.uint16).reshape(-1)
    b3_bf16 = t3.to(torch.bfloat16).view(torch.uint16).reshape(-1)
    b4_bf16 = t4.to(torch.bfloat16).view(torch.uint16).reshape(-1)
    b5_bf16 = t5.to(torch.bfloat16).view(torch.uint16).reshape(-1)

    states = torch.arange(512, dtype=torch.int32)
    coset = (_parity(states, 0x14D) << 1) | _parity(states, 0x0F2)
    T3 = t3.view(512, 4)

    mids = torch.empty(16, dtype=torch.float64)
    for r in range(16):
        lo = r >> 2
        c = r & 3
        v = T3[coset == c, lo]
        mids[r] = 0.5 * (float(v.min().item()) + float(v.max().item()))

    t_int = (torch.arange(1, 15, dtype=torch.float64) - 7.5) / 7.5
    A = torch.stack([t_int, t_int ** 3, t_int ** 5], dim=-1)
    co = torch.linalg.solve(A.T @ A, A.T @ mids[1:15])
    c1_h = _f32_to_f16_u16(float(co[0].item()))
    c3_h = _f32_to_f16_u16(float(co[1].item()))
    c5_h = _f32_to_f16_u16(float(co[2].item()))
    c1_f, c3_f, c5_f = _f16_u16_to_f32(c1_h), _f16_u16_to_f32(c3_h), _f16_u16_to_f32(c5_h)
    inv75_f = _f16_u16_to_f32(_f32_to_f16_u16(2.0 / 15.0))

    t_f = [0.0] * 16
    poly_f = [0.0] * 16
    base_notail_f = [0.0] * 16
    for r in range(16):
        t_f[r] = _f16_fma(float(r), inv75_f, -1.0)
        t2v = _f16_mul(t_f[r], t_f[r])
        pv = _f16_fma(t2v, c5_f, c3_f)
        pv = _f16_fma(t2v, pv, c1_f)
        poly_f[r] = pv
        base_notail_f[r] = _f16_mul(t_f[r], pv)

    ts_h = _f32_to_f16_u16(0.5 * ((float(mids[15].item()) - base_notail_f[15]) - (float(mids[0].item()) - base_notail_f[0])))
    ts_f = _f16_u16_to_f32(ts_h)

    base16_f = [0.0] * 16
    for r in range(16):
        is_tail = 1.0 if abs(t_f[r]) >= 0.95 else 0.0
        pt = _f16_fma(is_tail, ts_f, poly_f[r])
        base16_f[r] = _f16_mul(t_f[r], pt)

    r_grid = (torch.arange(4, dtype=torch.long)[None, :] << 2) | coset.long()[:, None]
    base_t = torch.tensor(base16_f, dtype=torch.float32)[r_grid]
    abs_err = (T3 - base_t).abs()
    tail_mask = (r_grid == 0) | (r_grid == 15)
    max_int = float(abs_err[~tail_mask].max().item())
    max_tail = float(abs_err[tail_mask].max().item())
    raw_sc_int = max_int / 127.0 if max_int > 0.0 else 0.0
    raw_sc_tail = max_tail / 127.0 if max_tail > 0.0 else 0.0
    si_h = _f32_to_f16_u16(raw_sc_int)
    sd_h = _f32_to_f16_u16(raw_sc_tail - raw_sc_int)
    si_f, sd_f = _f16_u16_to_f32(si_h), _f16_u16_to_f32(sd_h)

    sc16_f = [_f16_fma(1.0 if abs(t_f[r]) >= 0.95 else 0.0, sd_f, si_f) for r in range(16)]
    sc_t = torch.tensor(sc16_f, dtype=torch.float32)[r_grid]
    res_t = T3 - base_t
    q_s = torch.where(sc_t > 0.0, torch.round(res_t / sc_t).clamp(-127, 127), torch.zeros_like(res_t))
    b3_q8 = (q_s + 128.0).to(torch.uint8).reshape(-1)

    lo1_3 = torch.arange(4, dtype=torch.int64)
    lo0_3 = torch.arange(4, dtype=torch.int64)
    # Match TrellisH4Tables: the exact b3 pairs precede the q8 approximation.
    f3 = b3_f16.to(torch.int64)
    b3_f16_pair = (
        f3[(s0[:, None, None] << 2) | lo0_3[None, None, :]]
        | (f3[(s1[:, None, None] << 2) | lo1_3[None, :, None]] << 16)
    ).to(torch.int32).reshape(-1)
    q0_3 = b3_q8[(s0[:, None, None] << 2) | lo0_3[None, None, :]].to(torch.int32)
    q1_3 = b3_q8[(s1[:, None, None] << 2) | lo1_3[None, :, None]].to(torch.int32)
    b3_q8_pair = (q0_3.expand(1024, 4, 4) | (q1_3.expand(1024, 4, 4) << 8)).to(torch.uint16).reshape(-1)

    b3_h4_params = torch.tensor(
        [_dup_h2(c1_h), _dup_h2(c3_h), _dup_h2(c5_h), _dup_h2(ts_h), _dup_h2(si_h), _dup_h2(sd_h), 0, 0],
        dtype=torch.uint32,
    )

    parts = [
        b2_f16_pair.view(torch.uint8),
        b3_f16_pair.view(torch.uint8),
        b3_q8_pair.view(torch.uint8),
        b3_f16.view(torch.uint8),
        b4_f16.view(torch.uint8),
        b5_f16.view(torch.uint8),
        b2_bf16_pair.view(torch.uint8),
        b3_bf16.view(torch.uint8),
        b4_bf16.view(torch.uint8),
        b5_bf16.view(torch.uint8),
        b3_h4_params.view(torch.uint8),
    ]
    return torch.cat(parts, dim=0).contiguous()


def _get_or_build_h4_tables(
    tbl2_f32: torch.Tensor,
    tbl3_f32: torch.Tensor,
    tbl4_f32: torch.Tensor,
    tbl5_f32: torch.Tensor,
) -> torch.Tensor:
    dev = tbl2_f32.device
    key = (
        dev.index or 0,
        tbl2_f32.data_ptr(),
        tbl3_f32.data_ptr(),
        tbl4_f32.data_ptr(),
        tbl5_f32.data_ptr(),
    )
    cached = _H4_CACHE.get(key)
    if cached is not None:
        return cached
    h4 = prepare_trellis_h4_tables(tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32).to(device=dev)
    _H4_CACHE[key] = h4
    return h4


# ---------------------------------------------------------------------------
# CPU Load-Time Swizzlers (pure-PyTorch fallback bit-exact with C++ OpenMP)
# ---------------------------------------------------------------------------
def swizzle_b5c_hmma(numbers: torch.Tensor, scales_f16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [rows, cols] int8 in [-16, 15] + [rows, cols/32] fp16 scales into [rg16, cc4] HMMA layout."""
    rows, cols = numbers.shape
    assert cols % 32 == 0, f"cols={cols} must be a multiple of 32"
    rg16_count = (rows + 15) // 16
    chunks = cols // 32
    cc4_count = (chunks + 3) // 4

    numbers_c = numbers.to(dtype=torch.int8, device="cpu").contiguous()
    scales_c = scales_f16.to(dtype=torch.float16, device="cpu").contiguous()
    out_words = torch.empty((rg16_count, cc4_count, 320), dtype=torch.int32)
    out_scales = torch.empty((rg16_count, cc4_count, 32), dtype=torch.int32)

    try:
        lib = _build_or_load_lib()
        lib.st_swizzle_b5c_hmma(
            numbers_c.data_ptr(), scales_c.data_ptr(),
            rows, cols, out_words.data_ptr(), out_scales.data_ptr(),
        )
        return out_words, out_scales
    except RuntimeError:
        pass

    # Pure-PyTorch CPU fallback (exact bit-for-bit match to C++ swizzle_b5c_hmma).
    rows_pad = rg16_count * 16
    cols_pad = cc4_count * 128
    chunks_pad = cc4_count * 4

    pad_n = torch.zeros((rows_pad, cols_pad), dtype=torch.int16)
    pad_n[:rows, :cols] = numbers_c.to(torch.int16)
    pad_s = torch.zeros((rows_pad, chunks_pad), dtype=torch.float16)
    pad_s[:rows, :chunks] = scales_c

    # Scales: [rg16, cc4, 32] uint32 where lane=(grp<<2)|tg -> low=s[grp,tg], high=s[grp+8,tg].
    s_u16 = pad_s.view(torch.uint16).to(torch.int64).view(rg16_count, 2, 8, cc4_count, 4)
    # permute to [rg16, cc4, grp(8), tg(4)]
    s_lo = s_u16[:, 0].permute(0, 2, 1, 3).reshape(rg16_count, cc4_count, 32)
    s_hi = s_u16[:, 1].permute(0, 2, 1, 3).reshape(rg16_count, cc4_count, 32)
    out_scales.copy_((s_lo | (s_hi << 16)).to(torch.int32))

    # Weights: u in [0..31], shape [rg16, 2(lo/hi), 8(grp), cc4, 2(pair_of_chunks), 2(sub), 2(kh), 2(k8), 4(tg), 2(ev/od)]
    u = ((pad_n + 16) & 31).to(torch.int64).view(
        rg16_count, 2, 8, cc4_count, 2, 2, 2, 2, 4, 2
    )
    # Rearrange to [rg16, cc4, 2(c01/c23), grp(8), tg(4), 16(sub,kh,k8,lo/hi), 2(ev/od)]
    # Exact order in pack_two_chunks_dual: sub in 0..1, kh in 0..1, p in 0..3 where k8=(p>>1), r_hi=(p&1)
    u = u.permute(0, 3, 4, 2, 8, 5, 6, 7, 1, 9).reshape(rg16_count, cc4_count, 2, 32, 16, 2)
    u_ev = u[..., 0]
    u_od = u[..., 1]

    w = torch.zeros((rg16_count, cc4_count, 2, 32, 5), dtype=torch.int64)
    for idx16 in range(16):
        bitpos = idx16 * 5
        wi = bitpos >> 4
        bo = bitpos & 15
        ev = u_ev[..., idx16]
        od = u_od[..., idx16]
        w[..., wi] |= ((ev << bo) & 0xFFFF) | (((od << bo) & 0xFFFF) << 16)
        if bo + 5 > 16:
            sh = 16 - bo
            w[..., wi + 1] |= (ev >> sh) | ((od >> sh) << 16)

    out_words.zero_()
    out_words[:, :, 0:128].copy_(w[:, :, 0, :, 0:4].reshape(rg16_count, cc4_count, 128).to(torch.int32))
    out_words[:, :, 128:256].copy_(w[:, :, 1, :, 0:4].reshape(rg16_count, cc4_count, 128).to(torch.int32))
    w4_pair = torch.stack([w[:, :, 0, :, 4], w[:, :, 1, :, 4]], dim=-1).reshape(rg16_count, cc4_count, 64)
    out_words[:, :, 256:320].copy_(w4_pair.to(torch.int32))
    return out_words, out_scales


# Backward-compatible alias
swizzle_b5c_wave32 = swizzle_b5c_hmma


def swizzle_b5c_rg8(numbers: torch.Tensor, scales_f16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [rows, cols] int8 in [-16, 15] + [rows, cols/32] fp16 scales into [rg8, cc4] HMMA B-operand layout."""
    rows, cols = numbers.shape
    assert cols % 32 == 0, f"cols={cols} must be a multiple of 32"
    rg8_count = (rows + 7) // 8
    chunks = cols // 32
    cc4_count = (chunks + 3) // 4

    numbers_c = numbers.to(dtype=torch.int8, device="cpu").contiguous()
    scales_c = scales_f16.to(dtype=torch.float16, device="cpu").contiguous()
    out_words = torch.empty((rg8_count, cc4_count, 160), dtype=torch.int32)
    out_scales = torch.empty((rg8_count, cc4_count, 16), dtype=torch.int32)

    try:
        lib = _build_or_load_lib()
        lib.st_swizzle_b5c_rg8(
            numbers_c.data_ptr(), scales_c.data_ptr(),
            rows, cols, out_words.data_ptr(), out_scales.data_ptr(),
        )
        return out_words, out_scales
    except RuntimeError:
        pass

    # Pure-PyTorch CPU fallback (exact bit-for-bit match to C++ swizzle_b5c_rg8).
    rows_pad = rg8_count * 8
    cols_pad = cc4_count * 128
    chunks_pad = cc4_count * 4

    pad_n = torch.zeros((rows_pad, cols_pad), dtype=torch.int16)
    pad_n[:rows, :cols] = numbers_c.to(torch.int16)
    pad_s = torch.zeros((rows_pad, chunks_pad), dtype=torch.float16)
    pad_s[:rows, :chunks] = scales_c

    # Scales: [rg8, cc4, tg(4), sub(4)] -> low=s[2*tg, sub], high=s[2*tg+1, sub].
    s_u16 = pad_s.view(torch.uint16).to(torch.int64).view(rg8_count, 4, 2, cc4_count, 4)
    s_lo = s_u16[:, :, 0].permute(0, 2, 1, 3).reshape(rg8_count, cc4_count, 16)
    s_hi = s_u16[:, :, 1].permute(0, 2, 1, 3).reshape(rg8_count, cc4_count, 16)
    out_scales.copy_((s_lo | (s_hi << 16)).to(torch.int32))

    # Weights: [rg8, grp(8), cc4, sub(4), kh(2), k8(2), tg(4), 2(ev/od)]
    u = ((pad_n + 16) & 31).to(torch.int64).view(
        rg8_count, 8, cc4_count, 4, 2, 2, 4, 2
    )
    # Permute to [rg8, cc4, grp(8), tg(4), sub(4), kh(2), k8(2), 2(ev/od)]
    u = u.permute(0, 2, 1, 6, 3, 4, 5, 7).reshape(rg8_count, cc4_count, 32, 16, 2)
    u_ev = u[..., 0]
    u_od = u[..., 1]

    w = torch.zeros((rg8_count, cc4_count, 32, 5), dtype=torch.int64)
    for idx16 in range(16):
        bitpos = idx16 * 5
        wi = bitpos >> 4
        bo = bitpos & 15
        ev = u_ev[..., idx16]
        od = u_od[..., idx16]
        w[..., wi] |= ((ev << bo) & 0xFFFF) | (((od << bo) & 0xFFFF) << 16)
        if bo + 5 > 16:
            sh = 16 - bo
            w[..., wi + 1] |= (ev >> sh) | ((od >> sh) << 16)

    out_words.zero_()
    out_words[:, :, 0:128].copy_(w[:, :, :, 0:4].reshape(rg8_count, cc4_count, 128).to(torch.int32))
    out_words[:, :, 128:160].copy_(w[:, :, :, 4].reshape(rg8_count, cc4_count, 32).to(torch.int32))
    return out_words, out_scales


def swizzle_trellis_packed(planes_flat: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack [bits, eb, rows, cols/8] uint8 into cc2 vectorized [eb, rows/32, cols/64, bits*64] int32."""
    assert planes_flat.ndim == 4 and planes_flat.shape[0] == bits
    _, eb, rows, row_bytes = planes_flat.shape
    cols = row_bytes * 8
    assert rows % 32 == 0 and cols % 64 == 0
    rg_count = rows // 32
    cc2_count = cols // 64
    blk_words = bits * 64

    pf = planes_flat.to(dtype=torch.uint8, device="cpu").contiguous()
    out_words = torch.empty((eb, rg_count, cc2_count, blk_words), dtype=torch.int32)

    try:
        lib = _build_or_load_lib()
        lib.st_swizzle_trellis_packed(pf.data_ptr(), eb, rows, cols, bits, out_words.data_ptr())
        return out_words
    except RuntimeError:
        pass

    # Pure-PyTorch CPU fallback (exact bit-for-bit match to C++ swizzle_trellis_packed).
    pf_u32 = pf.view(bits, eb, rg_count, 32, cc2_count, 2, 4).to(torch.int64)
    pl = (
        (pf_u32[..., 0] << 24)
        | (pf_u32[..., 1] << 16)
        | (pf_u32[..., 2] << 8)
        | pf_u32[..., 3]
    )  # [bits, eb, rg, 32, cc2, 2]
    # Permute to [bits, eb, rg, cc2, 32, 2]
    pl = pl.permute(0, 1, 2, 4, 3, 5).contiguous()

    # Build per-chunk logical words w[0..bits-1] of shape [eb, rg, cc2, 32, 2]
    w_list = [pl[0]]
    if bits == 2:
        w_list.append(pl[1])
    elif bits == 3:
        c0 = torch.zeros_like(pl[0])
        c1 = torch.zeros_like(pl[0])
        for j in range(16):
            s = 31 - j
            c0 |= (((pl[1] >> s) & 1) | (((pl[2] >> s) & 1) << 1)) << (2 * j)
            s2 = 15 - j
            c1 |= (((pl[1] >> s2) & 1) | (((pl[2] >> s2) & 1) << 1)) << (2 * j)
        w_list.extend([c0, c1])
    elif bits == 4:
        ch = [
            (((pl[1] >> (31 - j)) & 1) | (((pl[2] >> (31 - j)) & 1) << 1) | (((pl[3] >> (31 - j)) & 1) << 2))
            for j in range(32)
        ]
        c0 = torch.zeros_like(pl[0])
        c1 = torch.zeros_like(pl[0])
        c2 = torch.zeros_like(pl[0])
        for k in range(10):
            c0 |= ch[k] << (3 * k)
            c1 |= ch[10 + k] << (3 * k)
            c2 |= ch[20 + k] << (3 * k)
        c0 |= (ch[30] & 3) << 30
        c1 |= ((ch[30] >> 2) & 1) << 30 | (ch[31] & 1) << 31
        c2 |= ((ch[31] >> 1) & 3) << 30
        w_list.extend([c0, c1, c2])
    else:
        for g in range(4):
            cg = torch.zeros_like(pl[0])
            for k in range(8):
                s = 31 - (g * 8 + k)
                ch_v = (
                    ((pl[1] >> s) & 1)
                    | (((pl[2] >> s) & 1) << 1)
                    | (((pl[3] >> s) & 1) << 2)
                    | (((pl[4] >> s) & 1) << 3)
                )
                cg |= ch_v << (4 * k)
            w_list.append(cg)

    # Pack into cc2 vectorized block layout:
    #   b=2: [lane*4] = {p0_0, p0_1, a_0, a_1}
    #   b=3: [lane*4] = {p0_0, p0_1, a_0, a_1}, [128+lane*2] = {b_0, b_1}
    #   b=4: [lane*8] = {p0_0, p0_1, a_0, a_1, b_0, b_1, c_0, c_1}
    #   b=5: [lane*4] = {p0_0, p0_1, a_0, a_1}, [128+lane*4] = {b_0, b_1, c_0, c_1}, [256+lane*2] = {d_0, d_1}
    out = torch.empty((eb, rg_count, cc2_count, blk_words), dtype=torch.int64)
    if bits == 2:
        out[:] = torch.cat([w_list[0], w_list[1]], dim=-1).reshape(eb, rg_count, cc2_count, 128)
    elif bits == 3:
        out[..., 0:128] = torch.cat([w_list[0], w_list[1]], dim=-1).reshape(eb, rg_count, cc2_count, 128)
        out[..., 128:192] = w_list[2].reshape(eb, rg_count, cc2_count, 64)
    elif bits == 4:
        out[:] = torch.cat([w_list[0], w_list[1], w_list[2], w_list[3]], dim=-1).reshape(eb, rg_count, cc2_count, 256)
    else:
        out[..., 0:128] = torch.cat([w_list[0], w_list[1]], dim=-1).reshape(eb, rg_count, cc2_count, 128)
        out[..., 128:256] = torch.cat([w_list[2], w_list[3]], dim=-1).reshape(eb, rg_count, cc2_count, 128)
        out[..., 256:320] = w_list[4].reshape(eb, rg_count, cc2_count, 64)
    out_words.copy_(out.to(torch.int32))
    return out_words


# ---------------------------------------------------------------------------
# GPU Execution Ops
# ---------------------------------------------------------------------------
def hip_host_device_ptr(pinned_tensor: torch.Tensor) -> int:
    """Resolve a zero-copy GPU-accessible device pointer for a pinned host tensor on ROCm."""
    lib = _build_or_load_lib()
    out = ctypes.c_void_p()
    rc = lib.st_hip_host_get_device_ptr(pinned_tensor.data_ptr(), ctypes.byref(out))
    if rc != 0 or not out.value:
        raise RuntimeError(f"st_hip_host_get_device_ptr failed with rc={rc}")
    return int(out.value)


def hip_embed_gather_bf16(
    table_dev_ptr: int,
    input_ids: torch.Tensor,
    vocab_size: int,
    hidden: int,
) -> torch.Tensor:
    """HIP-graph-safe zero-copy BF16 embedding gather directly from pinned host RAM."""
    lib = _build_or_load_lib()
    ids_flat = input_ids.reshape(-1)
    if ids_flat.dtype not in (torch.int32, torch.int64):
        ids_flat = ids_flat.to(torch.int64)
    if not ids_flat.is_contiguous():
        ids_flat = ids_flat.contiguous()
    n = int(ids_flat.numel())
    out = torch.empty((*input_ids.shape, hidden), dtype=torch.bfloat16, device=ids_flat.device)
    if n == 0:
        return out
    rc = lib.st_hip_embed_gather_bf16(
        table_dev_ptr,
        ids_flat.data_ptr(),
        1 if ids_flat.dtype == torch.int32 else 0,
        out.data_ptr(),
        n,
        int(vocab_size),
        int(hidden),
        _cuda_stream_ptr(ids_flat.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_hip_embed_gather_bf16 failed with rc={rc}")
    return out


def b5c_linear(
    words: torch.Tensor,
    scales: torch.Tensor,
    x: torch.Tensor,
    rows: int,
    *,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    softcap: float = 0.0,
    vocab_mask_from: int = 0,
    l2_pin: bool = False,
) -> torch.Tensor:
    lib = _build_or_load_lib()
    x_c = x.contiguous()
    B, cols = x_c.shape
    if out is None:
        out = torch.empty((B, rows), dtype=out_dtype, device=x_c.device)
    out_bf16_ptr = out.data_ptr() if out.dtype == torch.bfloat16 else 0
    out_f32_ptr = out.data_ptr() if out.dtype == torch.float32 else 0
    rc = lib.st_b5c_linear(
        words.data_ptr(), scales.data_ptr(), x_c.data_ptr(), 0, 0,
        out_bf16_ptr, out_f32_ptr, B, rows, cols, float(softcap), int(vocab_mask_from),
        1 if l2_pin else 0, _use_pdl(x_c.device), _cuda_stream_ptr(x_c.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_b5c_linear failed with rc={rc}")
    return out


def b5c_linear_rg8(
    words: torch.Tensor,
    scales: torch.Tensor,
    x: torch.Tensor,
    rows: int,
    *,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    softcap: float = 0.0,
    l2_pin: bool = False,
) -> torch.Tensor:
    lib = _build_or_load_lib()
    x_c = x.contiguous()
    B, cols = x_c.shape
    if out is None:
        out = torch.empty((B, rows), dtype=out_dtype, device=x_c.device)
    out_bf16_ptr = out.data_ptr() if out.dtype == torch.bfloat16 else 0
    out_f32_ptr = out.data_ptr() if out.dtype == torch.float32 else 0
    rc = lib.st_b5c_linear_rg8(
        words.data_ptr(), scales.data_ptr(), x_c.data_ptr(),
        out_bf16_ptr, out_f32_ptr, B, rows, cols, float(softcap),
        1 if l2_pin else 0, _use_pdl(x_c.device), _cuda_stream_ptr(x_c.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_b5c_linear_rg8 failed with rc={rc}")
    return out


def b5c_linear_rg8_sconv4_decode(
    words: torch.Tensor,
    scales: torch.Tensor,
    x: torch.Tensor,
    rows: int,
    *,
    sconv_weight: torch.Tensor,
    sconv_cache: torch.Tensor,
    indices: torch.Tensor,
    mask: torch.Tensor,
    track_mask: Optional[torch.Tensor] = None,
    track_indices: Optional[torch.Tensor] = None,
    sconv_scale: float = 0.4472135954999579,
    out: Optional[torch.Tensor] = None,
    l2_pin: bool = False,
) -> torch.Tensor:
    """Fused 1-launch `RG8 b5c_wo_ud + static W=4 attn_sconv (+ cache shift)` for decode."""
    lib = _build_or_load_lib()
    x_c = x.contiguous()
    B, cols = x_c.shape
    if out is None:
        out = torch.empty((B, rows), dtype=torch.bfloat16, device=x_c.device)
    w_bf16_ptr = sconv_weight.data_ptr() if sconv_weight.dtype == torch.bfloat16 else 0
    w_f32_ptr = sconv_weight.data_ptr() if sconv_weight.dtype == torch.float32 else 0
    rc = lib.st_b5c_linear_rg8_sconv4_decode(
        words.data_ptr(), scales.data_ptr(), x_c.data_ptr(),
        w_bf16_ptr, w_f32_ptr,
        int(sconv_weight.stride(0)), int(sconv_weight.stride(1)),
        sconv_cache.data_ptr(), int(sconv_cache.stride(0)), int(sconv_cache.stride(1)),
        indices.data_ptr(), mask.data_ptr(),
        track_mask.data_ptr() if track_mask is not None else 0,
        track_indices.data_ptr() if track_indices is not None else 0,
        float(sconv_scale), out.data_ptr(),
        B, rows, cols, 1 if l2_pin else 0, _use_pdl(x_c.device), _cuda_stream_ptr(x_c.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_b5c_linear_rg8_sconv4_decode failed with rc={rc}")
    return out


b5c_linear_sconv4_decode = b5c_linear_rg8_sconv4_decode


def b5c_linear_rg16_sconv4_decode(
    words: torch.Tensor,
    scales: torch.Tensor,
    x: torch.Tensor,
    rows: int,
    *,
    sconv_weight: torch.Tensor,
    sconv_cache: torch.Tensor,
    indices: torch.Tensor,
    mask: torch.Tensor,
    track_mask: Optional[torch.Tensor],
    track_indices: Optional[torch.Tensor],
    sconv_scale: float,
    out: Optional[torch.Tensor] = None,
    l2_pin: bool = False,
) -> torch.Tensor:
    """1-launch fused `rg16` b5c `wo_ud` + static `W=4` `attn_sconv` for `B <= 16` decode."""
    x2 = x.reshape(-1, x.shape[-1])
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    B, cols = x2.shape
    if out is None:
        out = torch.empty((B, rows), dtype=torch.bfloat16, device=x2.device)
    sw_bf16 = sconv_weight.data_ptr() if sconv_weight.dtype == torch.bfloat16 else 0
    sw_f32 = sconv_weight.data_ptr() if sconv_weight.dtype == torch.float32 else 0
    idx_c = indices if (indices.dtype == torch.int64 and indices.is_contiguous()) else indices.to(torch.int64).contiguous()
    msk_c = mask if (mask.dtype in (torch.bool, torch.uint8) and mask.is_contiguous()) else mask.to(torch.uint8).contiguous()
    tmsk_c = None if track_mask is None else (track_mask if (track_mask.dtype in (torch.bool, torch.uint8) and track_mask.is_contiguous()) else track_mask.to(torch.uint8).contiguous())
    tidx_c = None if track_indices is None else (track_indices if (track_indices.dtype == torch.int64 and track_indices.is_contiguous()) else track_indices.to(torch.int64).contiguous())
    lib = _build_or_load_lib()
    rc = lib.st_b5c_linear_rg16_sconv4_decode(
        words.data_ptr(), scales.data_ptr(), x2.data_ptr(),
        sw_bf16, sw_f32, int(sconv_weight.stride(0)), int(sconv_weight.stride(1)),
        sconv_cache.data_ptr(), int(sconv_cache.stride(0)), int(sconv_cache.stride(1)),
        idx_c.data_ptr(), msk_c.data_ptr(),
        0 if tmsk_c is None else tmsk_c.data_ptr(),
        0 if tidx_c is None else tidx_c.data_ptr(),
        float(sconv_scale), out.data_ptr(),
        int(B), int(rows), int(cols),
        1 if l2_pin else 0, _use_pdl(x2.device), _cuda_stream_ptr(x2.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_b5c_linear_rg16_sconv4_decode failed with rc={rc}")
    return out.view(*x.shape[:-1], rows)


def b5c_kvqr_3src(
    words: torch.Tensor,
    scales: torch.Tensor,
    sink_weight: Optional[torch.Tensor],
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_q: torch.Tensor,
    *,
    k_rg16: int,
    v_rg16: int,
    b5c_rg16: int,
    out: Optional[torch.Tensor] = None,
    l2_pin: bool = False,
) -> torch.Tensor:
    lib = _build_or_load_lib()
    xk = x_k.contiguous()
    xv = xk if x_v is x_k else x_v.contiguous()
    xq = xk if x_q is x_k else x_q.contiguous()
    B, cols = xq.shape
    sink_rows = int(sink_weight.shape[0]) if sink_weight is not None else 0
    total_rows = b5c_rg16 * 16 + sink_rows
    if out is None:
        out = torch.empty((B, total_rows), dtype=torch.bfloat16, device=xq.device)
    sink_c = sink_weight.contiguous() if sink_weight is not None else None
    sink_ptr = sink_c.data_ptr() if sink_c is not None else 0
    rc = lib.st_b5c_kvqr_3src(
        words.data_ptr(), scales.data_ptr(), sink_ptr,
        xk.data_ptr(), xv.data_ptr(), xq.data_ptr(),
        0, 0, out.data_ptr(),
        B, cols, k_rg16, v_rg16, b5c_rg16, sink_rows,
        1 if l2_pin else 0, _use_pdl(xq.device), _cuda_stream_ptr(xq.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_b5c_kvqr_3src failed with rc={rc}")
    return out


def _try_draft_add_rmsnorm(x, residual, weight, eps):
    """In-place FlashInfer contract. A layout miss must not allocate a copy."""
    if (x.ndim != 2 or not 1 <= x.shape[0] <= 16 or x.shape[1] != 2304
            or residual.shape != x.shape or weight.shape != (2304,) or not x.is_cuda
            or x.device != residual.device or x.device != weight.device
            or x.dtype != torch.bfloat16 or residual.dtype != x.dtype or weight.dtype != x.dtype
            or not x.is_contiguous() or not residual.is_contiguous() or not weight.is_contiguous()):
        return False
    xp, rp, wp = x.data_ptr(), residual.data_ptr(), weight.data_ptr()
    size, wsize = x.nbytes, weight.nbytes
    if ((xp | rp | wp) & 15 or abs(xp - rp) < size
            or xp - wsize < wp < xp + size or rp - wsize < wp < rp + size):
        return False
    rc = _build_or_load_lib().st_fused_add_rmsnorm_bf16(
        xp, rp, wp, eps, x.shape[0], _use_pdl(x.device), _cuda_stream_ptr(x.device),
    )
    if rc:
        raise RuntimeError(f"st_fused_add_rmsnorm_bf16 failed with rc={rc}")
    return True


def inkling2_fused_gate_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    route_scale: float,
    *,
    verify: bool = False,
    oct_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-launch Inkling2Gate (`router_linear + sigmoid + bias + top-8 + logsigmoid_renorm8`)."""
    lib = _build_or_load_lib()
    xc = x.contiguous()
    wc = weight.contiguous()
    B = int(xc.shape[0])
    scratch = get_scratch(xc.device)
    gate_logits, gate_cnt = scratch.ensure_gate_scratch(B)
    ids = scratch.vb8_topk_ids[:B] if verify else torch.empty((B, 8), dtype=torch.int32, device=xc.device)
    weights = scratch.vb8_topk_weights[:B] if verify else torch.empty((B, 8), dtype=torch.float32, device=xc.device)
    bias_c = bias.contiguous() if bias is not None else None
    bias_ptr = bias_c.data_ptr() if bias_c is not None else 0
    fn = lib.st_inkling2_fused_gate_topk
    extra = ()
    if oct_mode:
        if not verify or not x.is_contiguous() or oct_mode not in (1, 2) or not 2 <= B <= 8:
            raise ValueError("OCT gate requires contiguous verify input, B=2..8 and mode 1 or 2")
        fn = lib.st_gate_topk_and_build_oct_plan
        extra = (scratch.moe_dedup.data_ptr(), oct_mode)
    rc = fn(
        xc.data_ptr(), wc.data_ptr(), bias_ptr,
        gate_logits.data_ptr(), gate_cnt.data_ptr(),
        ids.data_ptr(), weights.data_ptr(),
        float(route_scale), B, *extra, _use_pdl(xc.device), _cuda_stream_ptr(xc.device),
    )
    if rc != 0:
        raise RuntimeError(f"{fn.__name__} failed with rc={rc}")
    return weights, ids


def compute_tq_splits(num_q_tokens: int, max_seq_len: int, sm_count: int) -> int:
    """Choose SM-aware KV split count for glob8_k4_v3_pk8 attention.

    Low-M (B <= 4): GROUP=1 (24 head blocks; 4.3 MB KV fits in 128 MB L2 -> 4-5 CTAs/SM).
    Batched (B >= 5): GROUP=3 (8 head blocks -> reads each KV byte once from GDDR7).
    """
    if max_seq_len <= 64:
        return 1
    max_tiles = max(1, (max_seq_len + 31) // 32)
    use_group1 = num_q_tokens <= 4
    head_blocks = 24 if use_group1 else 8
    base_ctas = num_q_tokens * head_blocks
    target_ctas = max(sm_count * 4, 128) if _is_hip() else max(sm_count * 4, 384)
    needed = max(1, (target_ctas + base_ctas - 1) // base_ctas)
    if max_seq_len >= 65536:
        needed = max(needed, 8)
    return max(1, min(needed, max_tiles, 16 if _is_hip() else 64))


def tq_store_slots(
    k: torch.Tensor,
    v: torch.Tensor,
    out_cache_loc: torch.Tensor,
    positions: torch.Tensor,
    signs: torch.Tensor,
    tq_words: torch.Tensor,
    tq_scales: torch.Tensor,
    loc_to_pk: Optional[torch.Tensor] = None,
    pk_bitmap: Optional[torch.Tensor] = None,
    pk_hint: Optional[torch.Tensor] = None,
    pk_k_rot: Optional[torch.Tensor] = None,
    pk_v_rot: Optional[torch.Tensor] = None,
    pk_cap: int = 0,
    manage_pk: bool = False,
) -> None:
    lib = _build_or_load_lib()
    kc = k.contiguous()
    vc = v.contiguous()
    loc_c = out_cache_loc.to(dtype=torch.int64).contiguous()
    pos_c = positions.to(dtype=torch.int64).contiguous()
    rc = lib.st_tq_store_slots(
        kc.data_ptr(), vc.data_ptr(), loc_c.data_ptr(), pos_c.data_ptr(),
        signs.data_ptr(), tq_words.data_ptr(), tq_scales.data_ptr(),
        loc_to_pk.data_ptr() if loc_to_pk is not None else 0,
        pk_bitmap.data_ptr() if pk_bitmap is not None else 0,
        pk_hint.data_ptr() if pk_hint is not None else 0,
        pk_k_rot.data_ptr() if pk_k_rot is not None else 0,
        pk_v_rot.data_ptr() if pk_v_rot is not None else 0,
        int(pk_cap), 1 if manage_pk else 0,
        int(kc.shape[0]), _use_pdl(kc.device), _cuda_stream_ptr(kc.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_tq_store_slots failed with rc={rc}")


def tq_attn_gqa3(
    q: torch.Tensor,
    tq_words: torch.Tensor,
    tq_scales: torch.Tensor,
    req_to_token: torch.Tensor,
    query_req_idx: torch.Tensor,
    query_pos: torch.Tensor,
    query_seq_len: torch.Tensor,
    signs: torch.Tensor,
    rel_bias: torch.Tensor,
    sinks: torch.Tensor,
    gate: torch.Tensor,
    *,
    num_splits: int = 1,
    loc_to_pk: Optional[torch.Tensor] = None,
    pk_k_rot: Optional[torch.Tensor] = None,
    pk_v_rot: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    lib = _build_or_load_lib()
    qc = q.contiguous()
    num_q = int(qc.shape[0])
    if out is None:
        out = torch.empty((num_q, 24, 128), dtype=torch.bfloat16, device=qc.device)
    scratch = get_scratch(qc.device)
    if num_splits > 1:
        pm, pl, po, cnt = scratch.ensure_tq_parts(num_q, num_splits)
        pm_ptr, pl_ptr, po_ptr, cnt_ptr = pm.data_ptr(), pl.data_ptr(), po.data_ptr(), cnt.data_ptr()
    else:
        pm_ptr = pl_ptr = po_ptr = cnt_ptr = 0

    req_c = query_req_idx.to(dtype=torch.int32).contiguous()
    pos_c = query_pos.to(dtype=torch.int64).contiguous()
    sl_c = query_seq_len.to(dtype=torch.int32).contiguous()
    rel_c = rel_bias.contiguous()
    sinks_c = sinks.contiguous()
    gate_c = gate.contiguous()

    rc = lib.st_tq_attn_gqa3(
        qc.data_ptr(), tq_words.data_ptr(), tq_scales.data_ptr(),
        req_to_token.data_ptr(),
        req_c.data_ptr(),
        pos_c.data_ptr(),
        sl_c.data_ptr(),
        signs.data_ptr(),
        loc_to_pk.data_ptr() if loc_to_pk is not None else 0,
        pk_k_rot.data_ptr() if pk_k_rot is not None else 0,
        pk_v_rot.data_ptr() if pk_v_rot is not None else 0,
        rel_c.data_ptr(),
        sinks_c.data_ptr(),
        gate_c.data_ptr(),
        pm_ptr, pl_ptr, po_ptr, cnt_ptr, out.data_ptr(),
        num_q, int(req_to_token.shape[1]), int(num_splits),
        _use_pdl(qc.device), _cuda_stream_ptr(qc.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_tq_attn_gqa3 failed with rc={rc}")
    return out


def trellis_moe_forward(
    gu_metas: torch.Tensor,
    dn_metas: torch.Tensor,
    tbl2_f32: torch.Tensor,
    tbl3_f32: torch.Tensor,
    tbl4_f32: torch.Tensor,
    tbl5_f32: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    h4_tables: Optional[torch.Tensor] = None,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    combine: bool = True,
) -> torch.Tensor:
    """Run mixed-bit Trellis MoE (GU + capped-SwiGLU + DN [+ optional top-K combine])."""
    lib = _build_or_load_lib()
    xc = x.contiguous()
    ids_c = topk_ids.to(dtype=torch.int32).contiguous()
    w_c = topk_weights.to(dtype=torch.float32).contiguous()
    B = int(xc.shape[0])
    if h4_tables is None:
        h4_tables = _get_or_build_h4_tables(tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32)

    scratch = get_scratch(xc.device)
    act = scratch.ensure_moe_act(min(B, _MOE_CHUNK_TOKENS) * 8)
    routed = torch.empty((B * 8, 2304), dtype=torch.bfloat16, device=xc.device)
    out = torch.empty((B, 2304), dtype=torch.bfloat16, device=xc.device) if combine else None
    dedup_ptr = scratch.ensure_moe_dedup(int(lib.st_trellis_dedup_plan_bytes())).data_ptr()

    rc = lib.st_trellis_moe_forward(
        gu_metas.data_ptr(), dn_metas.data_ptr(), h4_tables.data_ptr(),
        tbl2_f32.data_ptr(), tbl3_f32.data_ptr(), tbl4_f32.data_ptr(), tbl5_f32.data_ptr(),
        xc.data_ptr(), ids_c.data_ptr(), w_c.data_ptr(),
        act.data_ptr(), routed.data_ptr(),
        out.data_ptr() if out is not None else 0,
        dedup_ptr, B, float(gate_cap), float(up_cap),
        1 if combine else 0,
        _exact_f32_trellis_tables(),
        _b3_scalar_mode(),
        _use_pdl(xc.device), _cuda_stream_ptr(xc.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_trellis_moe_forward failed with rc={rc}")
    return out if combine else routed


def trellis_moe_decode_fused_sconv4(
    gu_metas: torch.Tensor,
    dn_metas: torch.Tensor,
    h4_tables: torch.Tensor,
    tbl2_f32: torch.Tensor,
    tbl3_f32: torch.Tensor,
    tbl4_f32: torch.Tensor,
    tbl5_f32: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    sconv_weight: torch.Tensor,
    sconv_cache: torch.Tensor,
    indices: torch.Tensor,
    mask: torch.Tensor,
    track_mask: Optional[torch.Tensor],
    track_indices: Optional[torch.Tensor],
    sconv_scale: float,
    attention: torch.Tensor,
    partial: Optional[torch.Tensor],
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Fused S=1..8 decode Trellis MoE (`GU+SwiGLU` + `DN+combine+mlp_sconv+residual`)."""
    lib = _build_or_load_lib()
    xc = x.contiguous()
    ids_c = topk_ids.to(dtype=torch.int32).contiguous()
    w_c = topk_weights.to(dtype=torch.float32).contiguous()
    att_c = attention.contiguous()
    part_c = partial.contiguous() if partial is not None else None
    B = int(xc.shape[0])

    scratch = get_scratch(xc.device)
    act = scratch.ensure_moe_act(B * 8)
    dn_part, dn_cnt = scratch.ensure_moe_dn_fused(max(16, B))
    use_persistent = (
        B == 1
        and os.environ.get("SGLANG_TRELLIS_DISABLE_PERSISTENT_MOE", "1") != "1"
    )
    slot_bar_ptr = scratch.ensure_moe_slot_bar().data_ptr() if use_persistent else 0
    dedup_ptr = scratch.ensure_moe_dedup(int(lib.st_trellis_dedup_plan_bytes())).data_ptr()
    out_res = torch.empty((B, 2304), dtype=torch.bfloat16, device=xc.device)

    w_bf16_ptr = sconv_weight.data_ptr() if sconv_weight.dtype == torch.bfloat16 else 0
    w_f32_ptr = sconv_weight.data_ptr() if sconv_weight.dtype == torch.float32 else 0
    rc = lib.st_trellis_moe_decode_fused_sconv4(
        gu_metas.data_ptr(), dn_metas.data_ptr(), h4_tables.data_ptr(),
        tbl2_f32.data_ptr(), tbl3_f32.data_ptr(), tbl4_f32.data_ptr(), tbl5_f32.data_ptr(),
        xc.data_ptr(), ids_c.data_ptr(), w_c.data_ptr(),
        act.data_ptr(), dn_part.data_ptr(), dn_cnt.data_ptr(), slot_bar_ptr, dedup_ptr,
        w_bf16_ptr, w_f32_ptr,
        int(sconv_weight.stride(0)), int(sconv_weight.stride(1)),
        sconv_cache.data_ptr(), int(sconv_cache.stride(0)), int(sconv_cache.stride(1)),
        indices.data_ptr(), mask.data_ptr(),
        track_mask.data_ptr() if track_mask is not None else 0,
        track_indices.data_ptr() if track_indices is not None else 0,
        float(sconv_scale),
        att_c.data_ptr(), part_c.data_ptr() if part_c is not None else 0,
        out_res.data_ptr(),
        B, float(gate_cap), float(up_cap),
        _exact_f32_trellis_tables(),
        _b3_scalar_mode(),
        _use_pdl(xc.device), _cuda_stream_ptr(xc.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_trellis_moe_decode_fused_sconv4 failed with rc={rc}")
    return out_res


def compute_swa_splits(B: int, sm_count: int) -> int:
    """Choose SM-aware KV splits for 1-launch GROUP=3 sliding SWA decode (8 KV heads/tok)."""
    if B <= 0:
        return 1
    env = os.environ.get("SGLANG_TRELLIS_SWA_DECODE_SPLITS")
    if env:
        return max(1, min(int(env), 64))
    if _is_hip():
        target_ctas = max(sm_count * 2, 64)
        base_ctas = B * 8
        splits = max(1, (target_ctas + base_ctas - 1) // base_ctas)
        return max(1, min(splits, 16))
    if B == 1:
        return 16
    target_ctas = max(sm_count, 160)
    base_ctas = B * 8
    splits = max(1, (target_ctas + base_ctas - 1) // base_ctas)
    return max(1, min(splits, 24))


def swa_verify_fused_gqa3(
    projected, *, k_sconv_w, v_sconv_w, k_sconv_cache, v_sconv_cache,
    sconv_indices, sconv_mask, k_window, v_window, window_rows, q_scale, r_scale,
    rel_proj_T, k_cache, v_cache, page_size, page_table, seq_lens, write_locs,
    softmax_scale, qk_threshold, rel_threshold, clip_eps, norm_eps, window_size,
):
    """Single-request verify. Inputs validated by the hook; output aliases per-device scratch."""
    dev = projected.device
    tokens = projected.shape[0]
    scratch = get_scratch(dev)
    out = scratch.vb8_attn_out[:tokens]
    # Cap the grid at one wave of KV-head CTAs. The actual length stays on device.
    sms = _CACHED_CAPS.get(dev.index or 0, (128,))[0]
    default_splits = "4" if (_is_hip() and sms <= 48) else "8"
    splits = int(os.environ.get("SGLANG_TRELLIS_SWA_VERIFY_SPLITS", default_splits))
    rc = _build_or_load_lib().st_swa_verify_fused_gqa3(
        projected.data_ptr(), projected.stride(0),
        k_sconv_w.data_ptr(), v_sconv_w.data_ptr(), *k_sconv_w.stride(), k_sconv_w.dtype == torch.float32,
        k_sconv_cache.data_ptr(), v_sconv_cache.data_ptr(), *k_sconv_cache.stride()[:2],
        sconv_indices.data_ptr(), sconv_mask.data_ptr(), k_window.data_ptr(), v_window.data_ptr(),
        *k_window.stride()[:3], *v_window.stride()[:3], window_rows.data_ptr() if window_rows is not None else 0,
        q_scale.data_ptr(), r_scale.data_ptr(), q_scale.dtype == torch.float32, rel_proj_T.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(), page_size, page_table.data_ptr(), page_table.stride(0),
        seq_lens.data_ptr(), write_locs.data_ptr(), write_locs.dtype == torch.int32,
        softmax_scale, qk_threshold, rel_threshold, clip_eps, norm_eps, window_size,
        scratch.swa_part_o.data_ptr(), scratch.swa_part_m.data_ptr(), scratch.swa_part_l.data_ptr(),
        scratch.swa_split_cnt.data_ptr(), out.data_ptr(), tokens, max(1, min(64, splits)),
        _use_pdl(dev), _cuda_stream_ptr(dev),
    )
    if rc:
        raise RuntimeError(f"st_swa_verify_fused_gqa3 failed with rc={rc}")
    return out


def swa_decode_fused_gqa3(
    projected: torch.Tensor,
    *,
    k_sconv_w: torch.Tensor,
    v_sconv_w: torch.Tensor,
    k_sconv_cache: torch.Tensor,
    v_sconv_cache: torch.Tensor,
    sconv_indices: torch.Tensor,
    sconv_mask: torch.Tensor,
    track_mask: Optional[torch.Tensor],
    track_indices: Optional[torch.Tensor],
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    rel_proj_T: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_size: int,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    write_locs: torch.Tensor,
    softmax_scale: float,
    qk_threshold: float,
    rel_threshold: float,
    clip_eps: float,
    norm_eps: float,
    window_size: int,
    num_splits: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """1-Launch fused GROUP=3 Sliding SWA decode (`prologue + kv_store + attn + combine + gate + sink`)."""
    lib = _build_or_load_lib()
    proj_c = projected if (projected.ndim == 2 and projected.stride(1) == 1) else projected.contiguous()
    B = int(proj_c.shape[0])
    dev = proj_c.device
    if num_splits is None:
        dev_idx = dev.index or 0
        caps = _CACHED_CAPS.get(dev_idx)
        sm_count = caps[0] if caps is not None else int(query_device_caps(dev)["sm_count"])
        num_splits = compute_swa_splits(B, sm_count)
    if out is None:
        out = torch.empty((B, 3072), dtype=torch.bfloat16, device=dev)
    scratch = get_scratch(dev)
    if num_splits > 1:
        part_o, part_m, part_l, split_cnt = scratch.ensure_swa_parts(max(B, 8), max(num_splits, 24))
        po_ptr, pm_ptr, pl_ptr, cnt_ptr = (
            part_o.data_ptr(), part_m.data_ptr(), part_l.data_ptr(), split_cnt.data_ptr(),
        )
    else:
        po_ptr = pm_ptr = pl_ptr = cnt_ptr = 0

    if page_size == -1:
        pt_c = page_table if (page_table.ndim == 1 and page_table.is_contiguous() and page_table.dtype == torch.int64) else page_table.to(dtype=torch.int64).contiguous()
        pt_stride = 0
    else:
        pt_c = page_table if (page_table.ndim == 2 and page_table.stride(1) == 1 and page_table.dtype == torch.int32) else page_table.to(dtype=torch.int32).contiguous()
        pt_stride = int(pt_c.stride(0))
    sl_c = seq_lens if (seq_lens.is_contiguous() and seq_lens.dtype == torch.int32) else seq_lens.to(dtype=torch.int32).contiguous()
    wl_c = write_locs if (write_locs.is_contiguous() and write_locs.dtype in (torch.int32, torch.int64)) else write_locs.to(dtype=torch.int64).contiguous()
    wl_is_i32 = 1 if wl_c.dtype == torch.int32 else 0
    w_is_f32 = 1 if k_sconv_w.dtype == torch.float32 else 0
    scale_is_f32 = 1 if q_scale.dtype == torch.float32 else 0
    q_scale_c = q_scale.contiguous()
    r_scale_c = r_scale.contiguous()

    rc = lib.st_swa_decode_fused_gqa3(
        proj_c.data_ptr(), int(proj_c.stride(0)),
        k_sconv_w.data_ptr(), v_sconv_w.data_ptr(),
        int(k_sconv_w.stride(0)), int(k_sconv_w.stride(1)), w_is_f32,
        k_sconv_cache.data_ptr(), v_sconv_cache.data_ptr(),
        int(k_sconv_cache.stride(0)), int(k_sconv_cache.stride(1)),
        sconv_indices.data_ptr(), sconv_mask.data_ptr(),
        track_mask.data_ptr() if track_mask is not None else 0,
        track_indices.data_ptr() if track_indices is not None else 0,
        q_scale_c.data_ptr(), r_scale_c.data_ptr(), scale_is_f32,
        rel_proj_T.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(), int(page_size),
        pt_c.data_ptr(), pt_stride,
        sl_c.data_ptr(), wl_c.data_ptr(), wl_is_i32,
        float(softmax_scale), float(qk_threshold), float(rel_threshold),
        float(clip_eps), float(norm_eps), int(window_size),
        po_ptr, pm_ptr, pl_ptr, cnt_ptr, out.data_ptr(),
        B, int(num_splits), _use_pdl(dev), _cuda_stream_ptr(dev),
    )
    if rc != 0:
        raise RuntimeError(f"st_swa_decode_fused_gqa3 failed with rc={rc}")
    return out


def attn_res_norm_gate_topk_b1(
    blocks: list[torch.Tensor],
    partial: torch.Tensor,
    addend: Optional[torch.Tensor],
    mlp_q: torch.Tensor,
    norm_w: torch.Tensor,
    gate_w: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    *,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
    route_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-Launch fused B=1 Non-Loop Pre-MLP AttnRes+RMSNorm + Router + Top-8."""
    lib = _build_or_load_lib()
    n_stack = len(blocks)
    blks_c = [b.contiguous() for b in blocks]
    ptrs = [b.data_ptr() for b in blks_c]
    while len(ptrs) < 4:
        ptrs.append(0)
    part_c = partial.contiguous()
    dev = part_c.device
    add_c = addend.contiguous() if addend is not None else None
    add_ptr = add_c.data_ptr() if add_c is not None else 0
    mlp_q_c = mlp_q.contiguous()
    norm_w_c = norm_w.contiguous()
    gate_w_c = gate_w.contiguous()
    gate_b_c = gate_bias.contiguous() if gate_bias is not None else None
    scratch = get_scratch(dev)
    gate_logits, gate_cnt = scratch.ensure_gate_scratch(16)
    _, _, _, _, _, _, _, out_mlp_in, out_w, out_ids = scratch.ensure_ctrl_b1()

    rc = lib.st_attn_res_norm_gate_topk_b1(
        ptrs[0], ptrs[1], ptrs[2], ptrs[3], n_stack,
        part_c.data_ptr(), add_ptr,
        mlp_q_c.data_ptr(),
        norm_w_c.data_ptr(),
        gate_w_c.data_ptr(),
        gate_b_c.data_ptr() if gate_b_c is not None else 0,
        float(eps), float(norm_eps), float(route_scale),
        out_mlp_in.data_ptr(), gate_logits.data_ptr(), gate_cnt.data_ptr(),
        out_w.data_ptr(), out_ids.data_ptr(),
        _use_pdl(dev), _cuda_stream_ptr(dev),
    )
    if rc != 0:
        raise RuntimeError(f"st_attn_res_norm_gate_topk_b1 failed with rc={rc}")
    return out_mlp_in, out_w, out_ids


def loop_pre_attn_fused_b1(
    blocks: list[torch.Tensor],
    partial: torch.Tensor,
    attn_q: torch.Tensor,
    prev_blocks: list[torch.Tensor],
    cross_q: torch.Tensor,
    ctrl_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    norm_w: torch.Tensor,
    *,
    is_local: bool,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """1-Launch fused B=1 Loop-Core Pre-Attn Controller (192 co-resident CTAs, 4 -> 1 launch).

    Returns `(out_qkv [3, 1, 2304] BF16, mlp_msg [1, 2304] FP32)`, or `None` if the GPU cannot
    co-reside 192 CTAs (clean fallback to SGLang `norm_ctrl_sm120`).
    """
    lib = _build_or_load_lib()
    n_stack = len(blocks)
    blks_c = [b.contiguous() for b in blocks]
    ptrs = [b.data_ptr() for b in blks_c]
    while len(ptrs) < 3:
        ptrs.append(0)
    part_c = partial.contiguous()
    dev = part_c.device
    down, gain, forget = ctrl_weights
    attn_q_c = attn_q.contiguous()
    pb0_c = prev_blocks[0].contiguous()
    pb1_c = prev_blocks[1].contiguous()
    cross_q_c = cross_q.contiguous()
    down_c = down.contiguous()
    gain_c = gain.contiguous()
    forget_c = forget.contiguous()
    norm_w_c = norm_w.contiguous()
    scratch = get_scratch(dev)
    mix_f32, msg_f32, h_bf16, merged_f32, sq_part, ctrl_bar, attn_out, _, _, _ = scratch.ensure_ctrl_b1()

    rc = lib.st_loop_pre_attn_fused_b1(
        ptrs[0], ptrs[1], ptrs[2], n_stack,
        part_c.data_ptr(),
        attn_q_c.data_ptr(),
        pb0_c.data_ptr(),
        pb1_c.data_ptr(),
        cross_q_c.data_ptr(),
        down_c.data_ptr(),
        gain_c.data_ptr(),
        forget_c.data_ptr(),
        norm_w_c.data_ptr(),
        1 if is_local else 0,
        float(eps), float(norm_eps),
        mix_f32.data_ptr(), msg_f32.data_ptr(), h_bf16.data_ptr(),
        merged_f32.data_ptr(), sq_part.data_ptr(), ctrl_bar.data_ptr(),
        attn_out.data_ptr(),
        _use_pdl(dev), _cuda_stream_ptr(dev),
    )
    if rc == -50:
        return None
    if rc != 0:
        raise RuntimeError(f"st_loop_pre_attn_fused_b1 failed with rc={rc}")
    return attn_out, msg_f32[3:4]


def loop_pre_mlp_gate_topk_fused_b1(
    blocks: list[torch.Tensor],
    partial: torch.Tensor,
    addend: Optional[torch.Tensor],
    mlp_q: torch.Tensor,
    mlp_msg_f32: torch.Tensor,
    ctrl_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    norm_w: torch.Tensor,
    gate_w: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    *,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
    route_scale: float = 1.0,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """1-Launch fused B=1 Loop-Core Pre-MLP Controller + Router + Top-8 (128 CTAs, 5 -> 1 launch).

    Returns `(mlp_input [1, 2304] BF16, topk_weights [1, 8] FP32, topk_ids [1, 8] int32)`,
    or `None` if the GPU cannot co-reside 128 CTAs.
    """
    lib = _build_or_load_lib()
    n_stack = len(blocks)
    blks_c = [b.contiguous() for b in blocks]
    ptrs = [b.data_ptr() for b in blks_c]
    while len(ptrs) < 3:
        ptrs.append(0)
    part_c = partial.contiguous()
    dev = part_c.device
    add_c = addend.contiguous() if addend is not None else None
    add_ptr = add_c.data_ptr() if add_c is not None else 0
    down, gain, forget = ctrl_weights
    w_down_mlp = (down[3] if down.shape[0] == 4 else down[0]).contiguous()
    w_gain_mlp = (gain[3] if gain.shape[0] == 4 else gain[0]).contiguous()
    w_forget_mlp = (forget[3] if forget.shape[0] == 4 else forget[0]).contiguous()
    mlp_q_c = mlp_q.contiguous()
    mlp_msg_c = mlp_msg_f32.contiguous()
    norm_w_c = norm_w.contiguous()
    gate_w_c = gate_w.contiguous()
    gate_b_c = gate_bias.contiguous() if gate_bias is not None else None

    scratch = get_scratch(dev)
    gate_logits, _ = scratch.ensure_gate_scratch(16)
    mix_f32, _, _, merged_f32, sq_part, ctrl_bar, _, out_mlp_in, out_w, out_ids = scratch.ensure_ctrl_b1()
    mlp_bar_ptr = ctrl_bar.data_ptr() + 6 * 4  # ctrl_bar[6..8]

    rc = lib.st_loop_pre_mlp_gate_topk_fused_b1(
        ptrs[0], ptrs[1], ptrs[2], n_stack,
        part_c.data_ptr(), add_ptr,
        mlp_q_c.data_ptr(),
        mlp_msg_c.data_ptr(),
        w_down_mlp.data_ptr(),
        w_gain_mlp.data_ptr(),
        w_forget_mlp.data_ptr(),
        norm_w_c.data_ptr(),
        gate_w_c.data_ptr(),
        gate_b_c.data_ptr() if gate_b_c is not None else 0,
        float(eps), float(norm_eps), float(route_scale),
        mix_f32.data_ptr(), merged_f32.data_ptr(), sq_part.data_ptr(),
        mlp_bar_ptr, gate_logits.data_ptr(),
        out_mlp_in.data_ptr(), out_w.data_ptr(), out_ids.data_ptr(),
        _use_pdl(dev), _cuda_stream_ptr(dev),
    )
    if rc == -50:
        return None
    if rc != 0:
        raise RuntimeError(f"st_loop_pre_mlp_gate_topk_fused_b1 failed with rc={rc}")
    return out_mlp_in, out_w, out_ids


class Sconv4VerifyArgs(ctypes.Structure):
    _fields_ = [
        ("weight_bf16", ctypes.c_void_p),
        ("weight_f32", ctypes.c_void_p),
        ("sw0", ctypes.c_int64),
        ("sw1", ctypes.c_int64),
        ("cache_bf16", ctypes.c_void_p),
        ("sc0", ctypes.c_int64),
        ("sc1", ctypes.c_int64),
        ("indices", ctypes.c_void_p),
        ("mask", ctypes.c_void_p),
        ("window_bf16", ctypes.c_void_p),
        ("swb", ctypes.c_int64),
        ("swt", ctypes.c_int64),
        ("sww", ctypes.c_int64),
        ("window_rows", ctypes.c_void_p),
        ("scale", ctypes.c_float),
    ]


class TqVerifyArgs(ctypes.Structure):
    _fields_ = [
        ("projected", ctypes.c_void_p),
        ("proj_stride", ctypes.c_int),
        ("src_k", ctypes.c_void_p),
        ("src_v", ctypes.c_void_p),
        ("k_wproj", ctypes.c_void_p),
        ("v_wproj", ctypes.c_void_p),
        ("k_static_w", ctypes.c_void_p),
        ("v_static_w", ctypes.c_void_p),
        ("sw0", ctypes.c_int64),
        ("sw1", ctypes.c_int64),
        ("w_is_f32", ctypes.c_int),
        ("k_sconv_cache", ctypes.c_void_p),
        ("v_sconv_cache", ctypes.c_void_p),
        ("sc0", ctypes.c_int64),
        ("sc1", ctypes.c_int64),
        ("sconv_indices", ctypes.c_void_p),
        ("sconv_mask", ctypes.c_void_p),
        ("k_window", ctypes.c_void_p),
        ("v_window", ctypes.c_void_p),
        ("k_swb", ctypes.c_int64),
        ("k_swt", ctypes.c_int64),
        ("k_sww", ctypes.c_int64),
        ("v_swb", ctypes.c_int64),
        ("v_swt", ctypes.c_int64),
        ("v_sww", ctypes.c_int64),
        ("window_rows", ctypes.c_void_p),
        ("q_scale", ctypes.c_void_p),
        ("r_scale", ctypes.c_void_p),
        ("scale_is_f32", ctypes.c_int),
        ("rel_proj_T", ctypes.c_void_p),
        ("signs", ctypes.c_void_p),
        ("tq_words", ctypes.c_void_p),
        ("tq_scales", ctypes.c_void_p),
        ("loc_to_pk", ctypes.c_void_p),
        ("pk_bitmap", ctypes.c_void_p),
        ("pk_hint", ctypes.c_void_p),
        ("pk_k_rot", ctypes.c_void_p),
        ("pk_v_rot", ctypes.c_void_p),
        ("pk_cap", ctypes.c_int),
        ("manage_pk", ctypes.c_int),
        ("req_to_token", ctypes.c_void_p),
        ("req_stride", ctypes.c_int),
        ("req_idx", ctypes.c_void_p),
        ("positions", ctypes.c_void_p),
        ("seq_lens", ctypes.c_void_p),
        ("out_cache_loc", ctypes.c_void_p),
        ("softmax_scale", ctypes.c_float),
        ("qk_threshold", ctypes.c_float),
        ("rel_threshold", ctypes.c_float),
        ("clip_eps", ctypes.c_float),
        ("norm_eps", ctypes.c_float),
        ("tau_floor_rcp", ctypes.c_float),
        ("tau_alpha", ctypes.c_float),
        ("part_o", ctypes.c_void_p),
        ("part_m", ctypes.c_void_p),
        ("part_l", ctypes.c_void_p),
        ("split_cnt", ctypes.c_void_p),
        ("out_bf16", ctypes.c_void_p),
        ("V", ctypes.c_int),
        ("num_splits", ctypes.c_int),
    ]


def b5c_wo_verify_sconv4(words, scales, x, sconv, *, rg8, l2_pin):
    out = get_scratch(x.device).vb8_attention[:x.shape[0]]
    rc = _build_or_load_lib().st_b5c_wo_verify_sconv4(
        words.data_ptr(), scales.data_ptr(), x.data_ptr(), ctypes.byref(sconv), out.data_ptr(),
        x.shape[0], int(rg8), int(l2_pin), _use_pdl(x.device), _cuda_stream_ptr(x.device),
    )
    if rc:
        raise RuntimeError(f"st_b5c_wo_verify_sconv4 failed with rc={rc}")
    return out


def try_verify_ctrl_bottleneck(cat, down, gain, forget, mix, msg, norm, h, fg, out, eps, *, mode=1):
    """Use the SGLang buffers in place. False means no kernel was launched."""
    if cat.ndim != 3 or mix.ndim != 3 or norm.ndim != 2 or not cat.is_cuda:
        return False
    s, b, k = cat.shape
    if s not in (1, 3) or not 2 <= b <= 8 or k != 4608:
        return False
    if mix.shape[0] not in (1, s) or norm.shape[0] not in (1, s):
        return False
    dev = cat.device
    if torch.cuda.current_device() != dev.index:
        return False
    d, rank = k // 2, 64
    bf, fp = torch.bfloat16, torch.float32
    ptrs = []
    for x, shape, dtype, alignment in (
        (cat, (s, b, k), bf, 32), (down, (s, rank, k), bf, 32),
        (gain, (s, d, rank), bf, 32), (forget, (s, d, rank), bf, 32),
        (mix, (mix.shape[0], b, d), fp, 16), (msg, (s, b, d), fp, 16),
        (norm, (norm.shape[0], d), bf, 16), (h, (s, b, rank), bf, 32),
        (fg, (s, b, k), fp, 16), (out, (s, b, d), bf, 16),
    ):
        if x.device != dev or x.shape != shape or x.dtype != dtype or not x.is_contiguous():
            return False
        ptr = x.data_ptr()
        if ptr % alignment:
            return False
        ptrs.append(ptr)
    lib = _build_or_load_lib()
    args = (*ptrs, s, b, mix.shape[0], norm.shape[0], eps)
    if mode == 1:
        rc = lib.st_verify_ctrl_bottleneck(*args, _cuda_stream_ptr(dev))
    elif mode in (2, 3):
        rc = lib.st_verify_ctrl_bottleneck_pdl(*args, mode, _use_pdl(dev), _cuda_stream_ptr(dev))
    else:
        return False
    if rc == -2:
        return False
    if rc:
        raise RuntimeError(f"st_verify_ctrl_bottleneck failed with rc={rc}")
    return True


def trellis_moe_verify_fused_sconv4(
    gu, dn, h4, x, ids, weights, sconv, attention, partial, out, gate_cap, up_cap, *, plan_ready=False,
):
    s = get_scratch(x.device)
    rc = _build_or_load_lib().st_trellis_moe_verify_fused_sconv4(
        gu.data_ptr(), dn.data_ptr(), h4.data_ptr(), x.data_ptr(), ids.data_ptr(), weights.data_ptr(),
        s.moe_dedup.data_ptr(), s.vb8_moe_act.data_ptr(), s.vb8_moe_routed.data_ptr(), s.moe_dn_cnt.data_ptr(),
        ctypes.byref(sconv), attention.data_ptr(), partial.data_ptr() if partial is not None else 0,
        out.data_ptr(), x.shape[0], gate_cap, up_cap, int(plan_ready), _use_pdl(x.device), _cuda_stream_ptr(x.device),
    )
    if rc:
        raise RuntimeError(f"st_trellis_moe_verify_fused_sconv4 failed with rc={rc}")
    return out


def tq_verify_fused_gqa3(projected, args: TqVerifyArgs):
    dev = projected.device
    s = get_scratch(dev)
    out = s.vb8_attn_out[:projected.shape[0]]
    args.projected = projected.data_ptr()
    args.proj_stride = projected.stride(0)
    args.V = projected.shape[0]
    args.part_o = s.swa_part_o.data_ptr()
    args.part_m = s.swa_part_m.data_ptr()
    args.part_l = s.swa_part_l.data_ptr()
    args.split_cnt = s.swa_split_cnt.data_ptr()
    args.out_bf16 = out.data_ptr()
    rc = _build_or_load_lib().st_tq_verify_fused_gqa3(
        ctypes.byref(args), _use_pdl(dev), _cuda_stream_ptr(dev),
    )
    if rc:
        raise RuntimeError(f"st_tq_verify_fused_gqa3 failed with rc={rc}")
    return out


def tq_decode_fused_gqa3(
    projected: torch.Tensor,
    *,
    src_k: torch.Tensor,
    src_v: torch.Tensor,
    k_wproj: torch.Tensor,
    v_wproj: torch.Tensor,
    k_static_w: torch.Tensor,
    v_static_w: torch.Tensor,
    k_sconv_cache: torch.Tensor,
    v_sconv_cache: torch.Tensor,
    sconv_indices: torch.Tensor,
    sconv_mask: torch.Tensor,
    track_mask: Optional[torch.Tensor],
    track_indices: Optional[torch.Tensor],
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    rel_proj_T: torch.Tensor,
    signs: torch.Tensor,
    tq_words: torch.Tensor,
    tq_scales: torch.Tensor,
    loc_to_pk: Optional[torch.Tensor],
    pk_bitmap: Optional[torch.Tensor],
    pk_hint: Optional[torch.Tensor],
    pk_k_rot: Optional[torch.Tensor],
    pk_v_rot: Optional[torch.Tensor],
    pk_cap: int,
    manage_pk: bool,
    req_to_token: torch.Tensor,
    req_idx: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    softmax_scale: float,
    qk_threshold: float,
    rel_threshold: float,
    clip_eps: float,
    norm_eps: float,
    tau_floor_rcp: float,
    tau_alpha: float,
    num_splits: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """1-Launch fused GROUP=3 Global TQ decode (`dyn_sconv4 + RHT/TQ store + attn + combine + inv_RHT + gate + sink`)."""
    lib = _build_or_load_lib()
    proj_c = projected if (projected.ndim == 2 and projected.stride(1) == 1) else projected.contiguous()
    sk_c = src_k.contiguous()
    sv_c = src_v.contiguous()
    kw_c = k_wproj.contiguous()
    vw_c = v_wproj.contiguous()
    B = int(proj_c.shape[0])
    dev = proj_c.device
    if out is None:
        out = torch.empty((B, 3072), dtype=torch.bfloat16, device=dev)
    scratch = get_scratch(dev)
    if num_splits > 1:
        pm, pl, po, cnt = scratch.ensure_tq_parts(B, num_splits)
        po_ptr, pm_ptr, pl_ptr, cnt_ptr = po.data_ptr(), pm.data_ptr(), pl.data_ptr(), cnt.data_ptr()
    else:
        po_ptr = pm_ptr = pl_ptr = cnt_ptr = 0

    w_is_f32 = 1 if k_static_w.dtype == torch.float32 else 0
    scale_is_f32 = 1 if q_scale.dtype == torch.float32 else 0
    req_idx_c = req_idx.to(dtype=torch.int32).contiguous()
    pos_c = positions.to(dtype=torch.int64).contiguous()
    sl_c = seq_lens.to(dtype=torch.int32).contiguous()
    ocl_c = out_cache_loc.to(dtype=torch.int64).contiguous()
    q_scale_c = q_scale.contiguous()
    r_scale_c = r_scale.contiguous()

    rc = lib.st_tq_decode_fused_gqa3(
        proj_c.data_ptr(), int(proj_c.stride(0)),
        sk_c.data_ptr(), sv_c.data_ptr(),
        kw_c.data_ptr(), vw_c.data_ptr(),
        k_static_w.data_ptr(), v_static_w.data_ptr(),
        int(k_static_w.stride(0)), int(k_static_w.stride(1)), w_is_f32,
        k_sconv_cache.data_ptr(), v_sconv_cache.data_ptr(),
        int(k_sconv_cache.stride(0)), int(k_sconv_cache.stride(1)),
        sconv_indices.data_ptr(), sconv_mask.data_ptr(),
        track_mask.data_ptr() if track_mask is not None else 0,
        track_indices.data_ptr() if track_indices is not None else 0,
        q_scale_c.data_ptr(), r_scale_c.data_ptr(), scale_is_f32,
        rel_proj_T.data_ptr(), signs.data_ptr(),
        tq_words.data_ptr(), tq_scales.data_ptr(),
        loc_to_pk.data_ptr() if loc_to_pk is not None else 0,
        pk_bitmap.data_ptr() if pk_bitmap is not None else 0,
        pk_hint.data_ptr() if pk_hint is not None else 0,
        pk_k_rot.data_ptr() if pk_k_rot is not None else 0,
        pk_v_rot.data_ptr() if pk_v_rot is not None else 0,
        int(pk_cap), 1 if manage_pk else 0,
        req_to_token.data_ptr(), int(req_to_token.stride(0)),
        req_idx_c.data_ptr(), pos_c.data_ptr(), sl_c.data_ptr(), ocl_c.data_ptr(),
        float(softmax_scale), float(qk_threshold), float(rel_threshold),
        float(clip_eps), float(norm_eps), float(tau_floor_rcp), float(tau_alpha),
        po_ptr, pm_ptr, pl_ptr, cnt_ptr, out.data_ptr(),
        B, int(num_splits), _use_pdl(dev), _cuda_stream_ptr(dev),
    )
    if rc != 0:
        raise RuntimeError(f"st_tq_decode_fused_gqa3 failed with rc={rc}")
    return out


# ---------------------------------------------------------------------------
# 100%-Ours SM120 Provider Runtime (`V2-Split2` & `V2-Mega`, B=1 Decode)
# ---------------------------------------------------------------------------
class VisitDescB1(ctypes.Structure):
    _fields_ = [
        ("is_local", ctypes.c_uint8),
        ("has_msg", ctypes.c_uint8),
        ("attn_n_stack", ctypes.c_uint8),
        ("attn_blk_idx", ctypes.c_uint8 * 4),
        ("attn_partial_idx", ctypes.c_uint8),
        ("msg_prev_idx", ctypes.c_uint8 * 2),
        ("mlp_is_boundary", ctypes.c_uint8),
        ("mlp_n_stack", ctypes.c_uint8),
        ("mlp_blk_idx", ctypes.c_uint8 * 4),
        ("out_partial_idx", ctypes.c_uint8),
        ("pin_b5c_l2", ctypes.c_uint8),
        ("manage_pk", ctypes.c_uint8),
        ("kv_sconv_w_f32", ctypes.c_uint8),
        ("qr_scale_f32", ctypes.c_uint8),
        ("attn_sconv_w_f32", ctypes.c_uint8),
        ("mlp_sconv_w_f32", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("attn_q", ctypes.c_void_p),
        ("mlp_q", ctypes.c_void_p),
        ("cross_q", ctypes.c_void_p),
        ("attn_norm_w", ctypes.c_void_p),
        ("mlp_norm_w", ctypes.c_void_p),
        ("ctrl_down", ctypes.c_void_p),
        ("ctrl_gain", ctypes.c_void_p),
        ("ctrl_forget", ctypes.c_void_p),
        ("attn_norm_eps", ctypes.c_float),
        ("mlp_norm_eps", ctypes.c_float),
        ("kvqr_words", ctypes.c_void_p),
        ("kvqr_scales", ctypes.c_void_p),
        ("kvqr_sink_w", ctypes.c_void_p),
        ("k_sconv_w", ctypes.c_void_p),
        ("v_sconv_w", ctypes.c_void_p),
        ("kv_sw0", ctypes.c_int64),
        ("kv_sw1", ctypes.c_int64),
        ("k_sconv_cache", ctypes.c_void_p),
        ("v_sconv_cache", ctypes.c_void_p),
        ("kv_sc0", ctypes.c_int64),
        ("kv_sc1", ctypes.c_int64),
        ("k_wproj", ctypes.c_void_p),
        ("v_wproj", ctypes.c_void_p),
        ("q_scale", ctypes.c_void_p),
        ("r_scale", ctypes.c_void_p),
        ("rel_proj_T", ctypes.c_void_p),
        ("swa_k_cache", ctypes.c_void_p),
        ("swa_v_cache", ctypes.c_void_p),
        ("tq_signs", ctypes.c_void_p),
        ("tq_words", ctypes.c_void_p),
        ("tq_scales", ctypes.c_void_p),
        ("pk_k_rot", ctypes.c_void_p),
        ("pk_v_rot", ctypes.c_void_p),
        ("wo_words", ctypes.c_void_p),
        ("wo_scales", ctypes.c_void_p),
        ("attn_sconv_w", ctypes.c_void_p),
        ("attn_sw0", ctypes.c_int64),
        ("attn_sw1", ctypes.c_int64),
        ("attn_sconv_cache", ctypes.c_void_p),
        ("attn_sc0", ctypes.c_int64),
        ("attn_sc1", ctypes.c_int64),
        ("gate_w", ctypes.c_void_p),
        ("gate_bias", ctypes.c_void_p),
        ("route_scale", ctypes.c_float),
        ("gate_cap", ctypes.c_float),
        ("up_cap", ctypes.c_float),
        ("gu_metas", ctypes.c_void_p),
        ("dn_metas", ctypes.c_void_p),
        ("mlp_sconv_w", ctypes.c_void_p),
        ("mlp_sw0", ctypes.c_int64),
        ("mlp_sw1", ctypes.c_int64),
        ("mlp_sconv_cache", ctypes.c_void_p),
        ("mlp_sc0", ctypes.c_int64),
        ("mlp_sc1", ctypes.c_int64),
    ]


class DecodeB1ModelDesc(ctypes.Structure):
    _fields_ = [
        ("embed_w", ctypes.c_void_p),
        ("embed_norm_w", ctypes.c_void_p),
        ("embed_norm_eps", ctypes.c_float),
        ("final_out_q", ctypes.c_void_p),
        ("final_norm_w", ctypes.c_void_p),
        ("final_norm_eps", ctypes.c_float),
        ("final_n_stack", ctypes.c_uint8),
        ("final_blk_idx", ctypes.c_uint8 * 4),
        ("final_partial_idx", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("h4_tables", ctypes.c_void_p),
        ("tbl2_f32", ctypes.c_void_p),
        ("tbl3_f32", ctypes.c_void_p),
        ("tbl4_f32", ctypes.c_void_p),
        ("tbl5_f32", ctypes.c_void_p),
        ("loc_to_pk", ctypes.c_void_p),
        ("pk_bitmap", ctypes.c_void_p),
        ("pk_hint", ctypes.c_void_p),
        ("pk_cap", ctypes.c_int),
        ("softmax_scale", ctypes.c_float),
        ("qk_threshold", ctypes.c_float),
        ("rel_threshold", ctypes.c_float),
        ("clip_eps", ctypes.c_float),
        ("v_norm_eps", ctypes.c_float),
        ("attn_res_eps", ctypes.c_float),
        ("sconv_scale", ctypes.c_float),
        ("tau_floor_rcp", ctypes.c_float),
        ("tau_alpha", ctypes.c_float),
        ("window_size", ctypes.c_int),
        ("num_visits", ctypes.c_int),
        ("visits", VisitDescB1 * 48),
    ]


class DecodeB1RuntimeArgs(ctypes.Structure):
    _fields_ = [
        ("input_ids", ctypes.c_void_p),
        ("positions", ctypes.c_void_p),
        ("seq_lens", ctypes.c_void_p),
        ("swa_page_table", ctypes.c_void_p),
        ("swa_write_locs", ctypes.c_void_p),
        ("tq_req_to_token", ctypes.c_void_p),
        ("tq_req_idx", ctypes.c_void_p),
        ("tq_out_cache_loc", ctypes.c_void_p),
        ("sconv_indices", ctypes.c_void_p),
        ("sconv_mask", ctypes.c_void_p),
        ("track_mask", ctypes.c_void_p),
        ("track_indices", ctypes.c_void_p),
        ("h_slots", ctypes.c_void_p),
        ("x_qkv", ctypes.c_void_p),
        ("projected", ctypes.c_void_p),
        ("attn_out", ctypes.c_void_p),
        ("attention", ctypes.c_void_p),
        ("mlp_in", ctypes.c_void_p),
        ("topk_weights", ctypes.c_void_p),
        ("topk_ids", ctypes.c_void_p),
        ("moe_act", ctypes.c_void_p),
        ("moe_dn_part", ctypes.c_void_p),
        ("moe_dn_cnt", ctypes.c_void_p),
        ("moe_slot_bar", ctypes.c_void_p),
        ("attn_part_o", ctypes.c_void_p),
        ("attn_part_m", ctypes.c_void_p),
        ("attn_part_l", ctypes.c_void_p),
        ("attn_split_cnt", ctypes.c_void_p),
        ("ctrl_mix_f32", ctypes.c_void_p),
        ("ctrl_msg_f32", ctypes.c_void_p),
        ("ctrl_merged_f32", ctypes.c_void_p),
        ("ctrl_sq_part", ctypes.c_void_p),
        ("gate_logits", ctypes.c_void_p),
        ("grid_bar", ctypes.c_void_p),
        ("out_hidden", ctypes.c_void_p),
        ("swa_page_table_stride", ctypes.c_int),
        ("swa_page_size", ctypes.c_int),
        ("tq_req_stride", ctypes.c_int),
        ("input_ids_is_i32", ctypes.c_uint8),
        ("swa_write_locs_is_i32", ctypes.c_uint8),
        ("swa_splits", ctypes.c_uint8),
        ("tq_splits", ctypes.c_uint8),
    ]


def verify_mega_b1_abi() -> tuple[int, int, int]:
    """Assert exact byte-size match between C++ and Python ctypes megakernel descriptors."""
    lib = _build_or_load_lib()
    m_b = ctypes.c_size_t()
    v_b = ctypes.c_size_t()
    a_b = ctypes.c_size_t()
    lib.st_mega_b1_desc_sizes(ctypes.byref(m_b), ctypes.byref(v_b), ctypes.byref(a_b))
    py_m, py_v, py_a = ctypes.sizeof(DecodeB1ModelDesc), ctypes.sizeof(VisitDescB1), ctypes.sizeof(DecodeB1RuntimeArgs)
    if (m_b.value, v_b.value, a_b.value) != (py_m, py_v, py_a):
        raise RuntimeError(
            f"Mega B=1 ABI mismatch: C++={(m_b.value, v_b.value, a_b.value)} vs Py={(py_m, py_v, py_a)}"
        )
    return py_m, py_v, py_a


def mega_b1_upload_model_desc(model_desc: DecodeB1ModelDesc, device: torch.device) -> None:
    verify_mega_b1_abi()
    lib = _build_or_load_lib()
    rc = lib.st_mega_b1_upload_model_desc(ctypes.byref(model_desc), _cuda_stream_ptr(device))
    if rc != 0:
        raise RuntimeError(f"st_mega_b1_upload_model_desc failed with rc={rc}")


def mega_b1_decode_step(
    runtime_args: DecodeB1RuntimeArgs,
    device: torch.device,
    *,
    mode: str = "split2",
) -> Optional[torch.Tensor]:
    """Run full 48-visit Inkling-2 B=1 decode (`mode='split2'` or `'mega'`).

    Returns `out_hidden` (`[1, 2304]` BF16) or `None` if GPU cannot co-reside 542 CTAs.
    """
    lib = _build_or_load_lib()
    mode_id = 1 if mode == "mega" else (2 if mode == "split2_sep" else 0)
    rc = lib.st_mega_b1_decode_step(
        ctypes.byref(runtime_args),
        mode_id,
        _b3_scalar_mode(),
        _exact_f32_trellis_tables(),
        _use_pdl(device),
        _cuda_stream_ptr(device),
    )
    if rc == -50:
        return None
    if rc != 0:
        raise RuntimeError(f"st_mega_b1_decode_step(mode={mode}) failed with rc={rc}")
    return get_scratch(device).mega_out_hidden


# ---------------------------------------------------------------------------
# Group-32 INT4 Draft GEMV + Fused K=256 Markov Head Argmax
# ---------------------------------------------------------------------------
_DRAFT_ARGMAX_SCRATCH: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def draft_w4_pack_bf16(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a [rows, cols] BF16 draft weight matrix into group-32 INT4 (q_words, scales_f16)."""
    if w_bf16.ndim != 2 or w_bf16.dtype != torch.bfloat16 or (w_bf16.shape[1] % 32) != 0:
        raise ValueError(f"draft_w4_pack_bf16 expects 2D BF16 with cols % 32 == 0, got {tuple(w_bf16.shape)} {w_bf16.dtype}")
    wc = w_bf16.contiguous()
    rows, cols = int(wc.shape[0]), int(wc.shape[1])
    q_words = torch.empty((rows, cols // 8), dtype=torch.int32, device=wc.device)
    scales_f16 = torch.empty((rows, cols // 32), dtype=torch.float16, device=wc.device)
    lib = _build_or_load_lib()
    rc = lib.st_draft_w4_pack_bf16(
        wc.data_ptr(), q_words.data_ptr(), scales_f16.data_ptr(),
        rows, cols, _cuda_stream_ptr(wc.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_w4_pack_bf16 failed with rc={rc}")
    return q_words, scales_f16


def draft_w4_lowm(
    q_words: torch.Tensor,
    scales_f16: torch.Tensor,
    x_bf16: torch.Tensor,
    rows: int,
    cols: int,
    *,
    bias_bf16: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Group-32 INT4 low-M (B <= 8) GEMV/GEMM for BF16 speculative draft layers."""
    x2 = x_bf16.reshape(-1, cols)
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    B = int(x2.shape[0])
    if out is None:
        out = torch.empty((B, rows), dtype=torch.bfloat16, device=x2.device)
    b_ptr = 0 if bias_bf16 is None else bias_bf16.contiguous().data_ptr()
    lib = _build_or_load_lib()
    rc = lib.st_draft_w4_lowm(
        q_words.data_ptr(), scales_f16.data_ptr(), x2.data_ptr(), b_ptr, out.data_ptr(),
        B, rows, cols, _use_pdl(x2.device), _cuda_stream_ptr(x2.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_w4_lowm failed with rc={rc}")
    return out.view(*x_bf16.shape[:-1], rows)


def draft_w4_markov_k256(
    q_words: torch.Tensor,
    scales_f16: torch.Tensor,
    latent_bf16: torch.Tensor,
    *,
    bias_bf16: Optional[torch.Tensor] = None,
    base_bf16: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dedicated K=256 group-32 INT4 Markov head projection (+ optional bias & base_logits)."""
    lc = latent_bf16 if (latent_bf16.dtype == torch.bfloat16 and latent_bf16.is_contiguous()) else latent_bf16.to(torch.bfloat16).contiguous()
    B = int(lc.shape[0])
    rows = int(q_words.shape[0])
    if out is None:
        out = torch.empty((B, rows), dtype=torch.bfloat16, device=lc.device)
    b_ptr = 0 if bias_bf16 is None else bias_bf16.data_ptr()
    base_ptr = 0
    base_stride = rows
    if base_bf16 is not None:
        bc = base_bf16 if base_bf16.is_contiguous() else base_bf16.contiguous()
        base_ptr = bc.data_ptr()
        base_stride = int(bc.stride(0))
    lib = _build_or_load_lib()
    rc = lib.st_draft_w4_markov_k256(
        q_words.data_ptr(), scales_f16.data_ptr(), lc.data_ptr(),
        b_ptr, base_ptr, out.data_ptr(),
        B, rows, base_stride, _use_pdl(lc.device), _cuda_stream_ptr(lc.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_w4_markov_k256 failed with rc={rc}")
    return out


def draft_w4_markov_k256_argmax(
    q_words: torch.Tensor,
    scales_f16: torch.Tensor,
    latent_bf16: torch.Tensor,
    base_bf16: torch.Tensor,
    vocab_limit: int,
    *,
    bias_bf16: Optional[torch.Tensor] = None,
    out_tokens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused K=256 INT4 Markov head + base_logits + argmax (greedy draft, zero 201k logits write!)."""
    lc = latent_bf16 if (latent_bf16.dtype == torch.bfloat16 and latent_bf16.is_contiguous()) else latent_bf16.to(torch.bfloat16).contiguous()
    bc = base_bf16 if (base_bf16.dtype == torch.bfloat16 and base_bf16.is_contiguous()) else base_bf16.to(torch.bfloat16).contiguous()
    B = int(lc.shape[0])
    num_parts = (int(vocab_limit) + 127) // 128
    key = (int(lc.device.index or 0), B, num_parts)
    buf = _DRAFT_ARGMAX_SCRATCH.get(key)
    if buf is None:
        buf = (
            torch.empty((B, num_parts), dtype=torch.float32, device=lc.device),
            torch.empty((B, num_parts), dtype=torch.int32, device=lc.device),
        )
        _DRAFT_ARGMAX_SCRATCH[key] = buf
    part_val, part_idx = buf
    if out_tokens is None:
        out_tokens = torch.empty((B,), dtype=torch.int64, device=lc.device)
    b_ptr = 0 if bias_bf16 is None else bias_bf16.data_ptr()
    lib = _build_or_load_lib()
    rc = lib.st_draft_w4_markov_k256_argmax(
        q_words.data_ptr(), scales_f16.data_ptr(), lc.data_ptr(),
        b_ptr, bc.data_ptr(),
        part_val.data_ptr(), part_idx.data_ptr(), out_tokens.data_ptr(),
        B, int(vocab_limit), int(bc.stride(0)),
        _use_pdl(lc.device), _cuda_stream_ptr(lc.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_w4_markov_k256_argmax failed with rc={rc}")
    return out_tokens


# ---------------------------------------------------------------------------
# Full 48-Visit C++/CUDA TARGET_VERIFY (`bs=1, V in 1..8`) Engine
# ---------------------------------------------------------------------------
class VerifyB8VisitDesc(ctypes.Structure):
    _fields_ = [
        ("is_local", ctypes.c_uint8),
        ("has_msg", ctypes.c_uint8),
        ("attn_n_stack", ctypes.c_uint8),
        ("attn_blk_idx", ctypes.c_uint8 * 4),
        ("attn_partial_idx", ctypes.c_uint8),
        ("msg_prev_idx", ctypes.c_uint8 * 2),
        ("mlp_is_boundary", ctypes.c_uint8),
        ("mlp_n_stack", ctypes.c_uint8),
        ("mlp_blk_idx", ctypes.c_uint8 * 4),
        ("out_partial_idx", ctypes.c_uint8),
        ("pin_b5c_l2", ctypes.c_uint8),
        ("manage_pk", ctypes.c_uint8),
        ("kv_sconv_w_f32", ctypes.c_uint8),
        ("qr_scale_f32", ctypes.c_uint8),
        ("attn_sconv_w_f32", ctypes.c_uint8),
        ("mlp_sconv_w_f32", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("attn_q", ctypes.c_void_p),
        ("mlp_q", ctypes.c_void_p),
        ("cross_q", ctypes.c_void_p),
        ("attn_norm_w", ctypes.c_void_p),
        ("mlp_norm_w", ctypes.c_void_p),
        ("ctrl_down", ctypes.c_void_p),
        ("ctrl_gain", ctypes.c_void_p),
        ("ctrl_forget", ctypes.c_void_p),
        ("attn_norm_eps", ctypes.c_float),
        ("mlp_norm_eps", ctypes.c_float),
        ("kvqr_words", ctypes.c_void_p),
        ("kvqr_scales", ctypes.c_void_p),
        ("kvqr_sink_w", ctypes.c_void_p),
        ("k_sconv_w", ctypes.c_void_p),
        ("v_sconv_w", ctypes.c_void_p),
        ("kv_sw0", ctypes.c_int64),
        ("kv_sw1", ctypes.c_int64),
        ("k_sconv_cache", ctypes.c_void_p),
        ("v_sconv_cache", ctypes.c_void_p),
        ("kv_sc0", ctypes.c_int64),
        ("kv_sc1", ctypes.c_int64),
        ("k_window", ctypes.c_void_p),
        ("v_window", ctypes.c_void_p),
        ("k_swb", ctypes.c_int64),
        ("k_swt", ctypes.c_int64),
        ("k_sww", ctypes.c_int64),
        ("v_swb", ctypes.c_int64),
        ("v_swt", ctypes.c_int64),
        ("v_sww", ctypes.c_int64),
        ("k_wproj", ctypes.c_void_p),
        ("v_wproj", ctypes.c_void_p),
        ("q_scale", ctypes.c_void_p),
        ("r_scale", ctypes.c_void_p),
        ("rel_proj_T", ctypes.c_void_p),
        ("swa_k_cache", ctypes.c_void_p),
        ("swa_v_cache", ctypes.c_void_p),
        ("tq_signs", ctypes.c_void_p),
        ("tq_words", ctypes.c_void_p),
        ("tq_scales", ctypes.c_void_p),
        ("pk_k_rot", ctypes.c_void_p),
        ("pk_v_rot", ctypes.c_void_p),
        ("wo_words", ctypes.c_void_p),
        ("wo_scales", ctypes.c_void_p),
        ("attn_sconv_w", ctypes.c_void_p),
        ("attn_sw0", ctypes.c_int64),
        ("attn_sw1", ctypes.c_int64),
        ("attn_sconv_cache", ctypes.c_void_p),
        ("attn_sc0", ctypes.c_int64),
        ("attn_sc1", ctypes.c_int64),
        ("attn_window", ctypes.c_void_p),
        ("attn_wb", ctypes.c_int64),
        ("attn_wt", ctypes.c_int64),
        ("attn_ww", ctypes.c_int64),
        ("gate_w", ctypes.c_void_p),
        ("gate_bias", ctypes.c_void_p),
        ("route_scale", ctypes.c_float),
        ("gate_cap", ctypes.c_float),
        ("up_cap", ctypes.c_float),
        ("gu_metas", ctypes.c_void_p),
        ("dn_metas", ctypes.c_void_p),
        ("mlp_sconv_w", ctypes.c_void_p),
        ("mlp_sw0", ctypes.c_int64),
        ("mlp_sw1", ctypes.c_int64),
        ("mlp_sconv_cache", ctypes.c_void_p),
        ("mlp_sc0", ctypes.c_int64),
        ("mlp_sc1", ctypes.c_int64),
        ("mlp_window", ctypes.c_void_p),
        ("mlp_wb", ctypes.c_int64),
        ("mlp_wt", ctypes.c_int64),
        ("mlp_ww", ctypes.c_int64),
    ]


class VerifyB8ModelDesc(ctypes.Structure):
    _fields_ = [
        ("embed_w", ctypes.c_void_p),
        ("embed_norm_w", ctypes.c_void_p),
        ("embed_norm_eps", ctypes.c_float),
        ("_pad_emb", ctypes.c_float),
        ("final_out_q", ctypes.c_void_p),
        ("final_norm_w", ctypes.c_void_p),
        ("final_norm_eps", ctypes.c_float),
        ("final_n_stack", ctypes.c_uint8),
        ("final_blk_idx", ctypes.c_uint8 * 4),
        ("final_partial_idx", ctypes.c_uint8),
        ("wo_is_rg8", ctypes.c_uint8),
        ("_pad_fin", ctypes.c_uint8 * 1),
        ("lm_head_words", ctypes.c_void_p),
        ("lm_head_scales", ctypes.c_void_p),
        ("lm_head_padded_vocab", ctypes.c_int),
        ("lm_head_vocab_size", ctypes.c_int),
        ("lm_head_softcap", ctypes.c_float),
        ("num_captures", ctypes.c_int),
        ("capture_visits", ctypes.c_int * 8),
        ("h4_tables", ctypes.c_void_p),
        ("tbl2_f32", ctypes.c_void_p),
        ("tbl3_f32", ctypes.c_void_p),
        ("tbl4_f32", ctypes.c_void_p),
        ("tbl5_f32", ctypes.c_void_p),
        ("loc_to_pk", ctypes.c_void_p),
        ("pk_bitmap", ctypes.c_void_p),
        ("pk_hint", ctypes.c_void_p),
        ("pk_cap", ctypes.c_int),
        ("softmax_scale", ctypes.c_float),
        ("qk_threshold", ctypes.c_float),
        ("rel_threshold", ctypes.c_float),
        ("clip_eps", ctypes.c_float),
        ("v_norm_eps", ctypes.c_float),
        ("attn_res_eps", ctypes.c_float),
        ("sconv_scale", ctypes.c_float),
        ("tau_floor_rcp", ctypes.c_float),
        ("tau_alpha", ctypes.c_float),
        ("window_size", ctypes.c_int),
        ("num_visits", ctypes.c_int),
        ("visits", VerifyB8VisitDesc * 48),
    ]


class VerifyB8RuntimeArgs(ctypes.Structure):
    _fields_ = [
        ("input_ids", ctypes.c_void_p),
        ("input_embeds", ctypes.c_void_p),
        ("positions", ctypes.c_void_p),
        ("seq_lens", ctypes.c_void_p),
        ("swa_page_table", ctypes.c_void_p),
        ("swa_write_locs", ctypes.c_void_p),
        ("tq_req_to_token", ctypes.c_void_p),
        ("tq_req_idx", ctypes.c_void_p),
        ("tq_out_cache_loc", ctypes.c_void_p),
        ("sconv_indices", ctypes.c_void_p),
        ("sconv_mask", ctypes.c_void_p),
        ("window_rows", ctypes.c_void_p),
        ("h_slots", ctypes.c_void_p),
        ("x_qkv", ctypes.c_void_p),
        ("projected", ctypes.c_void_p),
        ("attn_out", ctypes.c_void_p),
        ("wo_raw", ctypes.c_void_p),
        ("attention", ctypes.c_void_p),
        ("mlp_in", ctypes.c_void_p),
        ("mlp_msg_f32", ctypes.c_void_p),
        ("ctrl_workspace", ctypes.c_void_p),
        ("gate_logits", ctypes.c_void_p),
        ("gate_cnt", ctypes.c_void_p),
        ("topk_weights", ctypes.c_void_p),
        ("topk_ids", ctypes.c_void_p),
        ("dedup_plan", ctypes.c_void_p),
        ("moe_act", ctypes.c_void_p),
        ("moe_routed", ctypes.c_void_p),
        ("moe_dn_part", ctypes.c_void_p),
        ("moe_dn_cnt", ctypes.c_void_p),
        ("attn_part_o", ctypes.c_void_p),
        ("attn_part_m", ctypes.c_void_p),
        ("attn_part_l", ctypes.c_void_p),
        ("attn_split_cnt", ctypes.c_void_p),
        ("out_hidden", ctypes.c_void_p),
        ("out_aux_hidden", ctypes.c_void_p),
        ("out_logits_f32", ctypes.c_void_p),
        ("out_logits_bf16", ctypes.c_void_p),
        ("V", ctypes.c_int),
        ("swa_page_table_stride", ctypes.c_int),
        ("swa_page_size", ctypes.c_int),
        ("tq_req_stride", ctypes.c_int),
        ("swa_splits", ctypes.c_int),
        ("tq_splits", ctypes.c_int),
        ("moe_quad_splits", ctypes.c_int),
        ("input_ids_is_i32", ctypes.c_uint8),
        ("skip_embed_norm", ctypes.c_uint8),
        ("swa_write_locs_is_i32", ctypes.c_uint8),
        ("use_pdl", ctypes.c_uint8),
    ]


def verify_b8_abi() -> tuple[int, int, int]:
    """Assert exact byte-size match between C++ and Python ctypes VerifyB8 descriptors."""
    lib = _build_or_load_lib()
    m_b = ctypes.c_size_t()
    v_b = ctypes.c_size_t()
    a_b = ctypes.c_size_t()
    lib.st_verify_b8_desc_sizes(ctypes.byref(m_b), ctypes.byref(v_b), ctypes.byref(a_b))
    py_m = ctypes.sizeof(VerifyB8ModelDesc)
    py_v = ctypes.sizeof(VerifyB8VisitDesc)
    py_a = ctypes.sizeof(VerifyB8RuntimeArgs)
    if (m_b.value, v_b.value, a_b.value) != (py_m, py_v, py_a):
        raise RuntimeError(
            f"VerifyB8 ABI mismatch: C++={(m_b.value, v_b.value, a_b.value)} vs Py={(py_m, py_v, py_a)}"
        )
    return py_m, py_v, py_a


def verify_b8_register_model(model_desc: VerifyB8ModelDesc) -> int:
    """Register static `VerifyB8ModelDesc` on host (zero CUDA-graph memcpy) and return handle."""
    verify_b8_abi()
    lib = _build_or_load_lib()
    handle = int(lib.st_verify_b8_register_model(ctypes.byref(model_desc)))
    if handle < 0:
        raise RuntimeError(f"st_verify_b8_register_model failed with rc={handle}")
    return handle


def verify_b8_step(
    handle: int,
    runtime_args: VerifyB8RuntimeArgs,
    device: torch.device,
    *,
    use_plugins: bool = True,
) -> None:
    """Run full 48-visit Inkling-2 TARGET_VERIFY (`bs=1, V in 1..8`) entirely in C++/CUDA."""
    lib = _build_or_load_lib()
    rc = lib.st_verify_b8_step(
        int(handle),
        ctypes.byref(runtime_args),
        1 if use_plugins else 0,
        _cuda_stream_ptr(device),
    )
    if rc != 0:
        raise RuntimeError(f"st_verify_b8_step(handle={handle}) failed with rc={rc}")


# ---------------------------------------------------------------------------
# Tensor-Core HMMA Draft Engine (`draft_engine_w4.cuh`)
# ---------------------------------------------------------------------------
class MarkovWalkArgs(ctypes.Structure):
    _fields_ = [
        ("rnn_q_words", ctypes.c_void_p),
        ("rnn_scales_f16", ctypes.c_void_p),
        ("rnn_bias_bf16", ctypes.c_void_p),
        ("markov_w1_bf16", ctypes.c_void_p),
        ("fold_q_words", ctypes.c_void_p),
        ("fold_scales_f16", ctypes.c_void_p),
        ("fold_bias_bf16", ctypes.c_void_p),
        ("anchor_tokens", ctypes.c_void_p),
        ("draft_hidden", ctypes.c_void_p),
        ("f_rnn_bf16", ctypes.c_void_p),
        ("base_logits", ctypes.c_void_p),
        ("state_buf", ctypes.c_void_p),
        ("latent_buf", ctypes.c_void_p),
        ("part_val", ctypes.c_void_p),
        ("part_rest", ctypes.c_void_p),
        ("part_idx", ctypes.c_void_p),
        ("barrier", ctypes.c_void_p),
        ("out_tokens", ctypes.c_void_p),
        ("out_verify_ids", ctypes.c_void_p),
        ("out_log_odds", ctypes.c_void_p),
        ("est_slope", ctypes.c_void_p),
        ("est_intercepts", ctypes.c_void_p),
        ("out_predictions", ctypes.c_void_p),
        ("B", ctypes.c_int),
        ("gamma", ctypes.c_int),
        ("vocab_limit", ctypes.c_int),
        ("base_stride", ctypes.c_int),
        ("hidden_step_stride", ctypes.c_int),
        ("step_softcap", ctypes.c_float),
    ]


def draft_w4_pack_bf16_hmma(
    w_bf16: torch.Tensor, *, scale_mul: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [rows, cols] BF16 into W4-g32 HMMA (rg16, cc4, 256) words + (rg16, cc4, 32) scales."""
    wc = w_bf16 if (w_bf16.dtype == torch.bfloat16 and w_bf16.is_contiguous()) else w_bf16.to(torch.bfloat16).contiguous()
    rows, cols = int(wc.shape[0]), int(wc.shape[1])
    rg16 = (rows + 15) // 16
    cc4 = ((cols // 32) + 3) // 4
    words = torch.empty((rg16, cc4, 256), dtype=torch.int32, device=wc.device)
    scales = torch.empty((rg16, cc4, 32), dtype=torch.int32, device=wc.device)
    lib = _build_or_load_lib()
    rc = lib.st_draft_w4_pack_bf16_hmma(
        wc.data_ptr(), words.data_ptr(), scales.data_ptr(),
        rows, cols, float(scale_mul), _cuda_stream_ptr(wc.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_w4_pack_bf16_hmma failed with rc={rc}")
    return words, scales


def draft_pack_from_b5c_hmma(
    b5c_words: torch.Tensor,
    b5c_scales: torch.Tensor,
    rows: int,
    cols: int,
    *,
    is_w3: bool = True,
    clip_ratio: float = 0.85,
    scale_mul: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Requantize 5-bit b5c lm_head directly on GPU into W3 or W4 HMMA without BF16 materialization."""
    rg16 = (int(rows) + 15) // 16
    cc4 = ((int(cols) // 32) + 3) // 4
    words_per_blk = 192 if is_w3 else 256
    words = torch.empty((rg16, cc4, words_per_blk), dtype=torch.int32, device=b5c_words.device)
    scales = torch.empty((rg16, cc4, 32), dtype=torch.int32, device=b5c_words.device)
    lib = _build_or_load_lib()
    rc = lib.st_draft_pack_from_b5c_hmma(
        b5c_words.data_ptr(), b5c_scales.data_ptr(),
        words.data_ptr(), scales.data_ptr(),
        int(rows), int(cols), 1 if is_w3 else 0,
        float(clip_ratio), float(scale_mul), _cuda_stream_ptr(b5c_words.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_pack_from_b5c_hmma failed with rc={rc}")
    return words, scales


def _draft_w8_pack_tile(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Per-row INT8 misses 0.5% on MTP's outlier-heavy Q projection. Use a
    # scale per K16 MMA, searching the next four quantization bins for a
    # better fit. Score the actual FP16 scales, not FP32 approximations.
    rows, cols = w.shape
    a = w.float().view(-1, 16)
    peak = a.abs().amax(-1, keepdim=True)
    best_err = torch.full_like(peak, float("inf"))
    scale = torch.zeros_like(peak)
    for half_bins in range(254, 245, -1):
        step = (peak / (half_bins * 0.5)).clamp_min(2**-24).half().float()
        err = ((a / step).round() * step - a).square().sum(-1, keepdim=True)
        improve = err < best_err
        scale = torch.where(improve, step, scale)
        best_err = torch.minimum(best_err, err)
    q = (a / scale).round().clamp_(-127, 127)
    # Sign-magnitude bytes: [rg16, group, lane, K half, row half, pair].
    # The quad's four lanes read consecutive four-element chunks of X.
    codes = (q.abs().to(torch.uint8) | ((q < 0).to(torch.uint8) << 7))
    words = codes.view(rows // 16, 2, 8, cols // 16, 4, 2, 2).permute(0, 3, 2, 4, 5, 1, 6)
    scales = scale.half().view(rows // 16, 2, 8, cols // 16).permute(0, 3, 2, 1)
    return words.contiguous(), scales.contiguous()


def draft_w8_pack_bf16_hmma(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = w.shape
    if rows % 16 or cols % 16 or w.dtype != torch.bfloat16:
        raise ValueError("W8 requires a BF16 matrix tiled by 16")
    # Bound the temporary FP32 storage on the large fused gate/up projection.
    tiles = [_draft_w8_pack_tile(chunk.contiguous()) for chunk in w.split(1024)]
    return torch.cat([t[0] for t in tiles]), torch.cat([t[1] for t in tiles])


def draft_w8_hmma_linear(
    words: torch.Tensor, scales: torch.Tensor, x_bf16: torch.Tensor, rows: int, cols: int,
    *, bias_bf16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    x = x_bf16.contiguous()
    if x.data_ptr() % 8:  # a contiguous view can start midway through a uint2
        x = x.clone()
    B = x.numel() // cols
    max_b = 65536 if _is_hip() else 8
    if (x.dtype != torch.bfloat16 or not x.is_cuda or x.shape[-1] != cols
            or not 1 <= B <= max_b or words.dtype != torch.uint8 or scales.dtype != torch.float16
            or words.numel() != rows * cols or scales.numel() * 16 != rows * cols
            or not words.is_contiguous() or not scales.is_contiguous()
            or words.device != x.device or scales.device != x.device):
        raise ValueError("Invalid W8 inputs")
    if bias_bf16 is not None and (bias_bf16.device != x.device or bias_bf16.numel() != rows
                                  or not bias_bf16.is_contiguous() or bias_bf16.dtype != torch.bfloat16):
        raise ValueError("Invalid W8 bias")
    out = torch.empty((*x.shape[:-1], rows), dtype=torch.bfloat16, device=x.device)
    rc = _build_or_load_lib().st_draft_w8_hmma_linear(
        words.data_ptr(), scales.data_ptr(), x.data_ptr(),
        0 if bias_bf16 is None else bias_bf16.data_ptr(), out.data_ptr(),
        B, rows, cols, _use_pdl(x.device), _cuda_stream_ptr(x.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_w8_hmma_linear failed with rc={rc}")
    return out


def draft_w4_hmma_linear(
    words: torch.Tensor,
    scales: torch.Tensor,
    x_bf16: torch.Tensor,
    rows: int,
    cols: int,
    *,
    bias_bf16: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    logit_scale: float = 1.0,
    vocab_mask_from: int = 0,
    l2_pin: bool = False,
) -> torch.Tensor:
    """Tensor-Core HMMA W4-g32 linear for B <= 16 draft MTP layers & W4 draft lm_head."""
    x2 = x_bf16.reshape(-1, cols)
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    B = int(x2.shape[0])
    if out is None:
        out = torch.empty((B, rows), dtype=torch.bfloat16, device=x2.device)
    b_c = None
    b_ptr = 0
    if bias_bf16 is not None:
        b_c = bias_bf16 if (bias_bf16.dtype == torch.bfloat16 and bias_bf16.is_contiguous()) else bias_bf16.to(torch.bfloat16).contiguous()
        b_ptr = b_c.data_ptr()
    lib = _build_or_load_lib()
    rc = lib.st_draft_w4_hmma_linear(
        words.data_ptr(), scales.data_ptr(), x2.data_ptr(), b_ptr,
        out.data_ptr(), 0,
        B, int(rows), int(cols), int(out.stride(0)),
        float(logit_scale), int(vocab_mask_from),
        1 if l2_pin else 0, _use_pdl(x2.device), _cuda_stream_ptr(x2.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_w4_hmma_linear failed with rc={rc}")
    return out.view(*x_bf16.shape[:-1], rows)


def draft_w3_lmhead_k2304(
    words: torch.Tensor,
    scales: torch.Tensor,
    x_bf16: torch.Tensor,
    rows: int,
    *,
    out: Optional[torch.Tensor] = None,
    logit_scale: float = 1.0,
) -> torch.Tensor:
    """Tensor-Core HMMA W3-g32 K=2304 draft lm_head (202.6 MB vs 317 MB 5-bit b5c)."""
    x2 = x_bf16.reshape(-1, 2304)
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    B = int(x2.shape[0])
    if out is None:
        out = torch.empty((B, rows), dtype=torch.bfloat16, device=x2.device)
    lib = _build_or_load_lib()
    rc = lib.st_draft_w3_lmhead_k2304(
        words.data_ptr(), scales.data_ptr(), x2.data_ptr(), out.data_ptr(),
        B, int(rows), int(out.stride(0)), float(logit_scale),
        _use_pdl(x2.device), _cuda_stream_ptr(x2.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_w3_lmhead_k2304 failed with rc={rc}")
    return out.view(*x_bf16.shape[:-1], rows)


def draft_rnn_step_fused_w4(
    rnn_q_words: torch.Tensor,
    rnn_scales_f16: torch.Tensor,
    rnn_bias_bf16: Optional[torch.Tensor],
    state_bf16: torch.Tensor,
    prev_tokens: torch.Tensor,
    markov_w1_bf16: torch.Tensor,
    hidden_bf16: torch.Tensor,
    f_rnn_bf16: torch.Tensor,
    *,
    l2_pin: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch fused W4-g32 Markov RNN step (`rnn_inputs + rnn_proj + rnn_gates`)."""
    st_c = state_bf16 if (state_bf16.dtype == torch.bfloat16 and state_bf16.stride(-1) == 1) else state_bf16.to(torch.bfloat16).contiguous()
    tok_c = prev_tokens if (prev_tokens.dtype == torch.int64 and prev_tokens.ndim == 1) else prev_tokens.reshape(-1).to(torch.int64).contiguous()
    hid_c = hidden_bf16 if (hidden_bf16.dtype == torch.bfloat16 and hidden_bf16.stride(-1) == 1) else hidden_bf16.to(torch.bfloat16).contiguous()
    fr_c = f_rnn_bf16 if (f_rnn_bf16.dtype == torch.bfloat16 and f_rnn_bf16.is_contiguous()) else f_rnn_bf16.to(torch.bfloat16).contiguous()
    B = int(st_c.shape[0])
    new_state = torch.empty((B, 256), dtype=torch.bfloat16, device=st_c.device)
    latent = torch.empty((B, 256), dtype=torch.bfloat16, device=st_c.device)
    lib = _build_or_load_lib()
    rc = lib.st_draft_rnn_step_fused_w4(
        rnn_q_words.data_ptr(),
        rnn_scales_f16.data_ptr(),
        rnn_bias_bf16.data_ptr() if rnn_bias_bf16 is not None else 0,
        st_c.data_ptr(),
        tok_c.data_ptr(),
        markov_w1_bf16.data_ptr(),
        hid_c.data_ptr(),
        fr_c.data_ptr(),
        new_state.data_ptr(),
        latent.data_ptr(),
        B,
        int(st_c.stride(0)),
        int(tok_c.stride(0)),
        int(hid_c.stride(0)),
        1 if l2_pin else 0,
        _use_pdl(st_c.device),
        _cuda_stream_ptr(st_c.device),
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_rnn_step_fused_w4 failed with rc={rc}")
    return new_state, latent


def draft_markov_walk_fused_w4(
    rnn_q_words: torch.Tensor,
    rnn_scales_f16: torch.Tensor,
    rnn_bias_bf16: Optional[torch.Tensor],
    markov_w1_bf16: torch.Tensor,
    fold_q_words: torch.Tensor,
    fold_scales_f16: torch.Tensor,
    fold_bias_bf16: Optional[torch.Tensor],
    anchor_tokens: torch.Tensor,
    draft_hidden: torch.Tensor,
    f_rnn_bf16: torch.Tensor,
    base_logits: torch.Tensor,
    vocab_limit: int,
    *,
    out_tokens: Optional[torch.Tensor] = None,
    out_verify_ids: Optional[torch.Tensor] = None,
    out_log_odds: Optional[torch.Tensor] = None,
    est_slope: Optional[torch.Tensor] = None,
    est_intercepts: Optional[torch.Tensor] = None,
    out_predictions: Optional[torch.Tensor] = None,
    step_softcap: float = 0.0,
) -> torch.Tensor:
    """1-launch persistent gamma-step greedy Markov walk (21 launches -> 1, L2-pinned W4 fold)."""
    dev = base_logits.device
    B = int(base_logits.shape[0])
    gamma = int(base_logits.shape[1])
    if B != 1:
        raise ValueError(f"draft_markov_walk_fused_w4 expects B=1, got B={B}")
    anc_c = anchor_tokens.reshape(-1)
    if anc_c.dtype != torch.int64 or not anc_c.is_contiguous():
        anc_c = anc_c.to(torch.int64).contiguous()
    hid_c = draft_hidden if (draft_hidden.dtype == torch.bfloat16 and draft_hidden.is_contiguous()) else draft_hidden.to(torch.bfloat16).contiguous()
    frnn_c = f_rnn_bf16 if (f_rnn_bf16.dtype == torch.bfloat16 and f_rnn_bf16.is_contiguous()) else f_rnn_bf16.to(torch.bfloat16).contiguous()
    base_c = (
        base_logits
        if (base_logits.dtype == torch.bfloat16 and base_logits.ndim == 3 and base_logits.stride(-1) == 1)
        else base_logits.to(torch.bfloat16).contiguous()
    )

    sc = get_scratch(dev).ensure_draft_walk(max_gamma=max(gamma, 16))
    if out_tokens is None:
        out_tokens = sc["out_tokens"][:1, :gamma]

    args = MarkovWalkArgs()
    args.rnn_q_words = rnn_q_words.data_ptr()
    args.rnn_scales_f16 = rnn_scales_f16.data_ptr()
    args.rnn_bias_bf16 = rnn_bias_bf16.data_ptr() if rnn_bias_bf16 is not None else 0
    args.markov_w1_bf16 = markov_w1_bf16.data_ptr()
    args.fold_q_words = fold_q_words.data_ptr()
    args.fold_scales_f16 = fold_scales_f16.data_ptr()
    args.fold_bias_bf16 = fold_bias_bf16.data_ptr() if fold_bias_bf16 is not None else 0
    args.anchor_tokens = anc_c.data_ptr()
    args.draft_hidden = hid_c.data_ptr()
    args.f_rnn_bf16 = frnn_c.data_ptr()
    args.base_logits = base_c.data_ptr()
    args.state_buf = sc["state_buf"].data_ptr()
    args.latent_buf = sc["latent_buf"].data_ptr()
    args.part_val = sc["part_val"].data_ptr()
    args.part_rest = sc["part_sec"].data_ptr()
    args.part_idx = sc["part_idx"].data_ptr()
    args.barrier = sc["barrier"].data_ptr()
    args.out_tokens = out_tokens.data_ptr()
    args.out_verify_ids = out_verify_ids.data_ptr() if out_verify_ids is not None else 0
    args.out_log_odds = out_log_odds.data_ptr() if out_log_odds is not None else 0
    args.est_slope = est_slope.data_ptr() if est_slope is not None else 0
    args.est_intercepts = est_intercepts.data_ptr() if est_intercepts is not None else 0
    args.out_predictions = out_predictions.data_ptr() if out_predictions is not None else 0
    args.B = B
    args.gamma = gamma
    args.vocab_limit = int(vocab_limit)
    args.base_stride = int(base_c.stride(1))
    args.hidden_step_stride = int(hid_c.stride(1))
    args.step_softcap = float(step_softcap)

    lib = _build_or_load_lib()
    c_sz = int(lib.st_draft_markov_walk_desc_size())
    py_sz = ctypes.sizeof(MarkovWalkArgs)
    if c_sz != py_sz:
        raise RuntimeError(f"MarkovWalkArgs ABI mismatch: C++={c_sz} vs Py={py_sz}")
    rc = lib.st_draft_markov_walk_fused_w4(
        ctypes.byref(args), sc["max_part_slots"], _use_pdl(dev), _cuda_stream_ptr(dev)
    )
    if rc != 0:
        raise RuntimeError(f"st_draft_markov_walk_fused_w4 failed with rc={rc}")
    return out_tokens
