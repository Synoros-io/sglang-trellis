# SPDX-License-Identifier: FSL-1.1-ALv2
"""Direct packed checkpoint loader for `t3_qah_p3_final` (9.45 GB Box-12 Trellis + b5c + TQ).

Loads exact float32 Trellis tables, packs per-layer mixed-bit b in {2,3,4,5} experts into
GPU-resident `TrellisExpertMeta` arrays, swizzles 5-bit `b5c` dense/unembed matrices, and
yields healed BF16/FP32 dense overrides — never allocating unpacked BF16/NVFP4 expert weights.
"""

from __future__ import annotations

import glob
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import torch
from safetensors import safe_open

from .ops import (
    prepare_trellis_h4_tables,
    swizzle_b5c_hmma,
    swizzle_b5c_rg8,
    swizzle_trellis_packed,
)

NUM_LAYERS = 24
NUM_EXPERTS = 128
HIDDEN_SIZE = 2304
INTER_SIZE = 1152

# Exact order matching SGLang Inkling2Attention.split_sizes: [k, v, q, r, gate] (total 8,576 rows = 268 rgs).
KVQR_B5C_PROJS = (
    ("wk_dv", 1024),
    ("wv_dv", 1024),
    ("wq_du", 3072),
    ("wr_du", 384),
    ("gate_attn", 3072),
)


@dataclass
class PackedB5C:
    words: torch.Tensor   # [rg16, cc4, 320] or [rg8, cc4, 160] int32 (uint32 bits)
    scales: torch.Tensor  # [rg16, cc4, 32]  or [rg8, cc4, 16]  int32 (packed fp16x2 bits)
    rows: int
    cols: int
    layout: str = "rg16"


@dataclass
class PackedTrellisLayer:
    # Keep backing tensors alive on device (or pinned UVA host RAM) so raw pointers stay valid.
    backing_tensors: list[torch.Tensor]
    gu_metas: torch.Tensor  # [128 * 24] uint8 (device TrellisExpertMeta[128])
    dn_metas: torch.Tensor  # [128 * 24] uint8 (device TrellisExpertMeta[128])
    gpu_bytes: int = 0
    uva_experts: int = 0


def _find_dense_file(ckpt_dir: Path) -> Path:
    matches = sorted(ckpt_dir.glob("dense*.safetensors"))
    if not matches:
        raise FileNotFoundError(f"No dense*.safetensors found in {ckpt_dir}")
    return matches[0]


def load_trellis_tables_f32(ckpt_dir: str | Path, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Load exact float32 Trellis tables [1024], [2048], [4096], [8192] (0.000% extra error)."""
    root = Path(ckpt_dir)
    tables = []
    for bits in (2, 3, 4, 5):
        p = root / f"trellis-table-{bits}bit.safetensors"
        with safe_open(str(p), framework="pt", device="cpu") as f:
            t = f.get_tensor("table").to(dtype=torch.float32).reshape(-1).contiguous()
        expected = 512 << (bits - 1)
        if t.numel() != expected:
            raise ValueError(f"{p}: expected {expected} float32 entries, got {t.numel()}")
        tables.append(t.to(device=device, non_blocking=True))
    return tuple(tables)


def load_trellis_h4_tables(
    tables_f32: tuple[torch.Tensor, ...], device: torch.device
) -> torch.Tensor:
    """Build compact L2-resident H4 + uint8(E_qah) & BF16 MMA table struct (~92.5 KiB)."""
    t2, t3, t4, t5 = (t.detach().to(device="cpu", dtype=torch.float32).contiguous() for t in tables_f32)
    h4_cpu = prepare_trellis_h4_tables(t2, t3, t4, t5)
    return h4_cpu.to(device=device, non_blocking=True)


def load_b5c_kvqr(ckpt_dir: str | Path, layer_id: int, device: torch.device) -> PackedB5C:
    """Pack [wk_dv, wv_dv, wq_du, wr_du, gate_attn] into one contiguous Wave32 b5c tensor."""
    dense_path = _find_dense_file(Path(ckpt_dir))
    words_list = []
    scales_list = []
    total_rows = 0
    with safe_open(str(dense_path), framework="pt", device="cpu") as f:
        for proj, expected_rows in KVQR_B5C_PROJS:
            prefix = f"layers.{layer_id}.attn.{proj}.weight"
            nums = f.get_tensor(f"{prefix}.numbers")
            scs = f.get_tensor(f"{prefix}.scales")
            if nums.shape != (expected_rows, HIDDEN_SIZE):
                raise ValueError(f"{prefix}: expected {(expected_rows, HIDDEN_SIZE)}, got {tuple(nums.shape)}")
            w, s = swizzle_b5c_hmma(nums, scs)
            words_list.append(w)
            scales_list.append(s)
            total_rows += expected_rows
    words = torch.cat(words_list, dim=0).contiguous().to(device=device, non_blocking=True)
    scales = torch.cat(scales_list, dim=0).contiguous().to(device=device, non_blocking=True)
    return PackedB5C(words=words, scales=scales, rows=total_rows, cols=HIDDEN_SIZE)


def load_b5c_matrix(
    ckpt_dir: str | Path,
    key_prefix: str,
    device: torch.device,
    *,
    pad_rows: Optional[int] = None,
    layout: str = "rg16",
) -> PackedB5C:
    """Pack a single b5c projection (`wo_ud` as `rg8`, `unembed` as `rg16`)."""
    dense_path = _find_dense_file(Path(ckpt_dir))
    with safe_open(str(dense_path), framework="pt", device="cpu") as f:
        nums = f.get_tensor(f"{key_prefix}.numbers")
        scs = f.get_tensor(f"{key_prefix}.scales")
    rows, cols = nums.shape
    if pad_rows is not None and pad_rows > rows:
        nums_p = torch.zeros((pad_rows, cols), dtype=nums.dtype)
        nums_p[:rows].copy_(nums)
        scs_p = torch.zeros((pad_rows, scs.shape[1]), dtype=scs.dtype)
        scs_p[:rows].copy_(scs)
        nums, scs, rows = nums_p, scs_p, pad_rows
    if layout == "rg8":
        w, s = swizzle_b5c_rg8(nums, scs)
    elif layout == "rg16":
        w, s = swizzle_b5c_hmma(nums, scs)
    else:
        raise ValueError(f"Unsupported b5c layout: {layout}")
    return PackedB5C(
        words=w.to(device=device, non_blocking=True),
        scales=s.to(device=device, non_blocking=True),
        rows=rows,
        cols=cols,
        layout=layout,
    )


def _load_trellis_proj_metas(
    ckpt_dir: Path,
    layer_id: int,
    proj: str,  # "gate-up" or "down"
    rows: int,
    cols: int,
    device: torch.device,
    *,
    uva_budget_bytes: Optional[list[int]] = None,
) -> tuple[torch.Tensor, list[torch.Tensor], int, int]:
    """Load all b in {2,3,4,5} safetensors for one MoE projection and build TrellisExpertMeta[128].

    When `uva_budget_bytes` (`[remaining_bytes]`) is provided (e.g. 6-8 GB GPUs like RTX A2000 /
    RTX 3070 Ti), experts beyond the remaining VRAM budget stay in page-locked UVA host memory
    (`pin_memory=True`) whose 64-bit pointer is directly readable by CUDA Trellis kernels.
    """
    backing: list[torch.Tensor] = []
    # struct TrellisExpertMeta { const uint32_t *words; const uint8_t *starts; float scale; int bits; }; -> 24 B
    meta_records: list[Optional[tuple[int, int, float, int]]] = [None] * NUM_EXPERTS
    rg_count = rows // 32
    cc2_count = cols // 64
    gpu_bytes = 0
    uva_experts = 0

    for bits in (2, 3, 4, 5):
        pattern = str(ckpt_dir / f"layer{layer_id}.{proj}.*.b{bits}.safetensors")
        files = sorted(glob.glob(pattern))
        if not files:
            continue
        with safe_open(files[0], framework="pt", device="cpu") as f:
            experts = f.get_tensor("experts").to(torch.int64).tolist()
            eb = len(experts)
            planes = torch.stack([f.get_tensor(f"plane.{p}") for p in range(bits)], dim=0)
            starts_cpu = f.get_tensor("start_state").to(torch.uint8).contiguous()
            scales_cpu = f.get_tensor("scale").to(torch.float32).tolist()

        words_cpu = swizzle_trellis_packed(planes, bits)
        exp_words_bytes = rg_count * cc2_count * bits * 64 * 4
        exp_starts_bytes = rows
        per_exp_bytes = exp_words_bytes + exp_starts_bytes

        n_gpu = eb
        if uva_budget_bytes is not None and device.type == "cuda":
            n_gpu = max(0, min(eb, uva_budget_bytes[0] // per_exp_bytes))

        if n_gpu == eb:
            words_dev = words_cpu.to(device=device, non_blocking=True)
            starts_dev = starts_cpu.to(device=device, non_blocking=True)
            backing.extend((words_dev, starts_dev))
            if uva_budget_bytes is not None:
                uva_budget_bytes[0] -= eb * per_exp_bytes
            gpu_bytes += eb * per_exp_bytes
            w_base = words_dev.data_ptr()
            s_base = starts_dev.data_ptr()
            for local_i, exp_id in enumerate(experts):
                meta_records[exp_id] = (
                    w_base + local_i * exp_words_bytes,
                    s_base + local_i * exp_starts_bytes,
                    float(scales_cpu[local_i]),
                    bits,
                )
        else:
            if n_gpu > 0:
                w_gpu = words_cpu[:n_gpu].contiguous().to(device=device, non_blocking=True)
                s_gpu = starts_cpu[:n_gpu].contiguous().to(device=device, non_blocking=True)
                backing.extend((w_gpu, s_gpu))
                uva_budget_bytes[0] -= n_gpu * per_exp_bytes  # type: ignore[index]
                gpu_bytes += n_gpu * per_exp_bytes
                wg_base, sg_base = w_gpu.data_ptr(), s_gpu.data_ptr()
                for local_i in range(n_gpu):
                    meta_records[experts[local_i]] = (
                        wg_base + local_i * exp_words_bytes,
                        sg_base + local_i * exp_starts_bytes,
                        float(scales_cpu[local_i]),
                        bits,
                    )
            w_uva = words_cpu[n_gpu:].contiguous().pin_memory()
            s_uva = starts_cpu[n_gpu:].contiguous().pin_memory()
            backing.extend((w_uva, s_uva))
            uva_experts += eb - n_gpu
            wu_base, su_base = w_uva.data_ptr(), s_uva.data_ptr()
            for local_i in range(n_gpu, eb):
                off = local_i - n_gpu
                meta_records[experts[local_i]] = (
                    wu_base + off * exp_words_bytes,
                    su_base + off * exp_starts_bytes,
                    float(scales_cpu[local_i]),
                    bits,
                )

    missing = [e for e, rec in enumerate(meta_records) if rec is None]
    if missing:
        raise ValueError(f"layer{layer_id}.{proj}: missing experts {missing[:8]} (total {len(missing)})")

    blob = bytearray()
    for w_ptr, s_ptr, sc, b in meta_records:  # type: ignore[misc]
        blob.extend(struct.pack("<QQfi", w_ptr, s_ptr, sc, b))
    meta_tensor = torch.frombuffer(blob, dtype=torch.uint8).clone().to(device=device)
    return meta_tensor, backing, gpu_bytes, uva_experts


def load_trellis_layer(
    ckpt_dir: str | Path,
    layer_id: int,
    device: torch.device,
    *,
    uva_budget_bytes: Optional[list[int]] = None,
) -> PackedTrellisLayer:
    root = Path(ckpt_dir)
    gu_meta, gu_back, gu_b, gu_uva = _load_trellis_proj_metas(
        root, layer_id, "gate-up", HIDDEN_SIZE, HIDDEN_SIZE, device, uva_budget_bytes=uva_budget_bytes
    )
    dn_meta, dn_back, dn_b, dn_uva = _load_trellis_proj_metas(
        root, layer_id, "down", HIDDEN_SIZE, INTER_SIZE, device, uva_budget_bytes=uva_budget_bytes
    )
    return PackedTrellisLayer(
        backing_tensors=gu_back + dn_back,
        gu_metas=gu_meta,
        dn_metas=dn_meta,
        gpu_bytes=gu_b + dn_b,
        uva_experts=max(gu_uva, dn_uva),
    )


def load_tq_signs(ckpt_dir: str | Path, device: torch.device) -> torch.Tensor:
    """Load [24, 128] float32 TurboQuant RHT signs from the healed dense checkpoint."""
    override_path = os.environ.get("SGLANG_TRELLIS_TQ_SIGNS")
    if override_path:
        with safe_open(override_path, framework="pt", device="cpu") as f:
            key = "turboquant_kv.signs" if "turboquant_kv.signs" in f.keys() else next(iter(f.keys()))
            return f.get_tensor(key).to(dtype=torch.float32, device=device).contiguous()
    dense_path = _find_dense_file(Path(ckpt_dir))
    with safe_open(str(dense_path), framework="pt", device="cpu") as f:
        return f.get_tensor("turboquant_kv.signs").to(dtype=torch.float32, device=device).contiguous()


def iter_healed_dense_overrides(ckpt_dir: str | Path) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yield healed non-b5c dense tensors mapped to SGLang `Inkling2ForConditionalGeneration` param names."""
    dense_path = _find_dense_file(Path(ckpt_dir))
    with safe_open(str(dense_path), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            if k.endswith((".numbers", ".scales")) or k == "turboquant_kv.signs":
                continue
            if not k.endswith(".raw"):
                continue
            sgl_name = "llm." + k[: -len(".raw")]
            yield sgl_name, f.get_tensor(k)
