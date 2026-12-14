# SPDX-License-Identifier: FSL-1.1-ALv2
"""QAH-validated `glob8_k4_v3_pk8` TurboQuant Global KV pool & attention runner for SGLang.

Replaces ONLY the 8 global-attention visits (`full_kv_pool`) with packed 132 B/head/tok
TurboQuant storage while keeping all 40 sliding-window visits on SGLang's native BF16 SWA pool.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

from sglang.srt.mem_cache.memory_pool import KVCache
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

from .. import ops

logger = logging.getLogger(__name__)
GB = 1024 * 1024 * 1024


def _default_pk_cap() -> int:
    raw = os.environ.get("SGLANG_TRELLIS_TQ_PK_CAP")
    if raw is None:
        default_cap = 16384
        if torch.cuda.is_available():
            try:
                total_vram = int(torch.cuda.get_device_properties(0).total_memory)
                if total_vram <= 24 * GB:
                    default_cap = 2048
            except Exception:
                pass
        val = default_cap
    else:
        val = max(32, int(raw))
    return (val + 31) & ~31


class TurboQuantGlobalKVPool(KVCache):
    """Slot-indexed `glob8_k4_v3_pk8` KV storage (132 B/head/tok + exact BF16 pos<8 prefix).

    Physical tensors per global-attention visit (`layer_num` == 8 for Inkling-2-Mini):
      - `tq_words`:  [layer_num, total_slots, head_num, 32] int32   (128 B/head/tok)
      - `tq_scales`: [layer_num, total_slots, head_num]     int32   (  4 B/head/tok)
      - `pk_k_rot`:  [layer_num, pk_cap, head_num, head_dim] bf16   (exact rotated pos<8 K)
      - `pk_v_rot`:  [layer_num, pk_cap, head_num, head_dim] bf16   (exact rotated pos<8 V)
    Shared lock-free GPU prefix allocator across all global visits:
      - `loc_to_pk`: [total_slots] int32   (-1 unless slot stores a pos < 8 prefix token)
      - `pk_bitmap`: [pk_cap // 32] int32  (wait-free GPU allocation bitmap)
      - `pk_hint`:   [1] int32             (rolling scan start)
    """

    def __init__(
        self,
        size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        device: str,
        page_size: int = 1,
        enable_memory_saver: bool = False,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        allocation_label: Optional[str] = "TurboQuantGlobal",
        post_capture_active: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            size=size,
            page_size=page_size,
            dtype=dtype,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
            start_layer=start_layer,
            end_layer=end_layer,
            allocation_label=allocation_label,
        )
        self.head_num = int(head_num)
        self.head_dim = int(head_dim)
        self.post_capture_active = bool(post_capture_active)
        self.total_slots = int(size) + int(page_size)
        self.pk_cap = _default_pk_cap()

        with self.memory_saver_adapter.region("kv_cache"):
            self.tq_words = torch.zeros(
                (self.layer_num, self.total_slots, self.head_num, 32),
                dtype=torch.int32,
                device=self.device,
            )
            self.tq_scales = torch.zeros(
                (self.layer_num, self.total_slots, self.head_num),
                dtype=torch.int32,
                device=self.device,
            )
            self.loc_to_pk = torch.full(
                (self.total_slots,), -1, dtype=torch.int32, device=self.device
            )
            self.pk_bitmap = torch.zeros(
                (self.pk_cap // 32,), dtype=torch.int32, device=self.device
            )
            self.pk_hint = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.pk_k_rot = torch.zeros(
                (self.layer_num, self.pk_cap, self.head_num, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.pk_v_rot = torch.zeros(
                (self.layer_num, self.pk_cap, self.head_num, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )

        self._finalize_allocation_log(self.size)

    @property
    def post_capture_backed_bytes(self) -> int:
        k_b, v_b = self.get_kv_size_bytes()
        return k_b + v_b

    def _finalize_backing_tokens(self, final_num_tokens: int) -> None:
        # Keep existing GPU allocations in place so captured CUDA Graph pointers never move.
        self.size = int(final_num_tokens)

    def clear(self) -> None:
        self.loc_to_pk.fill_(-1)
        self.pk_bitmap.zero_()
        self.pk_hint.zero_()

    def get_v_head_dim(self) -> int:
        return self.head_dim

    def get_kv_size_bytes(self) -> Tuple[int, int]:
        k_bytes = self.tq_words.numel() * self.tq_words.element_size() + (
            self.pk_k_rot.numel() * self.pk_k_rot.element_size()
        )
        v_bytes = (
            self.tq_scales.numel() * self.tq_scales.element_size()
            + self.pk_v_rot.numel() * self.pk_v_rot.element_size()
            + self.loc_to_pk.numel() * self.loc_to_pk.element_size()
            + self.pk_bitmap.numel() * self.pk_bitmap.element_size()
        )
        return int(k_bytes), int(v_bytes)

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.tq_words[layer_id - self.start_layer]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.tq_scales[layer_id - self.start_layer]

    def get_kv_buffer(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = layer_id - self.start_layer
        return self.tq_words[idx], self.tq_scales[idx]

    def get_kv_scale_buffer(self, layer_id: int):
        return None

    def get_kv_scale_buf_infos(self):
        return [], [], []

    def get_contiguous_buf_infos(self):
        ptrs = [self.tq_words[i].data_ptr() for i in range(self.layer_num)]
        row_bytes_w = self.head_num * 32 * 4
        lens = [self.total_slots * row_bytes_w] * self.layer_num
        item_lens = [row_bytes_w * self.page_size] * self.layer_num
        return ptrs, lens, item_lens

    def set_kv_buffer(self, layer, loc, cache_k, cache_v, k_scale=1.0, v_scale=1.0, layer_id_override=None):
        raise NotImplementedError(
            "TurboQuantGlobalKVPool writes via `run_tq_global_attention` / `ops.tq_store_slots`."
        )

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        self.tq_words[:, tgt_loc] = self.tq_words[:, src_loc]
        self.tq_scales[:, tgt_loc] = self.tq_scales[:, src_loc]
        # Transfer prefix mapping ownership cleanly if moved slots belong to pos < 8.
        src_pk = self.loc_to_pk[src_loc]
        self.loc_to_pk[tgt_loc] = src_pk

    def get_cpu_copy(self, indices: torch.Tensor, mamba_indices=None, req_pool_index=None):
        idx = indices.to(device=self.tq_words.device)
        pk_ids = self.loc_to_pk[idx]
        has_pk = pk_ids >= 0
        pk_data = None
        if bool(torch.any(has_pk).item()):
            valid_pk = pk_ids[has_pk]
            pk_data = (
                has_pk.cpu(),
                self.pk_k_rot[:, valid_pk].cpu(),
                self.pk_v_rot[:, valid_pk].cpu(),
            )
        return {
            "words": self.tq_words[:, idx].cpu(),
            "scales": self.tq_scales[:, idx].cpu(),
            "pk": pk_data,
        }

    def load_cpu_copy(self, kv_cache_cpu, indices: torch.Tensor, mamba_indices=None, req_pool_index=None):
        idx = indices.to(device=self.tq_words.device)
        self.tq_words[:, idx] = kv_cache_cpu["words"].to(device=self.tq_words.device, non_blocking=True)
        self.tq_scales[:, idx] = kv_cache_cpu["scales"].to(device=self.tq_scales.device, non_blocking=True)
        self.loc_to_pk[idx] = -1
        pk_data = kv_cache_cpu.get("pk")
        if pk_data is not None:
            has_pk_cpu, pk_k_cpu, pk_v_cpu = pk_data
            target_locs = idx[has_pk_cpu.to(device=idx.device)]
            if target_locs.numel() > 0:
                # Re-allocate pk slots on CPU outside CUDA graph using bitmap scan.
                bm = self.pk_bitmap.cpu().tolist()
                alloc_ids = []
                for wi, word in enumerate(bm):
                    uword = word & 0xFFFFFFFF
                    if uword == 0xFFFFFFFF:
                        continue
                    for bit in range(32):
                        if not (uword & (1 << bit)):
                            uword |= 1 << bit
                            alloc_ids.append((wi << 5) | bit)
                            if len(alloc_ids) == target_locs.numel():
                                break
                    bm[wi] = uword if uword < 0x80000000 else uword - 0x100000000
                    if len(alloc_ids) == target_locs.numel():
                        break
                if alloc_ids:
                    n = len(alloc_ids)
                    self.pk_bitmap.copy_(torch.tensor(bm, dtype=torch.int32, device=self.device))
                    pk_t = torch.tensor(alloc_ids, dtype=torch.int32, device=self.device)
                    self.loc_to_pk[target_locs[:n]] = pk_t
                    self.pk_k_rot[:, pk_t] = pk_k_cpu[:, :n].to(device=self.device, non_blocking=True)
                    self.pk_v_rot[:, pk_t] = pk_v_cpu[:, :n].to(device=self.device, non_blocking=True)


class TurboQuantSWAKVPool(SWAKVPool):
    """Hybrid SWA + TurboQuant Global KV pool (BF16 on 40 sliding visits, TQ on 8 global visits)."""

    def __init__(self, *args, full_kv_pool_class=None, **kwargs) -> None:
        super().__init__(
            *args,
            full_kv_pool_class=full_kv_pool_class or TurboQuantGlobalKVPool,
            **kwargs,
        )

    def get_v_head_dim(self) -> int:
        return self.head_dim


def get_token_to_kv_pool(forward_batch):
    """Compat accessor: SGLang <=ddaf816 keeps pools on ForwardBatch, >=f157ba0e on forward_context."""
    pool = getattr(forward_batch, "token_to_kv_pool", None)
    if pool is not None:
        return pool
    from sglang.srt.model_executor.forward_context import get_attn_backend

    return get_attn_backend().token_to_kv_pool


def get_req_to_token_pool(forward_batch):
    """Compat accessor for `req_to_token_pool` across SGLang revisions."""
    pool = getattr(forward_batch, "req_to_token_pool", None)
    if pool is not None:
        return pool
    from sglang.srt.model_executor.forward_context import get_attn_backend

    return get_attn_backend().req_to_token_pool


def resolve_tq_global_pool(token_to_kv_pool, cache_layer_id: int) -> tuple[Optional[TurboQuantGlobalKVPool], int]:
    """Return `(TurboQuantGlobalKVPool, pool_layer_idx)` if `cache_layer_id` uses TQ, else `(None, -1)`."""
    if isinstance(token_to_kv_pool, SWAKVPool) and isinstance(
        token_to_kv_pool.full_kv_pool, TurboQuantGlobalKVPool
    ):
        mapping = token_to_kv_pool.layers_mapping.get(cache_layer_id)
        if mapping is not None and not mapping[1]:
            return token_to_kv_pool.full_kv_pool, mapping[0]
    if isinstance(token_to_kv_pool, TurboQuantGlobalKVPool):
        return token_to_kv_pool, cache_layer_id - token_to_kv_pool.start_layer
    return None, -1


def _query_req_and_seqlens(
    forward_batch,
    tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build per-query `(query_req_idx [T], query_seq_len [T], max_seq_len_hint)` without CUDA Graph syncs."""
    mode = forward_batch.forward_mode
    req_idx = forward_batch.req_pool_indices
    seq_lens = forward_batch.seq_lens

    if mode.is_decode():
        q_req = req_idx
        q_sl = seq_lens
    elif mode.is_target_verify():
        batch_size = int(req_idx.shape[0])
        spec_info = forward_batch.spec_info
        layout = getattr(spec_info, "ragged_verify_layout", None) if spec_info is not None else None
        if layout is not None:
            from sglang.srt.speculative.ragged_verify import ragged_verify_token_rows

            rows = ragged_verify_token_rows(layout, tokens)
            valid = rows < batch_size
            safe_rows = rows.clamp(max=max(batch_size - 1, 0))
            q_req = req_idx[safe_rows]
            total_sl = seq_lens + layout.verify_lens.to(dtype=seq_lens.dtype)
            q_sl = torch.where(valid, total_sl[safe_rows], torch.zeros_like(total_sl[safe_rows]))
        else:
            draft_k = (
                int(spec_info.draft_token_num)
                if spec_info is not None and hasattr(spec_info, "draft_token_num")
                else max(1, tokens // max(batch_size, 1))
            )
            q_req = req_idx.repeat_interleave(draft_k)
            # SGLang TARGET_VERIFY seq_lens is prefix length before draft tokens; add draft_k!
            q_sl = (seq_lens + draft_k).repeat_interleave(draft_k)
    else:
        ext_lens = forward_batch.extend_seq_lens
        if ext_lens is not None:
            q_req = req_idx.repeat_interleave(ext_lens)
            q_sl = seq_lens.repeat_interleave(ext_lens)
        else:
            q_req = req_idx
            q_sl = seq_lens

    if get_is_capture_mode():
        # Never touch GPU `.item()` during CUDA Graph capture; pick SM-friendly split hint.
        env_splits = os.environ.get("SGLANG_TRELLIS_TQ_DECODE_SPLITS")
        max_sl = -int(env_splits) if env_splits else 8192
    elif getattr(forward_batch, "seq_lens_cpu", None) is not None and forward_batch.seq_lens_cpu.numel() > 0:
        max_sl = int(forward_batch.seq_lens_cpu.max().item())
    else:
        max_sl = 8192

    return q_req, q_sl, max_sl


def run_tq_global_attention(
    attn_mod,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_bias: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    cache_layer_id: int,
) -> torch.Tensor:
    """Execute slot-indexed `glob8_k4_v3_pk8` store + split-K GQA-3 attention + inv-RHT + gate + sink."""
    tq_pool, pool_layer_idx = resolve_tq_global_pool(get_token_to_kv_pool(forward_batch), cache_layer_id)
    assert tq_pool is not None, f"Global layer {cache_layer_id} is not backed by TurboQuantGlobalKVPool"

    tokens = int(q.shape[0])
    q_3d = q.reshape(tokens, attn_mod.num_tp_heads, attn_mod.head_dim)
    k_3d = k.reshape(tokens, attn_mod.num_tp_kv_heads, attn_mod.head_dim)
    v_3d = v.reshape(tokens, attn_mod.num_tp_kv_heads, attn_mod.head_dim)
    rel_3d = rel_bias.reshape(tokens, attn_mod.num_tp_heads, attn_mod.rel_extent)
    gate_3d = gate.reshape(tokens, attn_mod.num_tp_heads, attn_mod.head_dim)
    sinks_2d = sinks.reshape(tokens, attn_mod.num_tp_heads)

    signs = attn_mod._tq_signs
    tq_words = tq_pool.tq_words[pool_layer_idx]
    tq_scales = tq_pool.tq_scales[pool_layer_idx]
    pk_k_rot = tq_pool.pk_k_rot[pool_layer_idx]
    pk_v_rot = tq_pool.pk_v_rot[pool_layer_idx]

    # Store new K/V tokens into their physical SGLang slots; visit 0 manages lock-free pk_bitmap.
    ops.tq_store_slots(
        k_3d,
        v_3d,
        forward_batch.out_cache_loc,
        positions,
        signs,
        tq_words,
        tq_scales,
        loc_to_pk=tq_pool.loc_to_pk,
        pk_bitmap=tq_pool.pk_bitmap,
        pk_hint=tq_pool.pk_hint,
        pk_k_rot=pk_k_rot,
        pk_v_rot=pk_v_rot,
        pk_cap=tq_pool.pk_cap,
        manage_pk=(pool_layer_idx == 0),
    )

    q_req, q_sl, max_sl = _query_req_and_seqlens(forward_batch, tokens)
    if max_sl < 0:
        num_splits = max(1, min(-max_sl, 64))
    else:
        sm_count = ops._CACHED_CAPS.get(q.device.index or 0, (128,))[0]
        num_splits = ops.compute_tq_splits(tokens, max_sl, sm_count)

    out_3d = ops.tq_attn_gqa3(
        q_3d,
        tq_words,
        tq_scales,
        get_req_to_token_pool(forward_batch).req_to_token,
        q_req,
        positions,
        q_sl,
        signs,
        rel_3d,
        sinks_2d,
        gate_3d,
        num_splits=num_splits,
        loc_to_pk=tq_pool.loc_to_pk,
        pk_k_rot=pk_k_rot,
        pk_v_rot=pk_v_rot,
    )
    return out_3d.reshape(tokens, attn_mod.num_tp_heads * attn_mod.head_dim)
