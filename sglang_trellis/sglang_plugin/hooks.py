# SPDX-License-Identifier: FSL-1.1-ALv2
"""Out-of-tree SGLang `HookRegistry` wiring for Inkling-2 Trellis + b5c + TurboQuant Global KV.

Stays 100% inert unless `SGLANG_TRELLIS_CKPT_DIR` is set in the environment, so non-Trellis
SGLang workloads experience zero overhead or behavior change.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from sglang.srt.plugins.hook_registry import HookRegistry, HookType

from .. import loader, ops

logger = logging.getLogger(__name__)

_INSTALLED = False

# Base checkpoint weight leaves replaced by packed Trellis / b5c tensors from SGLANG_TRELLIS_CKPT_DIR.
_SKIP_B5C_ATTN_PROJS = ("wk_dv", "wv_dv", "wq_du", "wr_du", "gate_attn", "wo_ud")
_SKIP_MOE_TOKENS = (
    ".mlp.w13_weight",
    ".mlp.w2_weight",
    ".mlp.experts.w13_",
    ".mlp.experts.w2_",
)


def get_trellis_ckpt_dir() -> Optional[Path]:
    raw = os.environ.get("SGLANG_TRELLIS_CKPT_DIR")
    if not raw:
        return None
    p = Path(raw)
    if not p.is_dir():
        raise FileNotFoundError(f"SGLANG_TRELLIS_CKPT_DIR does not exist: {p}")
    return p


def _is_hip() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _around_inkling_hip_validate(original_fn, cfg):
    if get_trellis_ckpt_dir() is None:
        return original_fn(cfg)
    if "megamoe" in (cfg.moe_a2a_backend, cfg.moe_runner_backend):
        raise ValueError(
            "Inkling2's MegaMoE runs DeepGEMM kernels over CUDA symmetric "
            "memory; on ROCm its experts run their own kernels with an "
            "expert-parallel all-reduce. Drop --moe-a2a-backend / "
            "--moe-runner-backend megamoe."
        )


def _tq_kv_enabled() -> bool:
    return os.environ.get("SGLANG_TRELLIS_DISABLE_TQ_KV", "0") != "1"


def _is_replaced_base_weight(name: str) -> bool:
    if name in ("llm.unembed.weight", "llm.lm_head.weight"):
        return True
    if any(tok in name for tok in _SKIP_MOE_TOKENS):
        return True
    if ".attn." in name:
        for proj in _SKIP_B5C_ATTN_PROJS:
            if f".attn.{proj}." in name:
                return True
        if ".attn.qkvr." in name or ".attn.kvqr." in name:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Prevent 14+ GB dead NVFP4/BF16 allocations during Inkling2 model init
# ---------------------------------------------------------------------------
def _around_moe_init(original_fn, self, config, layer_id, prefix, quant_config):
    if get_trellis_ckpt_dir() is None:
        return original_fn(self, config, layer_id, prefix, quant_config)
    from sglang.srt.models.inkling_common.inkling2_moe import Inkling2Gate
    from sglang.srt.runtime_context import get_parallel
    from .modules import Inkling2TrellisExperts

    nn.Module.__init__(self)
    parallel = get_parallel()
    if parallel.moe_dp_size != 1 or parallel.moe_ep_size != 1 or parallel.moe_tp_size != 1:
        raise ValueError("sglang-trellis currently supports single-GPU execution (TP=1, EP=1, DP=1)")
    self.gate = Inkling2Gate(config)
    self.experts = Inkling2TrellisExperts(config, layer_id=layer_id)


def _after_attn_init(result, self, config, layer_id, is_local, prefix=""):
    if get_trellis_ckpt_dir() is None:
        return result
    from .modules import B5CKVQRLinear, B5CLinear

    if self.tp_size != 1:
        raise ValueError("sglang-trellis attention currently supports single-GPU execution (attn TP=1)")
    dev = self.kvqr.weight.device
    dtype = self.kvqr.weight.dtype
    self.kvqr = B5CKVQRLinear(
        config.hidden_size,
        self.split_sizes,
        device=dev,
        dtype=dtype,
    )
    self.wo_ud = B5CLinear(
        self.head_dim * self.num_total_heads,
        config.hidden_size,
        out_dtype=dtype,
    )
    self._tq_signs = None
    return result


def _after_llm_init(result, self, config, quant_config, prefix):
    if get_trellis_ckpt_dir() is None:
        return result
    from .modules import B5CLMHeadQuantMethod

    out_dtype = (
        quant_config.unembed_output_dtype
        if quant_config is not None
        else torch.float32
    )
    dev = self.lm_head.weight.device
    dtype = self.lm_head.weight.dtype
    vocab_rows = int(self.lm_head.weight.shape[0])
    # Replace the ~926 MB dense BF16 lm_head with a 0-col placeholder that preserves
    # `.weight.dtype`, `.weight.shape[0]`, and `.weight.device` for SGLang internals.
    self.lm_head.weight = nn.Parameter(
        torch.empty((vocab_rows, 0), dtype=dtype, device=dev),
        requires_grad=False,
    )
    self.lm_head.quant_method = B5CLMHeadQuantMethod(out_dtype=out_dtype)

    # On <=24 GB ROCm GPUs (e.g. 16 GB RX 9060 XT), keep the 922 MB BF16 embed_tokens table
    # in zero-copy pinned host memory so both bare and DSpark stay well within <=13.8 GB VRAM
    # with 100% bit-exact BF16 embeddings and HIP-graph-safe gather (~4 us for 8 tokens).
    if (
        _is_hip()
        and dev.type == "cuda"
        and os.environ.get("SGLANG_TRELLIS_HIP_PINNED_EMBED", "1") != "0"
        and getattr(self.embed_tokens, "tp_size", 1) == 1
        and self.embed_tokens.weight.dtype == torch.bfloat16
        and int(self.embed_tokens.weight.shape[1]) % 8 == 0
        and int(torch.cuda.get_device_properties(dev).total_memory) <= int(24.5 * (1024 ** 3))
    ):
        emb = self.embed_tokens
        evocab, ehidden = int(emb.weight.shape[0]), int(emb.weight.shape[1])
        pinned = torch.zeros((evocab, ehidden), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        dev_ptr = ops.hip_host_device_ptr(pinned)
        emb._st_pinned_weight = pinned
        emb._st_pinned_dev_ptr = dev_ptr
        emb._st_vocab_size = evocab
        emb._st_hidden_size = ehidden
        emb.weight = nn.Parameter(
            torch.empty((evocab, 0), dtype=torch.bfloat16, device=dev),
            requires_grad=False,
        )

        def _pinned_embed_forward(input_ids: torch.Tensor) -> torch.Tensor:
            return ops.hip_embed_gather_bf16(dev_ptr, input_ids, evocab, ehidden)

        emb.forward = _pinned_embed_forward
    return result


# ---------------------------------------------------------------------------
# 2. Direct packed weight loading (base small params + Trellis/b5c/healed/TQ)
# ---------------------------------------------------------------------------
def _around_load_weights(original_fn, self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
    ckpt_dir = get_trellis_ckpt_dir()
    if ckpt_dir is None or self.llm is None:
        return original_fn(self, weights)
    from sglang.srt.model_loader.weight_utils import default_weight_loader

    params = dict(self.named_parameters())
    loaded: set[str] = set()

    # Step A: stream only small non-quantized params from the base Inkling-2-Mini checkpoint.
    for checkpoint_name, weight in weights:
        name = checkpoint_name.removeprefix("model.")
        if self._should_skip_weight(name):
            continue
        if _is_replaced_base_weight(name):
            continue
        name = name.replace(".embed.weight", ".embed_tokens.weight")
        name = name.replace(".embed_tokens.embed_norm.", ".embed_norm.")
        name = name.replace(".embed.embed_norm.", ".embed_norm.")
        if ".attn.attn_sink_proj.weight" in name:
            name = name.replace(".attn.attn_sink_proj.weight", ".attn.kvqr.sink_weight")
        if name not in params:
            raise ValueError(f"Unrecognized base checkpoint tensor in Trellis load: {checkpoint_name} -> {name}")
        if name == "llm.embed_tokens.weight" and hasattr(self.llm.embed_tokens, "_st_pinned_weight"):
            pinned = self.llm.embed_tokens._st_pinned_weight
            w_cpu = weight if weight.dtype == pinned.dtype else weight.to(dtype=pinned.dtype)
            pinned[: int(w_cpu.shape[0])].copy_(w_cpu)
            loaded.add(name)
            continue
        param = params[name]
        w = weight if weight.dtype == param.dtype else weight.to(dtype=param.dtype)
        param_loader = getattr(param, "weight_loader", default_weight_loader)
        param_loader(param, w)
        loaded.add(name)

    device = self.llm.embed_tokens.weight.device

    # Step B: apply healed dense overrides (attn_res, attn_sconv, mlp_sconv, controllers, loop queries).
    healed_count = 0
    for sgl_name, tensor in loader.iter_healed_dense_overrides(ckpt_dir):
        if sgl_name not in params:
            raise ValueError(f"Healed dense override {sgl_name} not found in Inkling2 model parameters")
        param = params[sgl_name]
        w = tensor if tensor.dtype == param.dtype else tensor.to(dtype=param.dtype)
        param_loader = getattr(param, "weight_loader", default_weight_loader)
        param_loader(param, w)
        loaded.add(sgl_name)
        healed_count += 1

    # Step C: load exact float32 Trellis tables, compact H4+u8 tables, packed b5c, Trellis MoE, TQ signs.
    tables_f32 = loader.load_trellis_tables_f32(ckpt_dir, device=device)
    self.llm._trellis_tables_f32 = tables_f32
    h4_tables = loader.load_trellis_h4_tables(tables_f32, device=device)
    self.llm._trellis_h4_tables = h4_tables

    tq_signs = loader.load_tq_signs(ckpt_dir, device=device)
    self.llm._tq_signs_all = tq_signs

    # Compute L2-pinned core layers dynamically from device L2 size (zero hardcoding):
    # Looped core layers (visited 3x/token) reuse b5c weights (~18.56 MB/layer) across passes
    # and across tokens when kept with L2::evict_last while all other weights stream evict_first.
    core_range = getattr(self.llm.config, "loop_core_layers", None)
    pin_layers: set[int] = set()
    if core_range is not None and os.environ.get("SGLANG_TRELLIS_DISABLE_L2_PIN") != "1":
        env_pin = os.environ.get("SGLANG_TRELLIS_L2_PIN_LAYERS")
        if env_pin is not None:
            n_pin = max(0, int(env_pin))
        else:
            l2_bytes = ops.get_cached_l2_bytes(device)
            # Reserve ~15% of L2 for activations/KV/tables; each core layer's b5c is ~18.56 MB
            # (fits 6 core layers = 111.4 MB in 128 MB Blackwell L2, 18/24 core visits warm!).
            b5c_per_layer = 18_560_000
            n_pin = int((0.85 * l2_bytes) // b5c_per_layer) if l2_bytes > 0 else 0
        core_ids = list(range(core_range.start, core_range.stop))
        pin_layers = set(core_ids[: min(n_pin, len(core_ids))])

    b1_mode_init = os.environ.get("SGLANG_TRELLIS_B1_MODE", "perop").strip().lower()
    wo_layout = "rg8" if b1_mode_init in ("split2", "split2_sep", "mega") else "rg16"
    wo_override = os.environ.get("SGLANG_TRELLIS_WO_LAYOUT", "").strip().lower()
    if wo_override:
        if wo_override not in ("rg8", "rg16"):
            raise ValueError("SGLANG_TRELLIS_WO_LAYOUT must be rg8 or rg16")
        wo_layout = wo_override
    for i, layer in enumerate(self.llm.layers):
        pin_i = i in pin_layers
        layer.attn.kvqr.load_packed(loader.load_b5c_kvqr(ckpt_dir, i, device=device), l2_pin=pin_i)
        layer.attn.wo_ud.load_packed(
            loader.load_b5c_matrix(ckpt_dir, f"layers.{i}.attn.wo_ud.weight", device=device, layout=wo_layout),
            l2_pin=pin_i,
        )
        layer.attn._rel_proj_T = (
            layer.attn.rel_logits_proj.proj.detach().transpose(0, 1).contiguous()
        )
        if not layer.is_local:
            layer.attn._tq_signs = tq_signs[i].contiguous()

    vocab_rows = int(self.llm.lm_head.weight.shape[0])
    self.llm.lm_head.quant_method.load_packed(
        loader.load_b5c_matrix(ckpt_dir, "unembed.weight", device=device, pad_rows=vocab_rows)
    )
    # Mark placeholder lm_head.weight as satisfied.
    loaded.add("llm.lm_head.weight")

    # Auto-enable zero-copy UVA pinned-host expert offloading on <14 GB GPUs (e.g. 6 GB RTX A2000,
    # 8 GB RTX 3070 Ti), placing 3x-visited looped core layers in GPU VRAM before 1x prelude/coda.
    uva_budget: Optional[list[int]] = None
    if device.type == "cuda" and os.environ.get("SGLANG_TRELLIS_UVA_OFFLOAD", "") != "0":
        env_budget_mb = os.environ.get("SGLANG_TRELLIS_UVA_EXPERT_BUDGET_MB")
        total_vram = int(torch.cuda.get_device_properties(device).total_memory)
        if env_budget_mb is not None:
            uva_budget = [max(0, int(env_budget_mb)) * 1024 * 1024]
        elif total_vram < int(13.5 * (1024 ** 3)):
            reserve_mb = int(
                os.environ.get(
                    "SGLANG_TRELLIS_UVA_RESERVE_MB",
                    "2560" if total_vram <= int(6.5 * (1024 ** 3)) else "3072",
                )
            )
            alloc_now = int(torch.cuda.memory_allocated(device))
            uva_budget = [max(0, total_vram - alloc_now - reserve_mb * 1024 * 1024)]

    layer_order = list(range(len(self.llm.layers)))
    if uva_budget is not None and core_range is not None:
        core_set = set(range(core_range.start, core_range.stop))
        layer_order = [i for i in layer_order if i in core_set] + [i for i in layer_order if i not in core_set]

    total_uva_experts = 0
    for i in layer_order:
        packed_l = loader.load_trellis_layer(ckpt_dir, i, device=device, uva_budget_bytes=uva_budget)
        total_uva_experts += packed_l.uva_experts
        self.llm.layers[i].mlp.experts.load_layer(packed_l, tables_f32, h4_tables)

    missing = set(params) - loaded
    if missing:
        raise ValueError(f"Missing checkpoint parameters after Trellis load: {sorted(missing)}")

    self.post_load_weights()
    if device.type == "cuda":
        ops.query_device_caps(device)
        ops.preallocate_scratch(device)
        # Captures and loop messages can retain any visit's residual after the
        # next layer starts. Only short-lived attention/gate buffers may alias.
        passes = (self.llm.config.loop_config or {}).get("num_passes", 1)
        for i, layer in enumerate(self.llm.layers):
            n = passes if core_range is not None and i in core_range else 1
            layer._verify_residuals = torch.empty((n, 8, 2304), device=device, dtype=torch.bfloat16)
            if not layer.is_local:
                attn = layer.attn
                attn._k_wproj_bf16 = attn.k_sconv.weight_proj.detach().to(torch.bfloat16).contiguous()
                attn._v_wproj_bf16 = attn.v_sconv.weight_proj.detach().to(torch.bfloat16).contiguous()
        if _is_hip():
            torch.cuda.empty_cache()
    logger.info(
        "Loaded Inkling-2 Trellis packed checkpoint from %s (%d healed dense overrides, tq_kv=%s, l2_pinned_layers=%s, uva_experts=%d)",
        ckpt_dir,
        healed_count,
        _tq_kv_enabled(),
        sorted(pin_layers),
        total_uva_experts,
    )
    return loaded


# ---------------------------------------------------------------------------
# 3. Fused 3-source b5c KVQR + TurboQuant Global KV attention hooks
# ---------------------------------------------------------------------------
def _around_project_sources(original_fn, self, sources, forward_mode=None):
    from .modules import B5CKVQRLinear

    if not isinstance(self.kvqr, B5CKVQRLinear):
        return original_fn(self, sources, forward_mode)
    projected = self.kvqr.forward_3src(sources.k, sources.v, sources.q)
    return self._split_qkvr(projected)


def _unwrap_decode_attn_backend(fa):
    b = getattr(fa, "full_attn_backend", fa)
    return getattr(b, "decode_backend", b)


def _unwrap_verify_attn_backend(fa):
    b = getattr(fa, "full_attn_backend", fa)
    if hasattr(b, "target_verify_backend"):
        return b.target_verify_backend()
    return getattr(b, "decode_backend", b)


def _try_fused_swa_verify(self, hidden_states, batch, attn) -> Optional[torch.Tensor]:
    if (os.environ.get("SGLANG_TRELLIS_VERIFY_FUSED_SWA", "1") != "1"
            or os.environ.get("SGLANG_TRELLIS_DISABLE_FUSED_SWA", "0") == "1"
            or not self.is_local or not batch.forward_mode.is_target_verify() or batch.batch_size != 1
            or getattr(batch, "ragged_verify_layout", None) is not None
            or self.tp_size != 1 or self.num_tp_heads != 24 or self.num_tp_kv_heads != 8
            or self.head_dim != 128 or self.d_rel != 16 or self.rel_extent != 1024
            or not self.fused_decode_prologue or attn.sliding_window_size is None
            or not 0 <= attn.sliding_window_size < self.rel_extent
            or self.split_sizes[:6] != [1024, 1024, 3072, 384, 3072, 24]
            or self.wo_ud.out_dtype != torch.bfloat16
            or any(m.is_dynamic or m.kernel_size != (4,) or not m.use_residual or m.activation is not None
                   for m in (self.k_sconv, self.v_sconv))):
        return None

    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models.inkling_common.inkling2_attn import AttentionSources

    sources = AttentionSources(hidden_states, hidden_states, hidden_states) if isinstance(hidden_states, torch.Tensor) else hidden_states
    tokens = sources.q.shape[0]
    spec = batch.spec_info
    proj = self.kvqr
    dev = sources.q.device
    if (not 1 <= tokens <= 8 or not sources.q.is_cuda or getattr(spec, "topk", 1) != 1
            or getattr(spec, "draft_token_num", tokens) != tokens
            or getattr(spec, "ragged_verify_layout", None) is not None
            or not proj.sink_weight.is_contiguous()
            or not all(x.shape == (tokens, 2304) and x.dtype == torch.bfloat16 and x.is_contiguous()
                       for x in (sources.q, sources.k, sources.v))):
        return None

    backend = _unwrap_verify_attn_backend(get_attn_backend())
    meta = getattr(backend, "forward_metadata", None)
    builder = getattr(backend, "local_attn_builder", None)
    if (meta is None or not hasattr(backend, "get_fused_kv_write_buffers")
            or getattr(backend, "topk", 1) > 1 or getattr(backend, "kv_cache_is_mxfp8", False)
            or getattr(backend, "mxfp8_via_bf16", False)
            or (builder is not None and builder.applies(attn, meta))
            or (getattr(backend, "is_prefill_aware_swa", False) and getattr(meta, "pa_swa_page_table", None) is not None)):
        return None
    # FA adds the draft width on device. The kernel subtracts it exactly once.
    lengths = getattr(meta, "cache_seqlens_int32", None)
    table = getattr(meta, "swa_page_table" if getattr(backend, "use_sliding_window_kv_pool", False) else "page_table", None)
    page_size = int(getattr(backend, "page_size", 0) or 0)
    if (table is None or lengths is None) and _is_hip() and hasattr(backend, "_window_rail_of"):
        rail = backend._window_rail_of(attn)
        if (rail is not None and rail.kv_indices is not None and rail.kv_indptr is not None
                and rail.kv_indices.ndim == 1 and rail.kv_indices.dtype == torch.int64
                and rail.kv_indices.is_contiguous()
                and rail.kv_indptr.ndim == 1 and rail.kv_indptr.dtype == torch.int32
                and rail.kv_indptr.is_contiguous() and rail.kv_indptr.numel() >= 2
                and page_size == 1):
            table = rail.kv_indices
            lengths = rail.kv_indptr
            page_size = -1
    write = backend.get_fused_kv_write_buffers(attn, batch)
    valid_meta = (
        (page_size == -1 and table is not None and table.ndim == 1 and table.dtype == torch.int64)
        or (page_size > 0 and table is not None and table.ndim == 2 and table.dtype == torch.int32
            and table.stride(1) == 1 and lengths is not None and lengths.dtype == torch.int32
            and lengths.numel() == 1)
    )
    if write is None or not valid_meta:
        return None
    k, v, loc = write
    if (loc is None or loc.dtype not in (torch.int32, torch.int64) or not loc.is_contiguous() or loc.numel() < tokens
            or not all(x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[-2:] == (8, 128) for x in (k, v))):
        return None

    # Mirror _decode_prologue(verify=True): save raw candidate windows only.
    # No track_mask, track_indices or persistent conv-cache stores until acceptance.
    state = self.k_sconv._conv_state(batch)
    pre, rows = state.precomputed, state.verify_scratch_rows
    kw, vw = self.k_sconv._weight_2d(), self.v_sconv._weight_2d()
    kc, vc = self.k_sconv._sconv_cache(), self.v_sconv._sconv_cache()
    win_k, win_v = self.k_sconv._intermediate_window(), self.v_sconv._intermediate_window()
    qs, rs = self.q_l2_clip.scale, self.rel_l2_clip.scale
    rel = getattr(self, "_rel_proj_T", None)
    if (pre is None or "safe_idx" not in pre or "cache_mask" not in pre
            or pre["safe_idx"].dtype != torch.int64 or pre["cache_mask"].dtype != torch.bool
            or (rows is not None and rows.dtype != torch.int32)
            or kw.shape != (1024, 4) or vw.shape != kw.shape or kw.stride() != vw.stride()
            or kw.dtype != vw.dtype or kw.dtype not in (torch.bfloat16, torch.float32)
            or kc.stride() != vc.stride() or not all(x.dtype == torch.bfloat16 and x.shape[1:] == (3, 1024)
                                                     and x.stride(2) == 1 for x in (kc, vc))
            or not all(x is not None and x.dtype == torch.bfloat16 and x.ndim == 4 and x.shape[1] >= tokens
                       and x.shape[2:] == (3, 1024) and x.stride(3) == 1 for x in (win_k, win_v))
            or qs is None or rs is None or qs.dtype != rs.dtype or qs.dtype not in (torch.bfloat16, torch.float32)
            or qs.numel() != 3072 or rs.numel() != 384 or rel is None or rel.shape != (1024, 16)
            or rel.dtype != torch.bfloat16 or not all(x.is_contiguous() for x in (qs, rs, rel))):
        return None

    scratch = ops.get_scratch(dev)
    cols = proj.b5c_rows + proj.sink_rows
    if scratch.vb8_projected is None or not 8600 <= cols <= scratch.vb8_projected.shape[1] or cols % 4:
        return None
    projected = ops.b5c_kvqr_3src(
        proj.words, proj.scales, proj.sink_weight, sources.k, sources.v, sources.q,
        k_rg16=proj.k_rg16, v_rg16=proj.v_rg16, b5c_rg16=proj.b5c_rg16, l2_pin=proj.l2_pin,
        out=scratch.vb8_projected.view(-1)[:tokens * cols].view(tokens, cols),
    )
    out = ops.swa_verify_fused_gqa3(
        projected, k_sconv_w=kw, v_sconv_w=vw, k_sconv_cache=kc, v_sconv_cache=vc,
        sconv_indices=pre["safe_idx"], sconv_mask=pre["cache_mask"],
        k_window=win_k, v_window=win_v, window_rows=rows, q_scale=qs, r_scale=rs, rel_proj_T=rel,
        k_cache=k, v_cache=v, page_size=page_size, page_table=table, seq_lens=lengths, write_locs=loc,
        softmax_scale=attn.scaling, qk_threshold=self.q_l2_clip.threshold, rel_threshold=self.rel_l2_clip.threshold,
        clip_eps=self.q_l2_clip.eps, norm_eps=self.v_norm.eps, window_size=attn.sliding_window_size,
    )
    _log_b1_once(
        f"fused_swa_verify_{page_size}_{tokens}_{torch.cuda.is_current_stream_capturing()}",
        f"FUSED_SWA_VERIFY ACTIVE V={tokens} page_size={page_size} capturing={torch.cuda.is_current_stream_capturing()}",
    )
    # Let the optional WO + verify-sconv epilogue claim its pending work.
    if self.wo_ud._pending_sconv4 is not None:
        return self.wo_ud(out)[0]
    return self.wo_ud(out, output_tensor=scratch.vb8_wo_raw[:tokens])[0]


def _try_fused_swa_decode(self, hidden_states, forward_batch, attn) -> Optional[torch.Tensor]:
    if (
        not self.is_local
        or not forward_batch.forward_mode.is_decode()
        or os.environ.get("SGLANG_TRELLIS_DISABLE_FUSED_SWA", "0") == "1"
        or self.tp_size != 1
        or self.num_tp_heads != 24
        or self.num_tp_kv_heads != 8
        or self.head_dim != 128
        or self.d_rel != 16
        or self.rel_extent != 1024
        or not self.fused_decode_prologue
        or self.split_sizes[:6] != [1024, 1024, 3072, 384, 3072, 24]
        or self.k_sconv.is_dynamic
        or self.v_sconv.is_dynamic
        or self.k_sconv.kernel_size != (4,)
        or self.v_sconv.kernel_size != (4,)
    ):
        return None

    rel_proj_T = getattr(self, "_rel_proj_T", None)
    if rel_proj_T is None or rel_proj_T.dtype != torch.bfloat16 or tuple(rel_proj_T.shape) != (1024, 16):
        return None

    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models.inkling_common.inkling2_attn import AttentionSources

    sources = (
        AttentionSources(hidden_states, hidden_states, hidden_states)
        if isinstance(hidden_states, torch.Tensor)
        else hidden_states
    )
    B = int(sources.q.shape[0])
    if B <= 0 or B > 8 or sources.q.dtype != torch.bfloat16:
        return None

    fa = get_attn_backend()
    fa_dec = _unwrap_decode_attn_backend(fa)
    if (
        not hasattr(fa_dec, "get_fused_kv_write_buffers")
        or not hasattr(fa, "forward_metadata")
        or getattr(fa_dec, "mxfp8_via_bf16", False)
        or getattr(fa_dec, "kv_cache_is_mxfp8", False)
        or (forward_batch.spec_info is not None and getattr(fa_dec, "topk", 1) > 1)
    ):
        return None
    meta = fa.forward_metadata
    if (
        meta is None
        or (getattr(fa_dec, "local_attn_builder", None) is not None and fa_dec.local_attn_builder.applies(attn, meta))
        or (getattr(fa_dec, "is_prefill_aware_swa", False) and getattr(meta, "pa_swa_page_table", None) is not None)
    ):
        return None

    kv_write = fa_dec.get_fused_kv_write_buffers(attn, forward_batch)
    if kv_write is None:
        return None
    k_cache, v_cache, write_locs = kv_write
    if (
        k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return None

    is_swa_layer = attn.sliding_window_size is not None and attn.sliding_window_size > -1
    if not is_swa_layer:
        return None
    if getattr(fa_dec, "use_sliding_window_kv_pool", False):
        page_table = getattr(meta, "swa_page_table", None)
    else:
        page_table = getattr(meta, "page_table", None)
    seq_lens = getattr(meta, "cache_seqlens_int32", None)
    page_size = int(getattr(fa_dec, "page_size", 0) or 0)
    if (page_table is None or seq_lens is None) and _is_hip() and hasattr(fa_dec, "_window_rail_of"):
        rail = fa_dec._window_rail_of(attn)
        if (rail is not None and rail.kv_indices is not None and rail.kv_indptr is not None
                and rail.kv_indices.ndim == 1 and rail.kv_indices.dtype == torch.int64
                and rail.kv_indices.is_contiguous()
                and rail.kv_indptr.ndim == 1 and rail.kv_indptr.dtype == torch.int32
                and rail.kv_indptr.is_contiguous() and rail.kv_indptr.numel() >= B + 1
                and page_size == 1):
            page_table = rail.kv_indices
            seq_lens = rail.kv_indptr
            page_size = -1
    if page_table is None or seq_lens is None:
        return None

    k_sconv_args = _can_fuse_static_sconv4_decode(self.k_sconv, forward_batch)
    v_sconv_args = _can_fuse_static_sconv4_decode(self.v_sconv, forward_batch)
    if not k_sconv_args or not v_sconv_args:
        return None
    k_w2d, k_scache, sconv_idx, sconv_mask, track_mask, track_idx, _ = k_sconv_args
    v_w2d, v_scache, _, _, _, _, _ = v_sconv_args
    if (
        k_w2d.dtype != v_w2d.dtype
        or k_w2d.stride() != v_w2d.stride()
        or k_scache.stride() != v_scache.stride()
    ):
        return None
    q_scale = self.q_l2_clip.scale
    r_scale = self.rel_l2_clip.scale
    if (
        q_scale is None
        or r_scale is None
        or q_scale.dtype != r_scale.dtype
        or q_scale.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None

    projected = self.kvqr.forward_3src(sources.k, sources.v, sources.q)
    output = ops.swa_decode_fused_gqa3(
        projected,
        k_sconv_w=k_w2d,
        v_sconv_w=v_w2d,
        k_sconv_cache=k_scache,
        v_sconv_cache=v_scache,
        sconv_indices=sconv_idx,
        sconv_mask=sconv_mask,
        track_mask=track_mask,
        track_indices=track_idx,
        q_scale=q_scale,
        r_scale=r_scale,
        rel_proj_T=rel_proj_T,
        k_cache=k_cache,
        v_cache=v_cache,
        page_size=page_size,
        page_table=page_table,
        seq_lens=seq_lens,
        write_locs=write_locs,
        softmax_scale=float(attn.scaling),
        qk_threshold=float(self.q_l2_clip.threshold),
        rel_threshold=float(self.rel_l2_clip.threshold),
        clip_eps=float(self.q_l2_clip.eps),
        norm_eps=float(self.v_norm.eps),
        window_size=int(attn.sliding_window_size),
    )
    _log_b1_once(
        f"fused_swa_decode_{page_size}_{B}_{torch.cuda.is_current_stream_capturing()}",
        f"FUSED_SWA_DECODE ACTIVE B={B} page_size={page_size} capturing={torch.cuda.is_current_stream_capturing()}",
    )
    output, _ = self.wo_ud(output)
    return output


def _try_tq_verify(self, sources, positions, batch, attn, pool, layer, meta, kc, vc, req):
    from sglang.srt.model_executor.forward_context import get_attn_backend

    # FA has already added V to the prefix length on-device. Do not expand
    # batch.seq_lens or req_pool_indices into V identical query rows here.
    backend = _unwrap_verify_attn_backend(get_attn_backend())
    fa_meta = getattr(backend, "forward_metadata", None)
    lengths = getattr(fa_meta, "cache_seqlens_int32", None)
    idx, loc = batch.req_pool_indices, batch.out_cache_loc
    tokens = sources.q.shape[0]
    k_win = _verify_window(self.k_sconv, tokens, 1024)
    v_win = _verify_window(self.v_sconv, tokens, 1024)
    ks, vs = self.k_sconv.static_w, self.v_sconv.static_w
    qs, rs = self.q_l2_clip.scale, self.rel_l2_clip.scale
    if (not _verify_metadata(meta) or k_win is None or v_win is None
            or getattr(backend, "topk", 1) > 1 or lengths is None or lengths.dtype != torch.int32
            or req.dtype != torch.int32 or req.stride(1) != 1 or idx.dtype not in (torch.int32, torch.int64)
            or positions.dtype != torch.int64 or loc.dtype != torch.int64 or loc.numel() < tokens
            or ks.dtype not in (torch.bfloat16, torch.float32) or kc.shape[1:] != (3, 1024)
            or not hasattr(self, "_k_wproj_bf16") or not hasattr(self, "_v_wproj_bf16")
            or not all(t.is_contiguous() for t in (positions, loc, qs, rs, self.kvqr.sink_weight))
            or not all(t.dtype == torch.bfloat16 and t.is_contiguous() and t.shape == (tokens, 2304)
                       for t in (sources.q, sources.k, sources.v))):
        return None
    # bs=1: take the low word of the single pool index, not an allocating .int() cast.
    if idx.dtype == torch.int64:
        idx = idx[:1].view(torch.int32)[:1]
    scratch = ops.get_scratch(sources.q.device)
    cols = self.kvqr.b5c_rows + self.kvqr.sink_rows
    if not 8600 <= cols <= scratch.vb8_projected.shape[1]:
        return None
    projected = self.kvqr.forward_3src(
        sources.k, sources.v, sources.q, out=scratch.vb8_projected.view(-1)[:tokens * cols].view(tokens, cols),
    )
    rows = meta.verify_scratch_rows
    pre = meta.precomputed
    floor = getattr(self, "log_scaling_n_floor", None)
    sms = ops._CACHED_CAPS[sources.q.device.index or 0][0]
    splits = int(os.environ.get("SGLANG_TRELLIS_TQ_VERIFY_SPLITS", (sms + 7) // 8))

    def ptr(t):
        return t.data_ptr() if t is not None else 0

    args = ops.TqVerifyArgs(
        src_k=ptr(sources.k), src_v=ptr(sources.v), k_wproj=ptr(self._k_wproj_bf16), v_wproj=ptr(self._v_wproj_bf16),
        k_static_w=ptr(ks), v_static_w=ptr(vs), sw0=ks.stride(0), sw1=ks.stride(1), w_is_f32=ks.dtype == torch.float32,
        k_sconv_cache=ptr(kc), v_sconv_cache=ptr(vc), sc0=kc.stride(0), sc1=kc.stride(1),
        sconv_indices=ptr(pre["safe_idx"]), sconv_mask=ptr(pre["cache_mask"]), window_rows=ptr(rows),
        k_window=ptr(k_win), k_swb=k_win.stride(0), k_swt=k_win.stride(1), k_sww=k_win.stride(2),
        v_window=ptr(v_win), v_swb=v_win.stride(0), v_swt=v_win.stride(1), v_sww=v_win.stride(2),
        q_scale=ptr(qs), r_scale=ptr(rs), scale_is_f32=qs.dtype == torch.float32,
        rel_proj_T=ptr(self._rel_proj_T), signs=ptr(self._tq_signs),
        tq_words=ptr(pool.tq_words[layer]), tq_scales=ptr(pool.tq_scales[layer]),
        loc_to_pk=ptr(pool.loc_to_pk), pk_bitmap=ptr(pool.pk_bitmap), pk_hint=ptr(pool.pk_hint),
        pk_k_rot=ptr(pool.pk_k_rot[layer]), pk_v_rot=ptr(pool.pk_v_rot[layer]), pk_cap=pool.pk_cap, manage_pk=layer == 0,
        req_to_token=ptr(req), req_stride=req.stride(0), req_idx=ptr(idx), positions=ptr(positions),
        seq_lens=ptr(lengths), out_cache_loc=ptr(loc), softmax_scale=attn.scaling,
        qk_threshold=self.q_l2_clip.threshold, rel_threshold=self.rel_l2_clip.threshold,
        clip_eps=self.q_l2_clip.eps, norm_eps=self.v_norm.eps,
        tau_floor_rcp=1.0 / floor if floor else 0.0, tau_alpha=getattr(self, "log_scaling_alpha", 0.0),
        num_splits=max(1, min(64, splits)),
    )
    return ops.tq_verify_fused_gqa3(projected, args)


def _around_attn_forward(
    original_fn,
    self,
    hidden_states,
    positions,
    forward_batch,
    *,
    attn,
    attn_padded,
):
    from .modules import B5CKVQRLinear

    if not isinstance(self.kvqr, B5CKVQRLinear):
        return original_fn(
            self,
            hidden_states,
            positions,
            forward_batch,
            attn=attn,
            attn_padded=attn_padded,
        )

    # One GROUP=3 sliding attention launch per eligible local visit.
    if self.is_local:
        fused_swa = (
            _try_fused_swa_verify(self, hidden_states, forward_batch, attn)
            if forward_batch.forward_mode.is_target_verify()
            else _try_fused_swa_decode(self, hidden_states, forward_batch, attn)
        )
        if fused_swa is not None:
            return fused_swa
        return original_fn(
            self,
            hidden_states,
            positions,
            forward_batch,
            attn=attn,
            attn_padded=attn_padded,
        )

    from sglang.srt.models.inkling_common.inkling2_attn import (
        VERIFY_REL_BIAS_MAX_TOKENS,
        AttentionSources,
    )
    from .tq_pool import (
        get_req_to_token_pool,
        get_token_to_kv_pool,
        resolve_tq_global_pool,
        run_tq_global_attention,
        _query_req_and_seqlens,
    )

    tq_pool, pool_layer_idx = resolve_tq_global_pool(get_token_to_kv_pool(forward_batch), attn.layer_id)
    if tq_pool is None:
        return original_fn(
            self,
            hidden_states,
            positions,
            forward_batch,
            attn=attn,
            attn_padded=attn_padded,
        )

    sources = (
        AttentionSources(hidden_states, hidden_states, hidden_states)
        if isinstance(hidden_states, torch.Tensor)
        else hidden_states
    )
    mode = forward_batch.forward_mode

    verify = _small_verify(forward_batch, sources.q.shape[0]) and (
        not _is_hip() and os.environ.get("SGLANG_TRELLIS_VERIFY_FUSED_TQ", "0") != "0"
    )
    if (
        not _is_hip()
        and (mode.is_decode() or verify)
        and os.environ.get("SGLANG_TRELLIS_DISABLE_FUSED_TQ", "0") != "1"
        and self.tp_size == 1
        and self.num_tp_heads == 24
        and self.num_tp_kv_heads == 8
        and self.head_dim == 128
        and self.d_rel == 16
        and self.rel_extent == 1024
        and self.fused_decode_prologue
        and self.split_sizes[:6] == [1024, 1024, 3072, 384, 3072, 24]
        and self.k_sconv.is_dynamic
        and self.v_sconv.is_dynamic
        and self.k_sconv.kernel_size == (4,)
        and self.v_sconv.kernel_size == (4,)
        and 0 < int(sources.q.shape[0]) <= 8
        and sources.q.dtype == torch.bfloat16
    ):
        rel_proj_T = getattr(self, "_rel_proj_T", None)
        q_scale = self.q_l2_clip.scale
        r_scale = self.rel_l2_clip.scale
        meta = self.k_sconv._conv_state(forward_batch)
        pre = meta.precomputed
        k_scache = self.k_sconv._sconv_cache()
        v_scache = self.v_sconv._sconv_cache()
        k_sw = self.k_sconv.static_w
        v_sw = self.v_sconv.static_w
        valid = (
            rel_proj_T is not None
            and rel_proj_T.dtype == torch.bfloat16
            and tuple(rel_proj_T.shape) == (1024, 16)
            and q_scale is not None
            and r_scale is not None
            and q_scale.dtype == r_scale.dtype
            and q_scale.dtype in (torch.bfloat16, torch.float32)
            and k_sw.dtype == v_sw.dtype
            and k_sw.stride() == v_sw.stride()
            and k_scache.dtype == torch.bfloat16
            and v_scache.dtype == torch.bfloat16
            and k_scache.stride() == v_scache.stride()
            and k_scache.stride(2) == 1
            and pre is not None
            and pre["safe_idx"].dtype == torch.int64
            and pre["cache_mask"].dtype == torch.bool
        )
        if valid and verify:
            output = _try_tq_verify(
                self, sources, positions, forward_batch, attn, tq_pool, pool_layer_idx,
                meta, k_scache, v_scache, get_req_to_token_pool(forward_batch).req_to_token,
            )
            if output is not None:
                return self.wo_ud(output)[0]
        if mode.is_decode() and valid:
            k_wproj = getattr(self, "_k_wproj_bf16", None)
            if k_wproj is None or k_wproj.device != sources.k.device:
                k_wproj = self.k_sconv.weight_proj.to(dtype=torch.bfloat16).contiguous()
                v_wproj = self.v_sconv.weight_proj.to(dtype=torch.bfloat16).contiguous()
                self._k_wproj_bf16 = k_wproj
                self._v_wproj_bf16 = v_wproj
            else:
                v_wproj = self._v_wproj_bf16
            projected = self.kvqr.forward_3src(sources.k, sources.v, sources.q)
            q_req, q_sl, max_sl = _query_req_and_seqlens(forward_batch, int(sources.q.shape[0]))
            if max_sl < 0:
                num_splits = max(1, min(-max_sl, 64))
            else:
                sm_count = ops._CACHED_CAPS.get(sources.q.device.index or 0, (128,))[0]
                num_splits = ops.compute_tq_splits(int(sources.q.shape[0]), max_sl, sm_count)
            tau_floor = getattr(self, "log_scaling_n_floor", None)
            tau_floor_rcp = (1.0 / float(tau_floor)) if tau_floor else 0.0
            tau_alpha = float(getattr(self, "log_scaling_alpha", 0.0))
            track_mask = forward_batch.mamba_track_mask
            track_idx = meta.track_cache_indices
            if track_mask is None or (
                track_mask.dtype == torch.bool and track_idx is not None and track_idx.dtype == torch.int64
            ):
                output = ops.tq_decode_fused_gqa3(
                    projected,
                    src_k=sources.k,
                    src_v=sources.v,
                    k_wproj=k_wproj,
                    v_wproj=v_wproj,
                    k_static_w=k_sw,
                    v_static_w=v_sw,
                    k_sconv_cache=k_scache,
                    v_sconv_cache=v_scache,
                    sconv_indices=pre["safe_idx"],
                    sconv_mask=pre["cache_mask"],
                    track_mask=track_mask,
                    track_indices=track_idx if track_mask is not None else None,
                    q_scale=q_scale,
                    r_scale=r_scale,
                    rel_proj_T=rel_proj_T,
                    signs=self._tq_signs,
                    tq_words=tq_pool.tq_words[pool_layer_idx],
                    tq_scales=tq_pool.tq_scales[pool_layer_idx],
                    loc_to_pk=tq_pool.loc_to_pk,
                    pk_bitmap=tq_pool.pk_bitmap,
                    pk_hint=tq_pool.pk_hint,
                    pk_k_rot=tq_pool.pk_k_rot[pool_layer_idx],
                    pk_v_rot=tq_pool.pk_v_rot[pool_layer_idx],
                    pk_cap=tq_pool.pk_cap,
                    manage_pk=(pool_layer_idx == 0),
                    req_to_token=get_req_to_token_pool(forward_batch).req_to_token,
                    req_idx=q_req,
                    positions=positions,
                    seq_lens=q_sl,
                    out_cache_loc=forward_batch.out_cache_loc,
                    softmax_scale=float(attn.scaling),
                    qk_threshold=float(self.q_l2_clip.threshold),
                    rel_threshold=float(self.rel_l2_clip.threshold),
                    clip_eps=float(self.q_l2_clip.eps),
                    norm_eps=float(self.v_norm.eps),
                    tau_floor_rcp=tau_floor_rcp,
                    tau_alpha=tau_alpha,
                    num_splits=num_splits,
                )
                output, _ = self.wo_ud(output)
                return output

    q, k, v, r, gate, sinks = self._project_sources(sources, mode)
    verify = mode.is_target_verify()

    # Reuse SGLang's single-launch CUDA decode prologue on decode/small-verify (matching
    # Inkling2Attention._forward's VERIFY_REL_BIAS_MAX_TOKENS guard with kv_pool=None).
    if self.fused_decode_prologue and (
        mode.is_decode() or (verify and q.shape[0] <= VERIFY_REL_BIAS_MAX_TOKENS)
    ):
        q, k, v, rel_bias = self._decode_prologue(
            q, k, v, r, sources, positions, forward_batch, False, verify=verify
        )
    else:
        q, k, v, r = self._prologue(q, k, v, r, sources, positions, forward_batch)
        rel_bias = self.rel_logits_proj(r)

    output = run_tq_global_attention(
        self,
        q,
        k,
        v,
        rel_bias,
        gate,
        sinks,
        positions,
        forward_batch,
        attn.layer_id,
    )
    output, _ = self.wo_ud(output)
    return output


# ---------------------------------------------------------------------------
# 3B. Fused Decode Layer Path (`wo_ud+attn_sconv`, `gate_topk`, `DN+mlp_sconv+res`)
# ---------------------------------------------------------------------------
def _small_verify(forward_batch, tokens):
    if not forward_batch.forward_mode.is_target_verify() or forward_batch.batch_size != 1 or not 1 <= tokens <= 8:
        return False
    spec = forward_batch.spec_info
    return (
        getattr(spec, "ragged_verify_layout", None) is None
        and getattr(spec, "draft_token_num", tokens) == tokens
        and getattr(spec, "topk", 1) == 1
    )


def _verify_window(mod, tokens, channels):
    window = mod._intermediate_window()
    if (window is None or window.dtype != torch.bfloat16 or window.ndim != 4
            or window.shape[1] < tokens or window.shape[2:] != (3, channels) or window.stride(3) != 1):
        return None
    return window


def _verify_metadata(meta):
    pre = meta.precomputed
    rows = meta.verify_scratch_rows
    return (
        pre is not None and "safe_idx" in pre and "cache_mask" in pre
        and pre["safe_idx"].dtype == torch.int64 and pre["cache_mask"].dtype == torch.bool
        and (rows is None or rows.dtype == torch.int32)
    )


def _static_sconv4_verify(mod, forward_batch, tokens):
    if mod.is_dynamic or mod.kernel_size != (4,) or not mod.use_residual or mod.activation is not None:
        return None
    meta = mod._conv_state(forward_batch)
    cache = mod._sconv_cache()
    weight = mod._weight_2d()
    window = _verify_window(mod, tokens, 2304)
    if (window is None or not _verify_metadata(meta) or cache.dtype != torch.bfloat16
            or cache.shape[1:] != (3, 2304) or cache.stride(2) != 1
            or weight.shape != (2304, 4) or weight.dtype not in (torch.bfloat16, torch.float32)):
        return None
    # Verify never tracks or mutates cache slots. Commit selects a window after acceptance.
    pre = meta.precomputed
    rows = meta.verify_scratch_rows
    return ops.Sconv4VerifyArgs(
        weight.data_ptr() if weight.dtype == torch.bfloat16 else 0,
        weight.data_ptr() if weight.dtype == torch.float32 else 0, *weight.stride(),
        cache.data_ptr(), *cache.stride()[:2], pre["safe_idx"].data_ptr(), pre["cache_mask"].data_ptr(),
        window.data_ptr(), *window.stride()[:3], rows.data_ptr() if rows is not None else 0, 5 ** -0.5,
    )


def _can_fuse_static_sconv4_decode(sconv_mod, forward_batch) -> tuple:
    if (
        not forward_batch.forward_mode.is_decode()
        or sconv_mod.is_dynamic
        or sconv_mod.kernel_size != (4,)
        or not sconv_mod.use_residual
        or sconv_mod.activation is not None
    ):
        return ()
    meta = sconv_mod._conv_state(forward_batch)
    cache = sconv_mod._sconv_cache()
    w2d = sconv_mod._weight_2d()
    pre = meta.precomputed
    if (
        cache.dtype != torch.bfloat16
        or cache.ndim != 3
        or cache.stride(2) != 1
        or w2d.dtype not in (torch.bfloat16, torch.float32)
        or pre["safe_idx"].dtype != torch.int64
        or pre["cache_mask"].dtype != torch.bool
    ):
        return ()
    track_mask = forward_batch.mamba_track_mask
    track_indices = meta.track_cache_indices
    if track_mask is not None and (track_mask.dtype != torch.bool or track_indices is None or track_indices.dtype != torch.int64):
        return ()
    scale = (4 + 1) ** -0.5
    return (w2d, cache, pre["safe_idx"], pre["cache_mask"], track_mask, track_indices, scale)


def _can_fuse_gate(self, x):
    return (
        get_trellis_ckpt_dir() is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and 0 < x.shape[0] <= 16
        and self.topk == 8
        and self.weight.dtype == torch.bfloat16
        and self.weight.shape == (128, 2304)
        and (self.bias is None or self.bias.dtype == torch.float32)
    )


def _around_gate_forward(original_fn, self, x):
    if _can_fuse_gate(self, x):
        return ops.inkling2_fused_gate_topk(x, self.weight, self.bias, float(self.route_scale))
    return original_fn(self, x)


def _try_fused_loop_pre_attn_b1(self, state, messages):
    if (
        messages is None
        or os.environ.get("SGLANG_TRELLIS_DISABLE_FUSED_CTRL", "1") == "1"
        or not state.attn_res.normalize_values
        or self.controller_weights is None
        or state.partial.dtype != torch.bfloat16
        or tuple(state.partial.shape) != (1, 2304)
        or not (1 <= len(state.blocks) <= 3)
        or len(messages.blocks) != 2
        or self.config.loop_config is None
        or int(self.config.loop_config.get("gate_rank", 0)) != 64
    ):
        return None, None
    pre_w = self.attn_norm.pre_weight if self.is_local else self.q_input_norm.pre_weight
    norm_w = self.attn_norm.weight if self.is_local else self._qkv_norm_weight
    if pre_w is not None or norm_w is None or norm_w.dtype != torch.bfloat16:
        return None, None
    if any(b.dtype != torch.bfloat16 or tuple(b.shape) != (1, 2304) for b in state.blocks):
        return None, None
    if any(b.dtype != torch.bfloat16 or tuple(b.shape) != (1, 2304) for b in messages.blocks):
        return None, None
    norm_eps = float(self.attn_norm.eps if self.is_local else self.q_input_norm.eps)
    attn_q = self._scaled_attn_res_query(state, "attn")
    cross_q = messages.scaled_queries[self.layer_id - self.config.loop_core_layers.start]
    res = ops.loop_pre_attn_fused_b1(
        state.blocks,
        state.partial,
        attn_q,
        messages.blocks,
        cross_q,
        self.controller_weights,
        norm_w,
        is_local=self.is_local,
        norm_eps=norm_eps,
    )
    if res is None:
        return None, None
    from sglang.srt.models.inkling_common.inkling2_attn import AttentionSources

    out_qkv, mlp_msg = res
    return AttentionSources(*out_qkv.unbind(0)), mlp_msg


def _try_fused_pre_mlp_gate_b1(self, state, attention, messages, mlp_msg):
    if (
        os.environ.get("SGLANG_TRELLIS_DISABLE_FUSED_CTRL", "1") == "1"
        or not state.attn_res.normalize_values
        or self.mlp_norm.pre_weight is not None
        or self.mlp_norm.weight is None
        or self.mlp_norm.weight.dtype != torch.bfloat16
        or attention.dtype != torch.bfloat16
        or tuple(attention.shape) != (1, 2304)
        or state.partial.dtype != torch.bfloat16
        or tuple(state.partial.shape) != (1, 2304)
    ):
        return None
    gate = self.mlp.gate
    if (
        gate.topk != 8
        or gate.weight.dtype != torch.bfloat16
        or tuple(gate.weight.shape) != (128, 2304)
        or (gate.bias is not None and gate.bias.dtype != torch.float32)
    ):
        return None
    is_boundary = state.attn_res.is_block_boundary(self.layer_id)
    mlp_blocks = [*state.blocks, state.partial] if is_boundary else state.blocks
    mlp_partial = attention if is_boundary else state.partial
    mlp_addend = None if is_boundary else attention
    if any(b.dtype != torch.bfloat16 or tuple(b.shape) != (1, 2304) for b in mlp_blocks):
        return None
    mlp_q = self._scaled_attn_res_query(state, "mlp")

    if messages is not None:
        if (
            mlp_msg is None
            or self.controller_weights is None
            or not (1 <= len(mlp_blocks) <= 3)
            or self.config.loop_config is None
            or int(self.config.loop_config.get("gate_rank", 0)) != 64
        ):
            return None
        return ops.loop_pre_mlp_gate_topk_fused_b1(
            mlp_blocks,
            mlp_partial,
            mlp_addend,
            mlp_q,
            mlp_msg,
            self.controller_weights,
            self.mlp_norm.weight,
            gate.weight,
            gate.bias,
            norm_eps=float(self.mlp_norm.eps),
            route_scale=float(gate.route_scale),
        )

    if not (0 <= len(mlp_blocks) <= 4):
        return None
    return ops.attn_res_norm_gate_topk_b1(
        mlp_blocks,
        mlp_partial,
        mlp_addend,
        mlp_q,
        self.mlp_norm.weight,
        gate.weight,
        gate.bias,
        norm_eps=float(self.mlp_norm.eps),
        route_scale=float(gate.route_scale),
    )


def _around_layer_forward(original_fn, self, state, positions, forward_batch, pass_idx, messages):
    from .modules import B5CLinear, Inkling2TrellisExperts

    verify = _small_verify(forward_batch, positions.numel()) and (
        os.environ.get("SGLANG_TRELLIS_VERIFY_FUSED_SCONV", "1") != "0"
        and self.attn.tp_size == 1 and self.routed_epilogue
        and hasattr(self, "_verify_residuals") and pass_idx < len(self._verify_residuals)
        and not ops._exact_f32_trellis_tables()
    )
    if (
        not (forward_batch.forward_mode.is_decode() or verify)
        or not isinstance(getattr(self.attn, "wo_ud", None), B5CLinear)
        or not isinstance(getattr(self.mlp, "experts", None), Inkling2TrellisExperts)
    ):
        return original_fn(self, state, positions, forward_batch, pass_idx, messages)

    # 1. Pre-attention norm/ctrl (1-launch fused 192-CTA loop controller at B=1!).
    fused_norms = self.fused_norms and messages is None
    if fused_norms:
        from sglang.srt.models import inkling2_hip
        attn_input, mlp_msg = inkling2_hip.attention_input(self, state), None
    else:
        attn_input, mlp_msg = (None, None) if verify else _try_fused_loop_pre_attn_b1(self, state, messages)
        if attn_input is None:
            attn_input, mlp_msg = self._attention_input_sm120(state, messages)
    if attn_input is None:
        attn_input = self._attention_input(state.attention_input(self.layer_id), messages)

    # 2. Attention + Fused `b5c_wo_ud + attn_sconv` (-48 launches/tok on TP=1!).
    can_fuse_attn_sconv = getattr(self.attn, "tp_size", 1) == 1
    attn_sconv_args = (
        _static_sconv4_verify(self.attn_sconv, forward_batch, positions.numel()) if verify else
        _can_fuse_static_sconv4_decode(self.attn_sconv, forward_batch)
        if can_fuse_attn_sconv
        else ()
    )
    if attn_sconv_args:
        self.attn.wo_ud._pending_sconv4 = attn_sconv_args
        self.attn.wo_ud._sconv4_done = False
    try:
        attention = self.attn(attn_input, positions, forward_batch, pass_idx=pass_idx)
    finally:
        self.attn.wo_ud._pending_sconv4 = None
    if not (attn_sconv_args and self.attn.wo_ud._sconv4_done):
        attention = self.attn_sconv(attention, positions, forward_batch)

    # 3. Fused Pre-MLP norm/ctrl + Router/Top-8 + Persistent MoE (`B=1`: 2 launches total!).
    tokens = int(attention.shape[0])
    routed = bool(self.routed_epilogue)
    rows = (
        None
        if verify or messages is not None
        else self.mlp.local_input_rows(tokens, combine=not routed)
    )
    mlp_sconv_args = (
        _static_sconv4_verify(self.mlp_sconv, forward_batch, tokens)
        if verify and attention.dtype == torch.bfloat16 else
        _can_fuse_static_sconv4_decode(self.mlp_sconv, forward_batch)
        if (routed and rows is None and 0 < tokens <= 8 and attention.dtype == torch.bfloat16)
        else ()
    )
    is_boundary = state.attn_res.is_block_boundary(self.layer_id)
    partial_t = None if is_boundary else state.partial

    if (
        not verify and tokens == 1
        and not fused_norms
        and mlp_sconv_args
        and (partial_t is None or partial_t.dtype == torch.bfloat16)
    ):
        fused_pre_mlp = _try_fused_pre_mlp_gate_b1(self, state, attention, messages, mlp_msg)
        if fused_pre_mlp is not None:
            mlp_input, weights, ids = fused_pre_mlp
            sconv_w, cache, indices, mask, track_mask, track_indices, scale = mlp_sconv_args
            out_res = self.mlp.experts.forward_decode_fused_sconv4(
                mlp_input,
                weights,
                ids,
                sconv_weight=sconv_w,
                sconv_cache=cache,
                indices=indices,
                mask=mask,
                track_mask=track_mask,
                track_indices=track_indices,
                sconv_scale=scale,
                attention=attention,
                partial=partial_t,
            )
            if is_boundary:
                state.blocks.append(state.partial)
            state.partial = out_res
            return

    if fused_norms:
        from sglang.srt.models import inkling2_hip
        mlp_input = inkling2_hip.mlp_input(self, state, attention)
    elif rows is None:
        mlp_input = self._mlp_input_sm120(state, attention, messages, mlp_msg)
    else:
        mlp_input = None
    if mlp_input is None:
        mlp_input = state.mlp_input(self.layer_id, attention, rows)
        if messages is not None:
            mlp_input = messages.mix(
                self.layer_id - self.config.loop_core_layers.start,
                (mlp_input,),
                self.controller_weights,
                "mlp",
            )[0]
        mlp_input = self.mlp_norm(mlp_input)

    if verify and mlp_sconv_args and self.mlp.experts._h4_tables is not None:
        gate = self.mlp.gate
        if (_can_fuse_gate(gate, mlp_input) and mlp_input.is_contiguous() and attention.is_contiguous()
                and gate.weight.is_contiguous() and (gate.bias is None or gate.bias.is_contiguous())
                and (partial_t is None or (partial_t.dtype == torch.bfloat16 and partial_t.is_contiguous()))):
            # Only this immediate consumer can reuse the gate's per-device OCT scratch.
            oct_mode = 0
            if (2 <= tokens <= 8 and os.environ.get("SGLANG_TRELLIS_GATE_PLAN", "1") == "1"
                    and torch.cuda.get_device_capability(mlp_input.device)[0] >= 8):
                mode = os.environ.get("SGLANG_TRELLIS_GATE_BATCH", "2")
                oct_mode = 0 if mode == "0" else (2 if mode == "2" else 1)
            weights, ids = ops.inkling2_fused_gate_topk(
                mlp_input, gate.weight, gate.bias, float(gate.route_scale), verify=True, oct_mode=oct_mode,
            )
            state.finalize_layer_with(
                self.layer_id,
                lambda partial: self.mlp.experts.forward_verify_fused_sconv4(
                    mlp_input, weights, ids, mlp_sconv_args, attention, partial,
                    self._verify_residuals[pass_idx, :tokens], plan_ready=bool(oct_mode),
                ),
            )
            return

    # 4. Fused S=1..8 Decode MoE (`fused_gate_topk` + `GU+SwiGLU` + `DN+combine+mlp_sconv+residual`).
    if not verify and mlp_sconv_args and (partial_t is None or partial_t.dtype == torch.bfloat16):
        sconv_w, cache, indices, mask, track_mask, track_indices, scale = mlp_sconv_args
        weights, ids = self.mlp.gate(mlp_input)
        out_res = self.mlp.experts.forward_decode_fused_sconv4(
            mlp_input,
            weights,
            ids,
            sconv_weight=sconv_w,
            sconv_cache=cache,
            indices=indices,
            mask=mask,
            track_mask=track_mask,
            track_indices=track_indices,
            sconv_scale=scale,
            attention=attention,
            partial=partial_t,
        )
        if is_boundary:
            state.blocks.append(state.partial)
        state.partial = out_res
        return

    # Fallback for B > 8 decode (uses BM=32 LDSM MMA + SGLang's fused routed_sconv_epilogue).
    from sglang.srt.models.inkling_common.inkling2_moe import RoutedOutput
    mlp = self.mlp(
        mlp_input,
        forward_batch,
        combine=not routed,
        total_tokens=tokens if rows is not None else None,
    )
    if isinstance(mlp, torch.Tensor) and routed:
        mlp = RoutedOutput(mlp, None, 0)
    if isinstance(mlp, RoutedOutput):
        state.finalize_layer_with(
            self.layer_id,
            lambda partial: self.mlp_sconv.routed_decode_epilogue(
                mlp, attention, partial, forward_batch
            ),
        )
        return
    mlp = self.mlp_sconv(mlp, positions, forward_batch)
    state.finalize_layer(self.layer_id, attention, mlp)


# ---------------------------------------------------------------------------
# 3C. 100%-Ours SM120 Provider Runtime (`V2-Split2` & `V2-Mega`, B=1 Decode)
# ---------------------------------------------------------------------------
def _compute_visit_slot_schedule(config) -> tuple[list[dict], tuple[list[int], int]]:
    """Simulate Inkling2AttnResState + _run_loop to produce exact hazard-free h_slots[0..6] indices.

    Every visit is guaranteed `out_partial_idx != attn_partial_idx` and never overwrites any
    slot live in `blocks`, `prelude_blocks`, `prelude_partial`, or `messages.blocks`.
    """
    n_layers = int(config.num_hidden_layers)
    blk_sz = int(config.n_layers_per_attn_res_block)
    core = config.loop_core_layers if config.loop_config is not None else None
    num_passes = int(config.loop_config["num_passes"]) if config.loop_config is not None else 1

    def alloc_slot(live: set[int]) -> int:
        for s in range(8):
            if s not in live:
                return s
        raise RuntimeError(f"Exceeded 8 h_slots (live={sorted(live)})")

    visits: list[dict] = []
    blocks: list[int] = []
    partial = 0
    prelude_blocks: list[int] = []
    prelude_partial: int = 0

    def emit_layer(layer_id: int, pass_idx: int, msg_slots: Optional[tuple[int, int]], pinned: set[int]) -> None:
        nonlocal blocks, partial
        is_boundary = (layer_id % blk_sz) == 0
        attn_blks = list(blocks)
        attn_part = partial
        mlp_blks = [*blocks, partial] if is_boundary else list(blocks)
        live = set(mlp_blks) | {partial} | pinned
        if msg_slots is not None:
            live |= set(msg_slots)
        out_part = alloc_slot(live)
        visits.append(
            {
                "layer_id": layer_id,
                "pass_idx": pass_idx,
                "has_msg": msg_slots is not None,
                "msg_prev": msg_slots if msg_slots is not None else (0, 0),
                "attn_blks": attn_blks,
                "attn_part": attn_part,
                "mlp_is_boundary": is_boundary,
                "mlp_blks": mlp_blks,
                "out_part": out_part,
            }
        )
        if is_boundary:
            blocks = [*blocks, partial]
        partial = out_part

    if core is None:
        for lid in range(n_layers):
            emit_layer(lid, 0, None, set())
    else:
        for lid in range(0, core.start):
            emit_layer(lid, 0, None, set())
        prelude_blocks = list(blocks)
        prelude_partial = partial
        msg_slots: Optional[tuple[int, int]] = None
        for pass_idx in range(num_passes):
            if pass_idx > 0:
                bank = (*blocks[len(prelude_blocks) + 1 :], partial)
                if len(bank) != 2:
                    raise RuntimeError(f"Expected 2 loop message blocks, got {bank}")
                msg_slots = (int(bank[0]), int(bank[1]))
                blocks = list(prelude_blocks)
                partial = prelude_partial
            keep_prelude = (set(prelude_blocks) | {prelude_partial}) if pass_idx < num_passes - 1 else set()
            for lid in range(core.start, core.stop):
                emit_layer(lid, pass_idx, msg_slots, keep_prelude)
        for lid in range(core.stop, n_layers):
            emit_layer(lid, 0, None, set())

    return visits, (list(blocks), int(partial))


def _get_or_build_mega_b1_state(model, forward_batch):
    """Build and upload `DecodeB1ModelDesc` once per `(model, kv_pool)` for B=1 mega/split2 decode."""
    from .modules import B5CKVQRLinear, B5CLinear, Inkling2TrellisExperts
    from .tq_pool import get_token_to_kv_pool, resolve_tq_global_pool
    from sglang.srt.model_executor.forward_context import get_attn_backend

    fa = get_attn_backend()
    fa_dec = _unwrap_verify_attn_backend(fa)
    kv_pool = get_token_to_kv_pool(forward_batch)
    kv_pool_id = id(kv_pool)
    cached = getattr(model, "_trellis_mega_b1_cache", None)
    if cached is not None and cached["kv_pool_id"] == kv_pool_id:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None

    def _bail(reason: str):
        _log_b1_once(f"build_mega_b1_fail:{reason}", f"build_mega_b1_state bailed: {reason}")
        return None

    if (
        not hasattr(fa_dec, "get_fused_kv_write_buffers")
        or not hasattr(fa, "forward_metadata")
        or not hasattr(fa, "sconv_state")
        or getattr(fa_dec, "mxfp8_via_bf16", False)
        or getattr(fa_dec, "kv_cache_is_mxfp8", False)
        or getattr(fa_dec, "is_prefill_aware_swa", False)
        or getattr(model.norm, "pre_weight", None) is not None
        or getattr(model.embed_norm, "pre_weight", None) is not None
        or not getattr(model.attn_res, "normalize_values", False)
    ):
        return _bail(
            f"fa_or_model_attr(type={type(fa).__name__},dec={type(fa_dec).__name__},has_kv_w={hasattr(fa_dec,'get_fused_kv_write_buffers')},"
            f"has_fm={hasattr(fa,'forward_metadata')},has_sc={hasattr(fa,'sconv_state')},"
            f"pa_swa={getattr(fa_dec,'is_prefill_aware_swa',False)},norm_val={getattr(model.attn_res,'normalize_values',False)})"
        )

    cfg = model.config
    if int(cfg.hidden_size) != 2304 or cfg.loop_config is None or int(cfg.loop_config.get("gate_rank", 0)) != 64:
        return _bail(f"cfg_shape(H={cfg.hidden_size},loop={cfg.loop_config})")
    if model.loop_scaled_queries is None:
        return _bail("loop_scaled_queries_is_None")

    # Validate that every layer uses our packed B5C + Trellis modules on TP=1.
    for lid_chk, layer in enumerate(model.layers):
        if (
            getattr(layer.attn, "tp_size", 1) != 1
            or not isinstance(layer.attn.kvqr, B5CKVQRLinear)
            or not isinstance(layer.attn.wo_ud, B5CLinear)
            or getattr(layer.attn.wo_ud, "layout", None) != "rg8"
            or not isinstance(layer.mlp.experts, Inkling2TrellisExperts)
            or layer.attn.num_tp_heads != 24
            or layer.attn.num_tp_kv_heads != 8
            or layer.attn.head_dim != 128
            or layer.attn.d_rel != 16
            or layer.attn.rel_extent != 1024
            or layer.attn.split_sizes[:6] != [1024, 1024, 3072, 384, 3072, 24]
            or layer.attn_sconv.is_dynamic
            or layer.mlp_sconv.is_dynamic
            or layer.attn_sconv.kernel_size != (4,)
            or layer.mlp_sconv.kernel_size != (4,)
            or layer.attn.k_sconv.kernel_size != (4,)
            or layer.attn.v_sconv.kernel_size != (4,)
            or (layer.is_local and (layer.attn.k_sconv.is_dynamic or layer.attn.v_sconv.is_dynamic))
            or ((not layer.is_local) and ((not layer.attn.k_sconv.is_dynamic) or (not layer.attn.v_sconv.is_dynamic)))
        ):
            return _bail(f"layer_validate(lid={lid_chk},splits={layer.attn.split_sizes},rel={layer.attn.rel_extent},wo_layout={getattr(layer.attn.wo_ud,'layout',None)})")

    schedule, (final_blks, final_part) = _compute_visit_slot_schedule(cfg)
    if len(schedule) > 48 or len(final_blks) > 4:
        return _bail(f"schedule(len={len(schedule)},final_blks={len(final_blks)})")

    keepalive: list[torch.Tensor] = []

    def _keep(t: torch.Tensor) -> torch.Tensor:
        tc = t.contiguous()
        keepalive.append(tc)
        return tc

    desc = ops.DecodeB1ModelDesc()
    embed_w = _keep(model.embed_tokens.weight)
    embed_nw = _keep(model.embed_norm.weight)
    final_nw = _keep(model.norm.weight)
    if embed_w.dtype != torch.bfloat16 or embed_nw.dtype != torch.bfloat16 or final_nw.dtype != torch.bfloat16:
        return _bail(f"embed_or_norm_dtype({embed_w.dtype},{embed_nw.dtype},{final_nw.dtype})")

    out_q = model.attn_res.scaled_query("output", 0)
    if out_q is None:
        raw_q = model.attn_res.output_query
        out_q = raw_q.float() * (raw_q.shape[-1] ** -0.5)
    out_q = _keep(out_q.to(dtype=torch.float32))

    exp0 = model.layers[0].mlp.experts
    if exp0._h4_tables is None or exp0._tables_f32 is None:
        return _bail("exp0_tables_None")
    tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32 = exp0._tables_f32
    desc.embed_w = embed_w.data_ptr()
    desc.embed_norm_w = embed_nw.data_ptr()
    desc.embed_norm_eps = float(model.embed_norm.eps)
    desc.final_out_q = out_q.data_ptr()
    desc.final_norm_w = final_nw.data_ptr()
    desc.final_norm_eps = float(model.norm.eps)
    desc.final_n_stack = len(final_blks)
    for i, bidx in enumerate(final_blks):
        desc.final_blk_idx[i] = bidx
    desc.final_partial_idx = final_part
    desc.h4_tables = exp0._h4_tables.data_ptr()
    desc.tbl2_f32 = tbl2_f32.data_ptr()
    desc.tbl3_f32 = tbl3_f32.data_ptr()
    desc.tbl4_f32 = tbl4_f32.data_ptr()
    desc.tbl5_f32 = tbl5_f32.data_ptr()

    tq_pool_ref = None
    first_local_attn = None
    first_global_attn = None
    swa_write_locs_ptr: Optional[int] = None
    core_start = int(cfg.loop_core_layers.start)
    loop_sq = _keep(model.loop_scaled_queries.to(dtype=torch.float32))

    # Cache per-layer contiguous weights so repeated core-layer visits share the exact tensors.
    layer_cache: dict[int, dict] = {}
    for lid, layer in enumerate(model.layers):
        attn_mod = layer.attn
        rel_T = getattr(attn_mod, "_rel_proj_T", None)
        if rel_T is None or rel_T.dtype != torch.bfloat16 or tuple(rel_T.shape) != (1024, 16):
            return _bail(f"rel_T(lid={lid},val={None if rel_T is None else (rel_T.dtype,tuple(rel_T.shape))})")
        q_sc = attn_mod.q_l2_clip.scale
        r_sc = attn_mod.rel_l2_clip.scale
        if q_sc is None or r_sc is None or q_sc.dtype != r_sc.dtype or q_sc.dtype not in (torch.bfloat16, torch.float32):
            return _bail(f"qr_scale(lid={lid})")
        q_sc = _keep(q_sc)
        r_sc = _keep(r_sc)
        if layer.is_local:
            if getattr(layer.attn_norm, "pre_weight", None) is not None:
                return _bail(f"attn_norm_pre_weight(lid={lid})")
            attn_nw = _keep(layer.attn_norm.weight)
            attn_eps = float(layer.attn_norm.eps)
            k_sw = attn_mod.k_sconv._weight_2d()
            v_sw = attn_mod.v_sconv._weight_2d()
            keepalive.extend((k_sw, v_sw))
            k_wp = v_wp = None
        else:
            if getattr(layer.q_input_norm, "pre_weight", None) is not None:
                return _bail(f"q_input_norm_pre_weight(lid={lid})")
            qkv_w = getattr(layer, "_qkv_norm_weight", None)
            if qkv_w is None:
                qkv_w = torch.stack(
                    [layer.q_input_norm.weight.data, layer.k_input_norm.weight.data, layer.v_input_norm.weight.data]
                )
            attn_nw = _keep(qkv_w)
            attn_eps = float(layer.q_input_norm.eps)
            k_sw = attn_mod.k_sconv.static_w
            v_sw = attn_mod.v_sconv.static_w
            keepalive.extend((k_sw, v_sw))
            k_wp = _keep(attn_mod.k_sconv.weight_proj.to(dtype=torch.bfloat16))
            v_wp = _keep(attn_mod.v_sconv.weight_proj.to(dtype=torch.bfloat16))
        if k_sw.dtype != v_sw.dtype or k_sw.stride() != v_sw.stride():
            return _bail(f"kv_sw_mismatch(lid={lid},{k_sw.dtype},{v_sw.dtype},{k_sw.stride()},{v_sw.stride()})")
        attn_q = None
        if lid > 0:
            aq = model.attn_res.scaled_query("attn", lid)
            if aq is None:
                raw = model.attn_res.attn_query(lid)
                aq = raw.float() * (raw.shape[-1] ** -0.5)
            attn_q = _keep(aq.to(dtype=torch.float32))
        mq = model.attn_res.scaled_query("mlp", lid)
        if mq is None:
            raw = model.attn_res.mlp_queries[lid]
            mq = raw.float() * (raw.shape[-1] ** -0.5)
        mlp_q = _keep(mq.to(dtype=torch.float32))
        if getattr(layer.mlp_norm, "pre_weight", None) is not None:
            return _bail(f"mlp_norm_pre_weight(lid={lid})")
        mlp_nw = _keep(layer.mlp_norm.weight)
        gate_w = _keep(layer.mlp.gate.weight)
        gate_b = _keep(layer.mlp.gate.bias.to(dtype=torch.float32)) if layer.mlp.gate.bias is not None else None
        ctrl_d = ctrl_g = ctrl_f = None
        if layer.controller_weights is not None:
            d_w, g_w, f_w = layer.controller_weights
            ctrl_d, ctrl_g, ctrl_f = _keep(d_w), _keep(g_w), _keep(f_w)
        a_sw = layer.attn_sconv._weight_2d()
        m_sw = layer.mlp_sconv._weight_2d()
        keepalive.extend((a_sw, m_sw))
        sink_w = _keep(attn_mod.kvqr.sink_weight) if attn_mod.kvqr.sink_weight is not None else None
        layer_cache[lid] = {
            "attn_q": attn_q, "mlp_q": mlp_q, "attn_nw": attn_nw, "attn_eps": attn_eps,
            "mlp_nw": mlp_nw, "ctrl_d": ctrl_d, "ctrl_g": ctrl_g, "ctrl_f": ctrl_f,
            "k_sw": k_sw, "v_sw": v_sw, "k_wp": k_wp, "v_wp": v_wp,
            "q_sc": q_sc, "r_sc": r_sc, "rel_T": rel_T, "a_sw": a_sw, "m_sw": m_sw,
            "gate_w": gate_w, "gate_b": gate_b, "sink_w": sink_w,
        }

    for v_idx, item in enumerate(schedule):
        lid = item["layer_id"]
        pass_idx = item["pass_idx"]
        layer = model.layers[lid]
        attn_mod = layer.attn
        lc = layer_cache[lid]
        vd = desc.visits[v_idx]

        vd.is_local = 1 if layer.is_local else 0
        vd.has_msg = 1 if item["has_msg"] else 0
        vd.attn_n_stack = len(item["attn_blks"])
        for i, bidx in enumerate(item["attn_blks"]):
            vd.attn_blk_idx[i] = bidx
        vd.attn_partial_idx = item["attn_part"]
        vd.msg_prev_idx[0] = item["msg_prev"][0]
        vd.msg_prev_idx[1] = item["msg_prev"][1]
        vd.mlp_is_boundary = 1 if item["mlp_is_boundary"] else 0
        vd.mlp_n_stack = len(item["mlp_blks"])
        for i, bidx in enumerate(item["mlp_blks"]):
            vd.mlp_blk_idx[i] = bidx
        vd.out_partial_idx = item["out_part"]
        vd.pin_b5c_l2 = 1 if getattr(attn_mod.kvqr, "l2_pin", False) else 0
        vd.kv_sconv_w_f32 = 1 if lc["k_sw"].dtype == torch.float32 else 0
        vd.qr_scale_f32 = 1 if lc["q_sc"].dtype == torch.float32 else 0
        vd.attn_sconv_w_f32 = 1 if lc["a_sw"].dtype == torch.float32 else 0
        vd.mlp_sconv_w_f32 = 1 if lc["m_sw"].dtype == torch.float32 else 0

        vd.attn_q = lc["attn_q"].data_ptr() if lc["attn_q"] is not None else 0
        vd.mlp_q = lc["mlp_q"].data_ptr()
        if item["has_msg"]:
            if lc["ctrl_d"] is None:
                return _bail(f"ctrl_d_None(v={v_idx},lid={lid})")
            vd.cross_q = loop_sq[lid - core_start].data_ptr()
            vd.ctrl_down = lc["ctrl_d"].data_ptr()
            vd.ctrl_gain = lc["ctrl_g"].data_ptr()
            vd.ctrl_forget = lc["ctrl_f"].data_ptr()
        vd.attn_norm_w = lc["attn_nw"].data_ptr()
        vd.mlp_norm_w = lc["mlp_nw"].data_ptr()
        vd.attn_norm_eps = lc["attn_eps"]
        vd.mlp_norm_eps = float(layer.mlp_norm.eps)

        vd.kvqr_words = attn_mod.kvqr.words.data_ptr()
        vd.kvqr_scales = attn_mod.kvqr.scales.data_ptr()
        vd.kvqr_sink_w = lc["sink_w"].data_ptr() if lc["sink_w"] is not None else 0

        conv_lid = int(attn_mod.conv_layer_ids[pass_idx])
        k_scache = fa.sconv_state(layer_id=conv_lid, stream=attn_mod.k_sconv.sconv_type.value)
        v_scache = fa.sconv_state(layer_id=conv_lid, stream=attn_mod.v_sconv.sconv_type.value)
        a_scache = fa.sconv_state(layer_id=conv_lid, stream=layer.attn_sconv.sconv_type.value)
        m_scache = fa.sconv_state(layer_id=conv_lid, stream=layer.mlp_sconv.sconv_type.value)
        if (
            k_scache.dtype != torch.bfloat16 or v_scache.dtype != torch.bfloat16
            or a_scache.dtype != torch.bfloat16 or m_scache.dtype != torch.bfloat16
            or k_scache.stride() != v_scache.stride()
            or k_scache.stride(2) != 1 or a_scache.stride(2) != 1 or m_scache.stride(2) != 1
        ):
            return _bail(f"scache(v={v_idx},dt={k_scache.dtype},st={k_scache.stride()})")

        vd.k_sconv_w = lc["k_sw"].data_ptr()
        vd.v_sconv_w = lc["v_sw"].data_ptr()
        vd.kv_sw0 = int(lc["k_sw"].stride(0))
        vd.kv_sw1 = int(lc["k_sw"].stride(1))
        vd.k_sconv_cache = k_scache.data_ptr()
        vd.v_sconv_cache = v_scache.data_ptr()
        vd.kv_sc0 = int(k_scache.stride(0))
        vd.kv_sc1 = int(k_scache.stride(1))
        vd.q_scale = lc["q_sc"].data_ptr()
        vd.r_scale = lc["r_sc"].data_ptr()
        vd.rel_proj_T = lc["rel_T"].data_ptr()

        p_idx = attn_mod.pass_attn_index[pass_idx]
        radix_attn = attn_mod.attn[p_idx] if isinstance(attn_mod.attn, torch.nn.ModuleList) else attn_mod.attn
        if layer.is_local:
            kv_write = fa_dec.get_fused_kv_write_buffers(radix_attn, forward_batch)
            if kv_write is None:
                return _bail(f"kv_write_None(v={v_idx},lid={lid})")
            kc, vc, wlocs = kv_write
            if kc.dtype != torch.bfloat16 or vc.dtype != torch.bfloat16 or not kc.is_contiguous() or not vc.is_contiguous():
                return _bail(f"kv_buf_layout(v={v_idx},dt={kc.dtype},contig={kc.is_contiguous()},{vc.is_contiguous()})")
            if swa_write_locs_ptr is None:
                swa_write_locs_ptr = wlocs.data_ptr()
            elif wlocs.data_ptr() != swa_write_locs_ptr:
                return _bail(f"wlocs_ptr_mismatch(v={v_idx})")
            vd.swa_k_cache = kc.data_ptr()
            vd.swa_v_cache = vc.data_ptr()
            if first_local_attn is None:
                first_local_attn = radix_attn
        else:
            tq_pool, pool_lidx = resolve_tq_global_pool(kv_pool, radix_attn.layer_id)
            if tq_pool is None:
                return _bail(f"tq_pool_None(v={v_idx},lid={lid},radix_lid={radix_attn.layer_id})")
            if tq_pool_ref is None:
                tq_pool_ref = tq_pool
            elif tq_pool is not tq_pool_ref:
                return _bail(f"tq_pool_ref_mismatch(v={v_idx})")
            vd.k_wproj = lc["k_wp"].data_ptr()
            vd.v_wproj = lc["v_wp"].data_ptr()
            vd.tq_signs = attn_mod._tq_signs.data_ptr()
            vd.tq_words = tq_pool.tq_words[pool_lidx].data_ptr()
            vd.tq_scales = tq_pool.tq_scales[pool_lidx].data_ptr()
            vd.pk_k_rot = tq_pool.pk_k_rot[pool_lidx].data_ptr()
            vd.pk_v_rot = tq_pool.pk_v_rot[pool_lidx].data_ptr()
            vd.manage_pk = 1 if pool_lidx == 0 else 0
            if first_global_attn is None:
                first_global_attn = (attn_mod, radix_attn)

        vd.wo_words = attn_mod.wo_ud.words.data_ptr()
        vd.wo_scales = attn_mod.wo_ud.scales.data_ptr()
        vd.attn_sconv_w = lc["a_sw"].data_ptr()
        vd.attn_sw0 = int(lc["a_sw"].stride(0))
        vd.attn_sw1 = int(lc["a_sw"].stride(1))
        vd.attn_sconv_cache = a_scache.data_ptr()
        vd.attn_sc0 = int(a_scache.stride(0))
        vd.attn_sc1 = int(a_scache.stride(1))

        vd.gate_w = lc["gate_w"].data_ptr()
        vd.gate_bias = lc["gate_b"].data_ptr() if lc["gate_b"] is not None else 0
        vd.route_scale = float(layer.mlp.gate.route_scale)
        vd.gate_cap = float(layer.mlp.experts.gate_cap)
        vd.up_cap = float(layer.mlp.experts.up_cap)
        vd.gu_metas = layer.mlp.experts.gu_metas.data_ptr()
        vd.dn_metas = layer.mlp.experts.dn_metas.data_ptr()
        vd.mlp_sconv_w = lc["m_sw"].data_ptr()
        vd.mlp_sw0 = int(lc["m_sw"].stride(0))
        vd.mlp_sw1 = int(lc["m_sw"].stride(1))
        vd.mlp_sconv_cache = m_scache.data_ptr()
        vd.mlp_sc0 = int(m_scache.stride(0))
        vd.mlp_sc1 = int(m_scache.stride(1))

    if first_local_attn is None or tq_pool_ref is None or first_global_attn is None:
        return _bail("missing_local_or_global_attn")

    g_attn_mod, _ = first_global_attn
    desc.loc_to_pk = tq_pool_ref.loc_to_pk.data_ptr()
    desc.pk_bitmap = tq_pool_ref.pk_bitmap.data_ptr()
    desc.pk_hint = tq_pool_ref.pk_hint.data_ptr()
    desc.pk_cap = int(tq_pool_ref.pk_cap)
    desc.softmax_scale = float(first_local_attn.scaling)
    desc.qk_threshold = float(model.layers[0].attn.q_l2_clip.threshold)
    desc.rel_threshold = float(model.layers[0].attn.rel_l2_clip.threshold)
    desc.clip_eps = float(model.layers[0].attn.q_l2_clip.eps)
    desc.v_norm_eps = float(model.layers[0].attn.v_norm.eps)
    desc.attn_res_eps = 1e-6
    desc.sconv_scale = float((4 + 1) ** -0.5)
    tau_floor = getattr(g_attn_mod, "log_scaling_n_floor", None)
    desc.tau_floor_rcp = (1.0 / float(tau_floor)) if tau_floor else 0.0
    desc.tau_alpha = float(getattr(g_attn_mod, "log_scaling_alpha", 0.0))
    desc.window_size = int(first_local_attn.sliding_window_size)
    desc.num_visits = len(schedule)

    dev = embed_w.device
    ops.mega_b1_upload_model_desc(desc, dev)
    state = {
        "kv_pool_id": kv_pool_id,
        "desc": desc,
        "keepalive": keepalive,
        "first_local_attn": first_local_attn,
        "layer0_sconv": model.layers[0].attn_sconv,
    }
    model._trellis_mega_b1_cache = state
    return state


_LOGGED_B1_STATE: set[str] = set()


def _log_b1_once(tag: str, msg: str) -> None:
    if tag not in _LOGGED_B1_STATE:
        _LOGGED_B1_STATE.add(tag)
        import sys
        sys.stderr.write(f"[sglang-trellis] {msg}\n")
        sys.stderr.flush()
        logger.warning("[sglang-trellis] %s", msg)


def _get_or_build_verify_b8_state(model, forward_batch):
    """Build and register `VerifyB8ModelDesc` once per `(model, kv_pool, layers_to_capture)`."""
    from .modules import B5CKVQRLinear, B5CLinear, Inkling2TrellisExperts
    from .tq_pool import get_token_to_kv_pool, resolve_tq_global_pool
    from sglang.srt.model_executor.forward_context import get_attn_backend

    fa = get_attn_backend()
    fa_dec = _unwrap_verify_attn_backend(fa)
    kv_pool = get_token_to_kv_pool(forward_batch)
    cap_key = tuple(int(x) for x in (model.layers_to_capture or ()))
    cache_key = (id(kv_pool), cap_key)
    cached = getattr(model, "_trellis_verify_b8_cache", None)
    if cached is not None and cached["cache_key"] == cache_key:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None

    def _bail(reason: str):
        _log_b1_once(f"build_vb8_fail:{reason}", f"build_verify_b8_state bailed: {reason}")
        return None

    if (
        not hasattr(fa_dec, "get_fused_kv_write_buffers")
        or not hasattr(fa, "forward_metadata")
        or not hasattr(fa, "sconv_state")
        or not hasattr(fa, "sconv_intermediate_window")
        or getattr(fa_dec, "mxfp8_via_bf16", False)
        or getattr(fa_dec, "kv_cache_is_mxfp8", False)
        or getattr(fa_dec, "is_prefill_aware_swa", False)
        or getattr(model.norm, "pre_weight", None) is not None
        or getattr(model.embed_norm, "pre_weight", None) is not None
        or not getattr(model.attn_res, "normalize_values", False)
    ):
        return _bail(f"fa_or_model_attr(type={type(fa).__name__},dec={type(fa_dec).__name__})")

    cfg = model.config
    if int(cfg.hidden_size) != 2304 or cfg.loop_config is None or int(cfg.loop_config.get("gate_rank", 0)) != 64:
        return _bail(f"cfg_shape(H={cfg.hidden_size},loop={cfg.loop_config})")
    if model.loop_scaled_queries is None:
        return _bail("loop_scaled_queries_is_None")
    if len(cap_key) > 8:
        return _bail(f"too_many_captures({len(cap_key)})")

    wo_layout0 = getattr(model.layers[0].attn.wo_ud, "layout", None)
    if wo_layout0 not in ("rg16", "rg8"):
        return _bail(f"wo_layout0={wo_layout0}")

    for lid_chk, layer in enumerate(model.layers):
        if (
            getattr(layer.attn, "tp_size", 1) != 1
            or not isinstance(layer.attn.kvqr, B5CKVQRLinear)
            or not isinstance(layer.attn.wo_ud, B5CLinear)
            or getattr(layer.attn.wo_ud, "layout", None) != wo_layout0
            or not isinstance(layer.mlp.experts, Inkling2TrellisExperts)
            or layer.attn.num_tp_heads != 24
            or layer.attn.num_tp_kv_heads != 8
            or layer.attn.head_dim != 128
            or layer.attn.d_rel != 16
            or layer.attn.rel_extent != 1024
            or layer.attn.split_sizes[:6] != [1024, 1024, 3072, 384, 3072, 24]
            or layer.attn_sconv.is_dynamic
            or layer.mlp_sconv.is_dynamic
            or layer.attn_sconv.kernel_size != (4,)
            or layer.mlp_sconv.kernel_size != (4,)
            or layer.attn.k_sconv.kernel_size != (4,)
            or layer.attn.v_sconv.kernel_size != (4,)
            or (layer.is_local and (layer.attn.k_sconv.is_dynamic or layer.attn.v_sconv.is_dynamic))
            or ((not layer.is_local) and ((not layer.attn.k_sconv.is_dynamic) or (not layer.attn.v_sconv.is_dynamic)))
        ):
            return _bail(f"layer_validate(lid={lid_chk},wo={getattr(layer.attn.wo_ud,'layout',None)})")

    schedule, (final_blks, final_part) = _compute_visit_slot_schedule(cfg)
    if len(schedule) > 48 or len(final_blks) > 4:
        return _bail(f"schedule(len={len(schedule)},final_blks={len(final_blks)})")

    keepalive: list[torch.Tensor] = []

    def _keep(t: torch.Tensor) -> torch.Tensor:
        tc = t.contiguous()
        keepalive.append(tc)
        return tc

    desc = ops.VerifyB8ModelDesc()
    embed_w = _keep(model.embed_tokens.weight)
    embed_nw = _keep(model.embed_norm.weight)
    final_nw = _keep(model.norm.weight)
    if embed_w.dtype != torch.bfloat16 or embed_nw.dtype != torch.bfloat16 or final_nw.dtype != torch.bfloat16:
        return _bail(f"embed_or_norm_dtype({embed_w.dtype},{embed_nw.dtype},{final_nw.dtype})")

    out_q = model.attn_res.scaled_query("output", 0)
    if out_q is None:
        raw_q = model.attn_res.output_query
        out_q = raw_q.float() * (raw_q.shape[-1] ** -0.5)
    out_q = _keep(out_q.to(dtype=torch.float32))

    exp0 = model.layers[0].mlp.experts
    if exp0._h4_tables is None or exp0._tables_f32 is None:
        return _bail("exp0_tables_None")
    tbl2_f32, tbl3_f32, tbl4_f32, tbl5_f32 = exp0._tables_f32

    desc.embed_w = embed_w.data_ptr()
    desc.embed_norm_w = embed_nw.data_ptr()
    desc.embed_norm_eps = float(model.embed_norm.eps)
    desc.final_out_q = out_q.data_ptr()
    desc.final_norm_w = final_nw.data_ptr()
    desc.final_norm_eps = float(model.norm.eps)
    desc.final_n_stack = len(final_blks)
    for i, bidx in enumerate(final_blks):
        desc.final_blk_idx[i] = bidx
    desc.final_partial_idx = final_part
    desc.wo_is_rg8 = 1 if wo_layout0 == "rg8" else 0
    desc.num_captures = len(cap_key)
    for i, cv in enumerate(cap_key):
        desc.capture_visits[i] = cv
    desc.h4_tables = exp0._h4_tables.data_ptr()
    desc.tbl2_f32 = tbl2_f32.data_ptr()
    desc.tbl3_f32 = tbl3_f32.data_ptr()
    desc.tbl4_f32 = tbl4_f32.data_ptr()
    desc.tbl5_f32 = tbl5_f32.data_ptr()

    tq_pool_ref = None
    first_local_attn = None
    first_global_attn = None
    swa_write_locs_ptr: Optional[int] = None
    core_start = int(cfg.loop_core_layers.start)
    loop_sq = _keep(model.loop_scaled_queries.to(dtype=torch.float32))

    layer_cache: dict[int, dict] = {}
    for lid, layer in enumerate(model.layers):
        attn_mod = layer.attn
        rel_T = getattr(attn_mod, "_rel_proj_T", None)
        if rel_T is None or rel_T.dtype != torch.bfloat16 or tuple(rel_T.shape) != (1024, 16):
            return _bail(f"rel_T(lid={lid})")
        q_sc = attn_mod.q_l2_clip.scale
        r_sc = attn_mod.rel_l2_clip.scale
        if q_sc is None or r_sc is None or q_sc.dtype != r_sc.dtype or q_sc.dtype not in (torch.bfloat16, torch.float32):
            return _bail(f"qr_scale(lid={lid})")
        q_sc = _keep(q_sc)
        r_sc = _keep(r_sc)
        if layer.is_local:
            if getattr(layer.attn_norm, "pre_weight", None) is not None:
                return _bail(f"attn_norm_pre_weight(lid={lid})")
            attn_nw = _keep(layer.attn_norm.weight)
            attn_eps = float(layer.attn_norm.eps)
            k_sw = attn_mod.k_sconv._weight_2d()
            v_sw = attn_mod.v_sconv._weight_2d()
            keepalive.extend((k_sw, v_sw))
            k_wp = v_wp = None
        else:
            if getattr(layer.q_input_norm, "pre_weight", None) is not None:
                return _bail(f"q_input_norm_pre_weight(lid={lid})")
            qkv_w = getattr(layer, "_qkv_norm_weight", None)
            if qkv_w is None:
                qkv_w = torch.stack(
                    [layer.q_input_norm.weight.data, layer.k_input_norm.weight.data, layer.v_input_norm.weight.data]
                )
            attn_nw = _keep(qkv_w)
            attn_eps = float(layer.q_input_norm.eps)
            k_sw = attn_mod.k_sconv.static_w
            v_sw = attn_mod.v_sconv.static_w
            keepalive.extend((k_sw, v_sw))
            k_wp = _keep(attn_mod.k_sconv.weight_proj.to(dtype=torch.bfloat16))
            v_wp = _keep(attn_mod.v_sconv.weight_proj.to(dtype=torch.bfloat16))
        if k_sw.dtype != v_sw.dtype or k_sw.stride() != v_sw.stride():
            return _bail(f"kv_sw_mismatch(lid={lid})")
        attn_q = None
        if lid > 0:
            aq = model.attn_res.scaled_query("attn", lid)
            if aq is None:
                raw = model.attn_res.attn_query(lid)
                aq = raw.float() * (raw.shape[-1] ** -0.5)
            attn_q = _keep(aq.to(dtype=torch.float32))
        mq = model.attn_res.scaled_query("mlp", lid)
        if mq is None:
            raw = model.attn_res.mlp_queries[lid]
            mq = raw.float() * (raw.shape[-1] ** -0.5)
        mlp_q = _keep(mq.to(dtype=torch.float32))
        if getattr(layer.mlp_norm, "pre_weight", None) is not None:
            return _bail(f"mlp_norm_pre_weight(lid={lid})")
        mlp_nw = _keep(layer.mlp_norm.weight)
        gate_w = _keep(layer.mlp.gate.weight)
        gate_b = _keep(layer.mlp.gate.bias.to(dtype=torch.float32)) if layer.mlp.gate.bias is not None else None
        ctrl_d = ctrl_g = ctrl_f = None
        if layer.controller_weights is not None:
            d_w, g_w, f_w = layer.controller_weights
            ctrl_d, ctrl_g, ctrl_f = _keep(d_w), _keep(g_w), _keep(f_w)
        a_sw = layer.attn_sconv._weight_2d()
        m_sw = layer.mlp_sconv._weight_2d()
        keepalive.extend((a_sw, m_sw))
        sink_w = _keep(attn_mod.kvqr.sink_weight) if attn_mod.kvqr.sink_weight is not None else None
        layer_cache[lid] = {
            "attn_q": attn_q, "mlp_q": mlp_q, "attn_nw": attn_nw, "attn_eps": attn_eps,
            "mlp_nw": mlp_nw, "ctrl_d": ctrl_d, "ctrl_g": ctrl_g, "ctrl_f": ctrl_f,
            "k_sw": k_sw, "v_sw": v_sw, "k_wp": k_wp, "v_wp": v_wp,
            "q_sc": q_sc, "r_sc": r_sc, "rel_T": rel_T, "a_sw": a_sw, "m_sw": m_sw,
            "gate_w": gate_w, "gate_b": gate_b, "sink_w": sink_w,
        }

    for v_idx, item in enumerate(schedule):
        lid = item["layer_id"]
        pass_idx = item["pass_idx"]
        layer = model.layers[lid]
        attn_mod = layer.attn
        lc = layer_cache[lid]
        vd = desc.visits[v_idx]

        vd.is_local = 1 if layer.is_local else 0
        vd.has_msg = 1 if item["has_msg"] else 0
        vd.attn_n_stack = len(item["attn_blks"])
        for i, bidx in enumerate(item["attn_blks"]):
            vd.attn_blk_idx[i] = bidx
        vd.attn_partial_idx = item["attn_part"]
        vd.msg_prev_idx[0] = item["msg_prev"][0]
        vd.msg_prev_idx[1] = item["msg_prev"][1]
        vd.mlp_is_boundary = 1 if item["mlp_is_boundary"] else 0
        vd.mlp_n_stack = len(item["mlp_blks"])
        for i, bidx in enumerate(item["mlp_blks"]):
            vd.mlp_blk_idx[i] = bidx
        vd.out_partial_idx = item["out_part"]
        vd.pin_b5c_l2 = 1 if getattr(attn_mod.kvqr, "l2_pin", False) else 0
        vd.kv_sconv_w_f32 = 1 if lc["k_sw"].dtype == torch.float32 else 0
        vd.qr_scale_f32 = 1 if lc["q_sc"].dtype == torch.float32 else 0
        vd.attn_sconv_w_f32 = 1 if lc["a_sw"].dtype == torch.float32 else 0
        vd.mlp_sconv_w_f32 = 1 if lc["m_sw"].dtype == torch.float32 else 0

        vd.attn_q = lc["attn_q"].data_ptr() if lc["attn_q"] is not None else 0
        vd.mlp_q = lc["mlp_q"].data_ptr()
        if item["has_msg"]:
            if lc["ctrl_d"] is None:
                return _bail(f"ctrl_d_None(v={v_idx},lid={lid})")
            vd.cross_q = loop_sq[lid - core_start].data_ptr()
            vd.ctrl_down = lc["ctrl_d"].data_ptr()
            vd.ctrl_gain = lc["ctrl_g"].data_ptr()
            vd.ctrl_forget = lc["ctrl_f"].data_ptr()
        vd.attn_norm_w = lc["attn_nw"].data_ptr()
        vd.mlp_norm_w = lc["mlp_nw"].data_ptr()
        vd.attn_norm_eps = lc["attn_eps"]
        vd.mlp_norm_eps = float(layer.mlp_norm.eps)

        vd.kvqr_words = attn_mod.kvqr.words.data_ptr()
        vd.kvqr_scales = attn_mod.kvqr.scales.data_ptr()
        vd.kvqr_sink_w = lc["sink_w"].data_ptr() if lc["sink_w"] is not None else 0

        conv_lid = int(attn_mod.conv_layer_ids[pass_idx])
        k_scache = fa.sconv_state(layer_id=conv_lid, stream=attn_mod.k_sconv.sconv_type.value)
        v_scache = fa.sconv_state(layer_id=conv_lid, stream=attn_mod.v_sconv.sconv_type.value)
        a_scache = fa.sconv_state(layer_id=conv_lid, stream=layer.attn_sconv.sconv_type.value)
        m_scache = fa.sconv_state(layer_id=conv_lid, stream=layer.mlp_sconv.sconv_type.value)
        k_win = fa.sconv_intermediate_window(layer_id=conv_lid, stream=attn_mod.k_sconv.sconv_type.value)
        v_win = fa.sconv_intermediate_window(layer_id=conv_lid, stream=attn_mod.v_sconv.sconv_type.value)
        a_win = fa.sconv_intermediate_window(layer_id=conv_lid, stream=layer.attn_sconv.sconv_type.value)
        m_win = fa.sconv_intermediate_window(layer_id=conv_lid, stream=layer.mlp_sconv.sconv_type.value)
        if (
            k_scache.dtype != torch.bfloat16 or v_scache.dtype != torch.bfloat16
            or a_scache.dtype != torch.bfloat16 or m_scache.dtype != torch.bfloat16
            or k_scache.stride() != v_scache.stride()
            or k_scache.stride(2) != 1 or a_scache.stride(2) != 1 or m_scache.stride(2) != 1
            or k_win.dtype != torch.bfloat16 or v_win.dtype != torch.bfloat16
            or a_win.dtype != torch.bfloat16 or m_win.dtype != torch.bfloat16
            or k_win.stride(3) != 1 or v_win.stride(3) != 1 or a_win.stride(3) != 1 or m_win.stride(3) != 1
        ):
            return _bail(f"scache_or_win(v={v_idx})")

        vd.k_sconv_w = lc["k_sw"].data_ptr()
        vd.v_sconv_w = lc["v_sw"].data_ptr()
        vd.kv_sw0 = int(lc["k_sw"].stride(0))
        vd.kv_sw1 = int(lc["k_sw"].stride(1))
        vd.k_sconv_cache = k_scache.data_ptr()
        vd.v_sconv_cache = v_scache.data_ptr()
        vd.kv_sc0 = int(k_scache.stride(0))
        vd.kv_sc1 = int(k_scache.stride(1))
        vd.k_window = k_win.data_ptr()
        vd.v_window = v_win.data_ptr()
        vd.k_swb, vd.k_swt, vd.k_sww = int(k_win.stride(0)), int(k_win.stride(1)), int(k_win.stride(2))
        vd.v_swb, vd.v_swt, vd.v_sww = int(v_win.stride(0)), int(v_win.stride(1)), int(v_win.stride(2))
        vd.q_scale = lc["q_sc"].data_ptr()
        vd.r_scale = lc["r_sc"].data_ptr()
        vd.rel_proj_T = lc["rel_T"].data_ptr()

        p_idx = attn_mod.pass_attn_index[pass_idx]
        radix_attn = attn_mod.attn[p_idx] if isinstance(attn_mod.attn, torch.nn.ModuleList) else attn_mod.attn
        if layer.is_local:
            kv_write = fa_dec.get_fused_kv_write_buffers(radix_attn, forward_batch)
            if kv_write is None:
                return _bail(f"kv_write_None(v={v_idx},lid={lid})")
            kc, vc, wlocs = kv_write
            if kc.dtype != torch.bfloat16 or vc.dtype != torch.bfloat16 or not kc.is_contiguous() or not vc.is_contiguous():
                return _bail(f"kv_buf_layout(v={v_idx})")
            if swa_write_locs_ptr is None:
                swa_write_locs_ptr = wlocs.data_ptr()
            elif wlocs.data_ptr() != swa_write_locs_ptr:
                return _bail(f"wlocs_ptr_mismatch(v={v_idx})")
            vd.swa_k_cache = kc.data_ptr()
            vd.swa_v_cache = vc.data_ptr()
            if first_local_attn is None:
                first_local_attn = radix_attn
        else:
            tq_pool, pool_lidx = resolve_tq_global_pool(kv_pool, radix_attn.layer_id)
            if tq_pool is None:
                return _bail(f"tq_pool_None(v={v_idx},lid={lid})")
            if tq_pool_ref is None:
                tq_pool_ref = tq_pool
            elif tq_pool is not tq_pool_ref:
                return _bail(f"tq_pool_ref_mismatch(v={v_idx})")
            vd.k_wproj = lc["k_wp"].data_ptr()
            vd.v_wproj = lc["v_wp"].data_ptr()
            vd.tq_signs = attn_mod._tq_signs.data_ptr()
            vd.tq_words = tq_pool.tq_words[pool_lidx].data_ptr()
            vd.tq_scales = tq_pool.tq_scales[pool_lidx].data_ptr()
            vd.pk_k_rot = tq_pool.pk_k_rot[pool_lidx].data_ptr()
            vd.pk_v_rot = tq_pool.pk_v_rot[pool_lidx].data_ptr()
            vd.manage_pk = 1 if pool_lidx == 0 else 0
            if first_global_attn is None:
                first_global_attn = (attn_mod, radix_attn)

        vd.wo_words = attn_mod.wo_ud.words.data_ptr()
        vd.wo_scales = attn_mod.wo_ud.scales.data_ptr()
        vd.attn_sconv_w = lc["a_sw"].data_ptr()
        vd.attn_sw0 = int(lc["a_sw"].stride(0))
        vd.attn_sw1 = int(lc["a_sw"].stride(1))
        vd.attn_sconv_cache = a_scache.data_ptr()
        vd.attn_sc0 = int(a_scache.stride(0))
        vd.attn_sc1 = int(a_scache.stride(1))
        vd.attn_window = a_win.data_ptr()
        vd.attn_wb, vd.attn_wt, vd.attn_ww = int(a_win.stride(0)), int(a_win.stride(1)), int(a_win.stride(2))

        vd.gate_w = lc["gate_w"].data_ptr()
        vd.gate_bias = lc["gate_b"].data_ptr() if lc["gate_b"] is not None else 0
        vd.route_scale = float(layer.mlp.gate.route_scale)
        vd.gate_cap = float(layer.mlp.experts.gate_cap)
        vd.up_cap = float(layer.mlp.experts.up_cap)
        vd.gu_metas = layer.mlp.experts.gu_metas.data_ptr()
        vd.dn_metas = layer.mlp.experts.dn_metas.data_ptr()
        vd.mlp_sconv_w = lc["m_sw"].data_ptr()
        vd.mlp_sw0 = int(lc["m_sw"].stride(0))
        vd.mlp_sw1 = int(lc["m_sw"].stride(1))
        vd.mlp_sconv_cache = m_scache.data_ptr()
        vd.mlp_sc0 = int(m_scache.stride(0))
        vd.mlp_sc1 = int(m_scache.stride(1))
        vd.mlp_window = m_win.data_ptr()
        vd.mlp_wb, vd.mlp_wt, vd.mlp_ww = int(m_win.stride(0)), int(m_win.stride(1)), int(m_win.stride(2))

    if first_local_attn is None or tq_pool_ref is None or first_global_attn is None:
        return _bail("missing_local_or_global_attn")

    g_attn_mod, _ = first_global_attn
    desc.loc_to_pk = tq_pool_ref.loc_to_pk.data_ptr()
    desc.pk_bitmap = tq_pool_ref.pk_bitmap.data_ptr()
    desc.pk_hint = tq_pool_ref.pk_hint.data_ptr()
    desc.pk_cap = int(tq_pool_ref.pk_cap)
    desc.softmax_scale = float(first_local_attn.scaling)
    desc.qk_threshold = float(model.layers[0].attn.q_l2_clip.threshold)
    desc.rel_threshold = float(model.layers[0].attn.rel_l2_clip.threshold)
    desc.clip_eps = float(model.layers[0].attn.q_l2_clip.eps)
    desc.v_norm_eps = float(model.layers[0].attn.v_norm.eps)
    desc.attn_res_eps = 1e-6
    desc.sconv_scale = float((4 + 1) ** -0.5)
    tau_floor = getattr(g_attn_mod, "log_scaling_n_floor", None)
    desc.tau_floor_rcp = (1.0 / float(tau_floor)) if tau_floor else 0.0
    desc.tau_alpha = float(getattr(g_attn_mod, "log_scaling_alpha", 0.0))
    desc.window_size = int(first_local_attn.sliding_window_size)
    desc.num_visits = len(schedule)

    handle = ops.verify_b8_register_model(desc)
    state = {
        "cache_key": cache_key,
        "handle": handle,
        "desc": desc,
        "keepalive": keepalive,
        "first_local_attn": first_local_attn,
        "layer0_sconv": model.layers[0].attn_sconv,
        "num_captures": len(cap_key),
    }
    model._trellis_verify_b8_cache = state
    return state


def _try_verify_b8_forward(self, input_ids, positions, forward_batch):
    """Run full 48-visit TARGET_VERIFY (`bs=1, V in 1..8`) entirely inside C++/CUDA."""
    V = int(input_ids.shape[0])
    if (
        os.environ.get("SGLANG_TRELLIS_VERIFY_B8", "0") != "1"
        or int(forward_batch.batch_size) != 1
        or V < 1
        or V > 8
        or not input_ids.is_cuda
        or input_ids.dtype not in (torch.int32, torch.int64)
    ):
        return None

    state = _get_or_build_verify_b8_state(self, forward_batch)
    if state is None:
        return None

    from sglang.srt.model_executor.forward_context import get_attn_backend
    from .tq_pool import _query_req_and_seqlens, get_req_to_token_pool

    fa = get_attn_backend()
    fa_dec = _unwrap_verify_attn_backend(fa)
    meta = getattr(fa_dec, "forward_metadata", None) or getattr(fa, "forward_metadata", None)
    if (
        meta is None
        or (getattr(fa_dec, "local_attn_builder", None) is not None and fa_dec.local_attn_builder.applies(state["first_local_attn"], meta))
        or getattr(fa_dec, "topk", 1) > 1
    ):
        _log_b1_once("vb8_fb_meta", f"VERIFY_B8 fallback: meta={meta is not None} topk={getattr(fa_dec, 'topk', 1)}")
        return None

    kv_write = fa_dec.get_fused_kv_write_buffers(state["first_local_attn"], forward_batch)
    if kv_write is None:
        _log_b1_once("vb8_fb_kvwrite", "VERIFY_B8 fallback: get_fused_kv_write_buffers returned None")
        return None
    _, _, swa_write_locs = kv_write
    swa_pt = meta.swa_page_table if getattr(fa_dec, "use_sliding_window_kv_pool", False) else meta.page_table
    seq_lens = meta.cache_seqlens_int32
    if swa_pt is None or seq_lens is None or swa_pt.dtype != torch.int32 or swa_pt.stride(1) != 1:
        _log_b1_once("vb8_fb_swapt", "VERIFY_B8 fallback: swa_pt/seq_lens invalid")
        return None

    sconv_meta = state["layer0_sconv"]._conv_state(forward_batch)
    pre = sconv_meta.precomputed
    if pre is None or "safe_idx" not in pre or "cache_mask" not in pre:
        _log_b1_once("vb8_fb_sconv_pre", "VERIFY_B8 fallback: sconv precomputed missing safe_idx/cache_mask")
        return None
    sconv_idx = pre["safe_idx"]
    sconv_mask = pre["cache_mask"]
    win_rows = sconv_meta.verify_scratch_rows
    if sconv_idx.dtype != torch.int64 or sconv_mask.dtype != torch.bool:
        _log_b1_once("vb8_fb_sconv_dt", f"VERIFY_B8 fallback: sconv_idx={sconv_idx.dtype} sconv_mask={sconv_mask.dtype}")
        return None
    if win_rows is not None and win_rows.dtype != torch.int32:
        win_rows = win_rows.to(dtype=torch.int32).contiguous()

    dev = input_ids.device
    ids_c = input_ids if input_ids.is_contiguous() else input_ids.contiguous()
    pos_c = positions if (positions.is_contiguous() and positions.dtype == torch.int64) else positions.to(dtype=torch.int64).contiguous()
    wl_c = swa_write_locs if (swa_write_locs.is_contiguous() and swa_write_locs.dtype in (torch.int32, torch.int64)) else swa_write_locs.to(dtype=torch.int64).contiguous()
    ocl_c = forward_batch.out_cache_loc if (forward_batch.out_cache_loc.is_contiguous() and forward_batch.out_cache_loc.dtype == torch.int64) else forward_batch.out_cache_loc.to(dtype=torch.int64).contiguous()
    req_idx = forward_batch.req_pool_indices[:1]
    req_idx_c = req_idx if (req_idx.is_contiguous() and req_idx.dtype == torch.int32) else req_idx.to(dtype=torch.int32).contiguous()
    req_to_tok = get_req_to_token_pool(forward_batch).req_to_token
    _, _, max_sl = _query_req_and_seqlens(forward_batch, V)

    sm_count = ops._CACHED_CAPS.get(dev.index or 0, (188,))[0]
    swa_sp_env = os.environ.get("SGLANG_TRELLIS_SWA_VERIFY_SPLITS")
    # The full verify engine retains its 8-split cap. The shared kernel can use fewer on device.
    default_swa_sp = max(1, min((sm_count + 7) // 8, 8))
    swa_splits = max(1, min(int(swa_sp_env), 64)) if swa_sp_env else default_swa_sp
    tq_sp_env = os.environ.get("SGLANG_TRELLIS_TQ_VERIFY_SPLITS")
    if tq_sp_env:
        tq_splits = max(1, min(int(tq_sp_env), 64))
    elif max_sl < 0:
        tq_splits = max(1, min(-max_sl, 64))
    else:
        # tq_verify_fused launches dim3(8, tq_splits) across ALL V tokens in one CTA!
        max_tiles = max(1, (max_sl + 31) // 32)
        target_splits = max(1, (sm_count + 7) // 8)
        tq_splits = max(1, min(target_splits, max_tiles, 64))

    sc = ops.get_scratch(dev).ensure_verify_b8()
    out_hidden = sc["out_hidden"][:V]
    n_cap = state["num_captures"]
    out_aux = None
    if n_cap > 0:
        ext_buf = getattr(forward_batch, "aux_hidden_states_buffer", None)
        if ext_buf is not None and tuple(ext_buf.shape) == (V, n_cap * 2304) and ext_buf.dtype == torch.bfloat16 and ext_buf.is_contiguous():
            out_aux = ext_buf
        else:
            out_aux = sc["out_aux_flat"][: V * n_cap * 2304].view(V, n_cap * 2304)

    ra = ops.VerifyB8RuntimeArgs()
    ra.input_ids = ids_c.data_ptr()
    ra.input_embeds = 0
    ra.positions = pos_c.data_ptr()
    ra.seq_lens = seq_lens.data_ptr()
    ra.swa_page_table = swa_pt.data_ptr()
    ra.swa_write_locs = wl_c.data_ptr()
    ra.tq_req_to_token = req_to_tok.data_ptr()
    ra.tq_req_idx = req_idx_c.data_ptr()
    ra.tq_out_cache_loc = ocl_c.data_ptr()
    ra.sconv_indices = sconv_idx.data_ptr()
    ra.sconv_mask = sconv_mask.data_ptr()
    ra.window_rows = win_rows.data_ptr() if win_rows is not None else 0
    ra.h_slots = sc["h_slots"].data_ptr()
    ra.x_qkv = sc["x_qkv"].data_ptr()
    ra.projected = sc["projected"].data_ptr()
    ra.attn_out = sc["attn_out"].data_ptr()
    ra.wo_raw = sc["wo_raw"].data_ptr()
    ra.attention = sc["attention"].data_ptr()
    ra.mlp_in = sc["mlp_in"].data_ptr()
    ra.mlp_msg_f32 = sc["mlp_msg_f32"].data_ptr()
    ra.ctrl_workspace = sc["ctrl_workspace"].data_ptr()
    ra.gate_logits = sc["gate_logits"].data_ptr()
    ra.gate_cnt = sc["gate_cnt"].data_ptr()
    ra.topk_weights = sc["topk_weights"].data_ptr()
    ra.topk_ids = sc["topk_ids"].data_ptr()
    ra.dedup_plan = sc["dedup_plan"].data_ptr()
    ra.moe_act = sc["moe_act"].data_ptr()
    ra.moe_routed = sc["moe_routed"].data_ptr()
    ra.moe_dn_part = sc["moe_dn_part"].data_ptr()
    ra.moe_dn_cnt = sc["moe_dn_cnt"].data_ptr()
    ra.attn_part_o = sc["attn_part_o"].data_ptr()
    ra.attn_part_m = sc["attn_part_m"].data_ptr()
    ra.attn_part_l = sc["attn_part_l"].data_ptr()
    ra.attn_split_cnt = sc["attn_split_cnt"].data_ptr()
    ra.out_hidden = out_hidden.data_ptr()
    ra.out_aux_hidden = out_aux.data_ptr() if out_aux is not None else 0
    ra.out_logits_f32 = 0
    ra.out_logits_bf16 = 0
    ra.V = V
    ra.swa_page_table_stride = int(swa_pt.stride(0))
    ra.swa_page_size = int(fa_dec.page_size)
    ra.tq_req_stride = int(req_to_tok.stride(0))
    ra.swa_splits = swa_splits
    ra.tq_splits = tq_splits
    ra.moe_quad_splits = int(os.environ.get("SGLANG_TRELLIS_QUAD_SPLITS", "72"))
    ra.input_ids_is_i32 = 1 if ids_c.dtype == torch.int32 else 0
    ra.skip_embed_norm = 0
    ra.swa_write_locs_is_i32 = 1 if wl_c.dtype == torch.int32 else 0
    ra.use_pdl = 1 if ops._use_pdl(dev) else 0

    use_plugins = os.environ.get("SGLANG_TRELLIS_VERIFY_B8_PLUGINS", "1") != "0"
    capturing = bool(torch.cuda.is_current_stream_capturing())
    ops.verify_b8_step(state["handle"], ra, dev, use_plugins=use_plugins)
    _log_b1_once(
        f"vb8_active_V{V}_{capturing}_{use_plugins}",
        f"VERIFY_B8 ACTIVE V={V} plugins={use_plugins} capturing={capturing} swa_splits={swa_splits} tq_splits={tq_splits} caps={n_cap}",
    )
    if out_aux is not None:
        return out_hidden, out_aux
    return out_hidden


def _around_model_forward(original_fn, self, input_ids, positions, forward_batch, input_embeds=None):
    if _is_hip():
        return original_fn(self, input_ids, positions, forward_batch, input_embeds=input_embeds)
    if (
        get_trellis_ckpt_dir() is not None
        and input_embeds is None
        and forward_batch.forward_mode.is_target_verify()
    ):
        vb8_out = _try_verify_b8_forward(self, input_ids, positions, forward_batch)
        if vb8_out is not None:
            return vb8_out

    b1_mode = os.environ.get("SGLANG_TRELLIS_B1_MODE", "perop").strip().lower()
    if (
        b1_mode in ("perop", "off", "0", "false")
        or get_trellis_ckpt_dir() is None
        or input_embeds is not None
        or not forward_batch.forward_mode.is_decode()
        or int(input_ids.shape[0]) != 1
        or bool(self.layers_to_capture)
        or not input_ids.is_cuda
        or input_ids.dtype not in (torch.int32, torch.int64)
    ):
        return original_fn(self, input_ids, positions, forward_batch, input_embeds=input_embeds)

    state = _get_or_build_mega_b1_state(self, forward_batch)
    if state is None:
        _log_b1_once("fb_state", f"B1 {b1_mode} fallback: _get_or_build_mega_b1_state returned None (capturing={torch.cuda.is_current_stream_capturing()})")
        return original_fn(self, input_ids, positions, forward_batch, input_embeds=input_embeds)

    from sglang.srt.model_executor.forward_context import get_attn_backend
    from .tq_pool import _query_req_and_seqlens, get_req_to_token_pool

    fa = get_attn_backend()
    fa_dec = _unwrap_verify_attn_backend(fa)
    meta = getattr(fa_dec, "forward_metadata", None) or getattr(fa, "forward_metadata", None)
    if (
        meta is None
        or (getattr(fa_dec, "local_attn_builder", None) is not None and fa_dec.local_attn_builder.applies(state["first_local_attn"], meta))
        or (forward_batch.spec_info is not None and getattr(fa_dec, "topk", 1) > 1)
    ):
        _log_b1_once("fb_meta", f"B1 {b1_mode} fallback: meta={meta is not None} local_builder={getattr(fa_dec, 'local_attn_builder', None) is not None}")
        return original_fn(self, input_ids, positions, forward_batch, input_embeds=input_embeds)

    kv_write = fa_dec.get_fused_kv_write_buffers(state["first_local_attn"], forward_batch)
    if kv_write is None:
        _log_b1_once("fb_kvwrite", f"B1 {b1_mode} fallback: get_fused_kv_write_buffers returned None")
        return original_fn(self, input_ids, positions, forward_batch, input_embeds=input_embeds)
    _, _, swa_write_locs = kv_write
    swa_pt = meta.swa_page_table if getattr(fa_dec, "use_sliding_window_kv_pool", False) else meta.page_table
    seq_lens = meta.cache_seqlens_int32
    if swa_pt is None or seq_lens is None or swa_pt.dtype != torch.int32 or swa_pt.stride(1) != 1:
        _log_b1_once("fb_swapt", f"B1 {b1_mode} fallback: swa_pt/seq_lens invalid")
        return original_fn(self, input_ids, positions, forward_batch, input_embeds=input_embeds)

    sconv_meta = state["layer0_sconv"]._conv_state(forward_batch)
    pre = sconv_meta.precomputed
    sconv_idx = pre["safe_idx"]
    sconv_mask = pre["cache_mask"]
    track_mask = forward_batch.mamba_track_mask
    track_idx = sconv_meta.track_cache_indices
    if track_mask is not None and (
        track_mask.dtype != torch.bool or track_idx is None or track_idx.dtype != torch.int64
    ):
        _log_b1_once("fb_track", f"B1 {b1_mode} fallback: track_mask/track_idx mismatch")
        return original_fn(self, input_ids, positions, forward_batch, input_embeds=input_embeds)
    if sconv_idx.dtype != torch.int64 or sconv_mask.dtype != torch.bool:
        _log_b1_once("fb_sconv", f"B1 {b1_mode} fallback: sconv_idx={sconv_idx.dtype} sconv_mask={sconv_mask.dtype}")
        return original_fn(self, input_ids, positions, forward_batch, input_embeds=input_embeds)

    dev = input_ids.device
    ids_c = input_ids.contiguous()
    pos_c = positions if (positions.is_contiguous() and positions.dtype == torch.int64) else positions.to(dtype=torch.int64).contiguous()
    wl_c = swa_write_locs if (swa_write_locs.is_contiguous() and swa_write_locs.dtype in (torch.int32, torch.int64)) else swa_write_locs.to(dtype=torch.int64).contiguous()
    ocl_c = forward_batch.out_cache_loc if (forward_batch.out_cache_loc.is_contiguous() and forward_batch.out_cache_loc.dtype == torch.int64) else forward_batch.out_cache_loc.to(dtype=torch.int64).contiguous()
    q_req, _, max_sl = _query_req_and_seqlens(forward_batch, 1)
    q_req_c = q_req if (q_req.is_contiguous() and q_req.dtype == torch.int32) else q_req.to(dtype=torch.int32).contiguous()
    req_to_tok = get_req_to_token_pool(forward_batch).req_to_token

    sm_count = ops._CACHED_CAPS.get(dev.index or 0, (188,))[0]
    swa_sp_env = os.environ.get("SGLANG_TRELLIS_SWA_DECODE_SPLITS")
    if swa_sp_env:
        swa_splits = max(1, min(int(swa_sp_env), 64))
    else:
        # 16 splits (128 CTAs -> fast parallel Stage 5 combine, zero serial tail!).
        swa_splits = 16
    if max_sl < 0:
        tq_splits = max(1, min(-max_sl, 64))
    else:
        tq_splits = max(1, min(ops.compute_tq_splits(1, max_sl, sm_count), 64))

    sc = ops.get_scratch(dev).ensure_mega_b1()
    ra = ops.DecodeB1RuntimeArgs()
    ra.input_ids = ids_c.data_ptr()
    ra.positions = pos_c.data_ptr()
    ra.seq_lens = seq_lens.data_ptr()
    ra.swa_page_table = swa_pt.data_ptr()
    ra.swa_write_locs = wl_c.data_ptr()
    ra.tq_req_to_token = req_to_tok.data_ptr()
    ra.tq_req_idx = q_req_c.data_ptr()
    ra.tq_out_cache_loc = ocl_c.data_ptr()
    ra.sconv_indices = sconv_idx.data_ptr()
    ra.sconv_mask = sconv_mask.data_ptr()
    ra.track_mask = track_mask.data_ptr() if track_mask is not None else 0
    ra.track_indices = track_idx.data_ptr() if track_mask is not None else 0
    ra.h_slots = sc["h_slots"].data_ptr()
    ra.x_qkv = sc["x_qkv"].data_ptr()
    ra.projected = sc["projected"].data_ptr()
    ra.attn_out = sc["attn_out"].data_ptr()
    ra.attention = sc["attention"].data_ptr()
    ra.mlp_in = sc["mlp_in"].data_ptr()
    ra.topk_weights = sc["topk_weights"].data_ptr()
    ra.topk_ids = sc["topk_ids"].data_ptr()
    ra.moe_act = sc["moe_act"].data_ptr()
    ra.moe_dn_part = sc["moe_dn_part"].data_ptr()
    ra.moe_dn_cnt = sc["moe_dn_cnt"].data_ptr()
    ra.moe_slot_bar = sc["moe_slot_bar"].data_ptr()
    ra.attn_part_o = sc["attn_part_o"].data_ptr()
    ra.attn_part_m = sc["attn_part_m"].data_ptr()
    ra.attn_part_l = sc["attn_part_l"].data_ptr()
    ra.attn_split_cnt = sc["attn_split_cnt"].data_ptr()
    ra.ctrl_mix_f32 = sc["ctrl_mix_f32"].data_ptr()
    ra.ctrl_msg_f32 = sc["ctrl_msg_f32"].data_ptr()
    ra.ctrl_merged_f32 = sc["ctrl_merged_f32"].data_ptr()
    ra.ctrl_sq_part = sc["ctrl_sq_part"].data_ptr()
    ra.gate_logits = sc["gate_logits"].data_ptr()
    ra.grid_bar = sc["grid_bar"].data_ptr()
    ra.out_hidden = sc["out_hidden"].data_ptr()
    ra.swa_page_table_stride = int(swa_pt.stride(0))
    ra.swa_page_size = int(fa_dec.page_size)
    ra.tq_req_stride = int(req_to_tok.stride(0))
    ra.input_ids_is_i32 = 1 if ids_c.dtype == torch.int32 else 0
    ra.swa_write_locs_is_i32 = 1 if wl_c.dtype == torch.int32 else 0
    ra.swa_splits = swa_splits
    ra.tq_splits = tq_splits

    capturing = bool(torch.cuda.is_current_stream_capturing())
    out_hidden = ops.mega_b1_decode_step(ra, dev, mode=b1_mode)
    if out_hidden is None:
        _log_b1_once(f"fb_rc_{capturing}", f"B1 {b1_mode} fallback: mega_b1_decode_step returned None (capturing={capturing})")
        return original_fn(self, input_ids, positions, forward_batch, input_embeds=input_embeds)
    _log_b1_once(
        f"active_{b1_mode}_{capturing}",
        f"B1 decode ACTIVE mode={b1_mode} capturing={capturing} swa_splits={swa_splits} tq_splits={tq_splits}",
    )
    return out_hidden


# ---------------------------------------------------------------------------
# 4. Hybrid SWA + TurboQuant Global KV pool & DSpark MTP shared lm_head hook
# ---------------------------------------------------------------------------
def _around_build_hybrid_swa_kv_pool(original_fn, self, **kwargs):
    if (
        get_trellis_ckpt_dir() is not None
        and _tq_kv_enabled()
        and not getattr(self, "is_draft_worker", False)
        and kwargs.get("hybrid_pool_class") is None
    ):
        from .tq_pool import TurboQuantSWAKVPool

        kwargs = {**kwargs, "hybrid_pool_class": TurboQuantSWAKVPool}
    return original_fn(self, **kwargs)


def _install_draft_linear(mod, *, w8: bool) -> bool:
    """Keep the BF16 forward as fallback outside the packed kernel's decode shapes."""
    w = getattr(mod, "weight", None)
    if (
        w is None
        or not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or w.ndim != 2
        or w.dtype != torch.bfloat16
        or (int(w.shape[1]) % 32) != 0
    ):
        return False
    if w8 and (
        w.shape[0] % 16
        or torch.cuda.get_device_capability(w.device)[0] < 8
        or int(w.shape[0]) <= int(os.environ.get("SGLANG_TRELLIS_DRAFT_W8_MIN_ROWS", "0"))
    ):
        return False
    if getattr(mod, "_st_w4_installed", False) or getattr(mod, "_st_w8_installed", False):
        return True
    pack = ops.draft_w8_pack_bf16_hmma if w8 else ops.draft_w4_pack_bf16_hmma
    linear = ops.draft_w8_hmma_linear if w8 else ops.draft_w4_hmma_linear
    q_words, scales = pack(w.detach())
    bias = getattr(mod, "bias", None)
    bias_bf16 = bias.detach().to(torch.bfloat16).contiguous() if (isinstance(bias, torch.Tensor) and bias.numel() > 0) else None
    rows, cols = int(w.shape[0]), int(w.shape[1])
    orig_forward = mod.forward

    max_b = 65536 if _is_hip() else (8 if w8 else 16)

    def _packed_forward(x: torch.Tensor, *args, **kwargs):
        if (
            not args
            and not kwargs
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.shape[-1] == cols
        ):
            B = int(x.numel() // cols)
            if 0 < B <= max_b:
                out = linear(q_words, scales, x, rows, cols, bias_bf16=bias_bf16)
                return out, None
        return orig_forward(x, *args, **kwargs)

    prefix = "_st_w8" if w8 else "_st_w4"
    setattr(mod, prefix + "_words", q_words)
    setattr(mod, prefix + "_scales", scales)
    setattr(mod, prefix + "_bias", bias_bf16)
    setattr(mod, prefix + "_installed", True)
    mod.forward = _packed_forward
    if _is_hip():
        # HIP W8/W4 handles arbitrary B >= 1; free the duplicate BF16 parameter to stay under 13.8 GB VRAM.
        mod.weight = nn.Parameter(
            torch.empty((0, 0), dtype=w.dtype, device=w.device),
            requires_grad=False,
        )
    return True


def _install_draft_w4_markov(markov_head) -> bool:
    """Pack `Inkling2MTPHead._fold_weight` [V, 256] and `rnn_proj` [768, 5120] into W4-g32."""
    fw = getattr(markov_head, "_fold_weight", None)
    fb = getattr(markov_head, "_fold_bias", None)
    if (
        fw is None
        or not fw.is_cuda
        or fw.ndim != 2
        or fw.dtype != torch.bfloat16
        or int(fw.shape[1]) != 256
    ):
        return False
    q_words, scales_f16 = ops.draft_w4_pack_bf16(fw.detach())
    bias_bf16 = fb.detach().to(torch.bfloat16).contiguous() if (isinstance(fb, torch.Tensor) and fb.numel() > 0) else None
    markov_head._st_w4_fold_words = q_words
    markov_head._st_w4_fold_scales = scales_f16
    markov_head._st_w4_fold_bias = bias_bf16

    rnn_proj = getattr(markov_head, "rnn_proj", None)
    rw = getattr(rnn_proj, "weight", None)
    if isinstance(rw, torch.Tensor) and rw.is_cuda and tuple(rw.shape) == (768, 5120) and rw.dtype == torch.bfloat16:
        rq, rs = ops.draft_w4_pack_bf16(rw.detach())
        rb = getattr(rnn_proj, "bias", None)
        rb_bf16 = rb.detach().to(torch.bfloat16).contiguous() if (isinstance(rb, torch.Tensor) and rb.numel() > 0) else None
        markov_head._st_w4_rnn_words = rq
        markov_head._st_w4_rnn_scales = rs
        markov_head._st_w4_rnn_bias = rb_bf16
        orig_rnn_step = markov_head._rnn_step

        def _w4_rnn_step(state, prev_tokens, hidden, f_rnn):
            if (
                state.is_cuda
                and state.dtype == torch.bfloat16
                and int(state.shape[-1]) == 256
                and int(hidden.shape[-1]) == 2304
                and int(f_rnn.shape[-1]) == 2304
            ):
                return ops.draft_rnn_step_fused_w4(
                    markov_head._st_w4_rnn_words,
                    markov_head._st_w4_rnn_scales,
                    markov_head._st_w4_rnn_bias,
                    state,
                    prev_tokens,
                    markov_head.markov_w1.weight,
                    hidden,
                    f_rnn,
                )
            return orig_rnn_step(state, prev_tokens, hidden, f_rnn)

        markov_head._rnn_step = _w4_rnn_step
        if _is_hip():
            rnn_proj.weight = nn.Parameter(
                torch.empty((0, 0), dtype=rw.dtype, device=rw.device),
                requires_grad=False,
            )

    def _w4_step_bias(prev_tokens, *, hidden_states, state):
        st, f_rnn = state
        st, latent = markov_head._rnn_step(st, prev_tokens, hidden_states, f_rnn)
        bias = ops.draft_w4_markov_k256(
            markov_head._st_w4_fold_words,
            markov_head._st_w4_fold_scales,
            latent,
            bias_bf16=markov_head._st_w4_fold_bias,
        )
        if markov_head.vocab_shard is None:
            bias = markov_head._gather_logits(bias)
        return bias, (st, f_rnn)

    markov_head.step_bias = _w4_step_bias
    markov_head.fold_gemv = lambda: None
    if _is_hip() and markov_head.vocab_shard is None:
        # Release the 102 MB BF16 fold matrix once W4 Markov owns all TP=1 paths,
        # preserving a 0-row placeholder for `.dtype` inspection.
        markov_head._fold_weight = torch.empty((0, 256), dtype=fw.dtype, device=fw.device)
        if isinstance(fb, torch.Tensor):
            markov_head._fold_bias = torch.empty((0,), dtype=fb.dtype, device=fb.device)
    return True


def _around_draft_markov_block(
    original_fn,
    *,
    markov_head,
    base_logits,
    anchor_tokens,
    draft_hidden,
    step_temperatures,
    noise,
    tp_sync,
    logits_out=None,
    greedy_draft=False,
    sharded_accept=False,
):
    """1-launch persistent W4 gamma-step greedy Markov walk (`21 -> 1 launch`)."""
    rnn_q = getattr(markov_head, "_st_w4_rnn_words", None)
    fold_q = getattr(markov_head, "_st_w4_fold_words", None)
    if (
        os.environ.get("SGLANG_TRELLIS_DRAFT_WALK_FUSED", "1") != "0"
        and greedy_draft
        and logits_out is None
        and not sharded_accept
        and rnn_q is not None
        and fold_q is not None
        and draft_hidden is not None
        and markov_head.vocab_shard is None
        and markov_head.step_logits_activation is None
        and base_logits.is_cuda
        and base_logits.dtype == torch.bfloat16
        and int(base_logits.shape[0]) == 1
        and int(base_logits.shape[1]) > 0
        and getattr(markov_head, "_get_staged_f", None) is not None
    ):
        f_rnn = markov_head._get_staged_f()
        if f_rnn is not None and f_rnn.is_cuda and int(f_rnn.shape[0]) >= 1:
            vocab_limit = int(markov_head.step_vocab_limit or base_logits.shape[-1])
            out_toks = ops.draft_markov_walk_fused_w4(
                rnn_q,
                markov_head._st_w4_rnn_scales,
                markov_head._st_w4_rnn_bias,
                markov_head.markov_w1.weight,
                fold_q,
                markov_head._st_w4_fold_scales,
                markov_head._st_w4_fold_bias,
                anchor_tokens,
                draft_hidden,
                f_rnn[:1],
                base_logits,
                vocab_limit,
            )
            _log_b1_once(
                f"draft_walk_active_{int(base_logits.shape[1])}_{torch.cuda.is_current_stream_capturing()}",
                f"DRAFT_WALK_FUSED_W4 ACTIVE gamma={int(base_logits.shape[1])} vocab={vocab_limit} capturing={torch.cuda.is_current_stream_capturing()}",
            )
            return out_toks, None
    return original_fn(
        markov_head=markov_head,
        base_logits=base_logits,
        anchor_tokens=anchor_tokens,
        draft_hidden=draft_hidden,
        step_temperatures=step_temperatures,
        noise=noise,
        tp_sync=tp_sync,
        logits_out=logits_out,
        greedy_draft=greedy_draft,
        sharded_accept=sharded_accept,
    )


def _around_draft_step(
    original_fn,
    markov_head,
    prev_tokens,
    base_logits,
    *,
    hidden_states,
    state,
    temperatures,
    noise,
    step,
    logits_out,
    sharded_accept,
    sm120_fold,
    last_step,
):
    """Fused K=256 INT4 Markov step + base_logits + argmax when greedy & no step logits needed."""
    q_words = getattr(markov_head, "_st_w4_fold_words", None)
    if (
        q_words is not None
        and logits_out is None
        and not sharded_accept
        and markov_head.vocab_shard is None
        and markov_head.step_logits_activation is None
        and base_logits.is_cuda
        and base_logits.dtype == torch.bfloat16
    ):
        st, f_rnn = state
        st, latent = markov_head._rnn_step(st, prev_tokens, hidden_states, f_rnn)
        vocab_limit = int(markov_head.step_vocab_limit or base_logits.shape[-1])
        tokens = ops.draft_w4_markov_k256_argmax(
            q_words,
            markov_head._st_w4_fold_scales,
            latent,
            base_logits,
            vocab_limit,
            bias_bf16=markov_head._st_w4_fold_bias,
        )
        return tokens, (st, f_rnn)
    return original_fn(
        markov_head,
        prev_tokens,
        base_logits,
        hidden_states=hidden_states,
        state=state,
        temperatures=temperatures,
        noise=noise,
        step=step,
        logits_out=logits_out,
        sharded_accept=sharded_accept,
        sm120_fold=sm120_fold,
        last_step=last_step,
    )


def _install_draft_add_rmsnorm(norm):
    from sglang.srt.layers.layernorm import RMSNorm, is_batch_invariant_mode_enabled

    if (type(norm) is not RMSNorm or getattr(norm, "_st_add_rmsnorm", False)
            or norm.hidden_size != 2304 or not norm.weight.is_cuda
            or torch.cuda.get_device_capability(norm.weight.device)[0] < 8
            or norm.cast_x_before_out_mul or norm.fp32_residual or norm.use_jit_rmsnorm
            or norm.variance_size_override is not None or norm.override_orig_dtype is not None
            or getattr(norm, "x_pad_to_multiple", 0)
            or (not _is_hip() and norm._forward_method == norm.forward_native)):
        return
    original = norm.forward

    def _forward(x, residual=None, *args, **kwargs):
        if (residual is not None and not args and not kwargs and norm._quant_linear is None
                and not is_batch_invariant_mode_enabled()
                and ops._try_draft_add_rmsnorm(x, residual, norm.weight, norm.variance_epsilon)):
            return x, residual
        return original(x, residual, *args, **kwargs)

    norm.forward = _forward
    norm._st_add_rmsnorm = True


def _around_mtp_attach_shared_modules(original_fn, self, *, embed_tokens, lm_head):
    from .modules import B5CLMHeadQuantMethod

    # W8 takes precedence over legacy DRAFT_W4, independently of Markov/LM.
    w8 = os.environ.get("SGLANG_TRELLIS_DRAFT_LINEARS_W8", "1") == "1"
    quantize_linears = w8 or os.environ.get(
        "SGLANG_TRELLIS_DRAFT_LINEARS_W4", os.environ.get("SGLANG_TRELLIS_DRAFT_W4", "0")
    ) == "1"
    quantize_markov = os.environ.get("SGLANG_TRELLIS_DRAFT_MARKOV_W4", "1") != "0"
    lm_bits = int(os.environ.get("SGLANG_TRELLIS_DRAFT_LMHEAD_BITS", "0"))
    qm = getattr(lm_head, "quant_method", None)
    if not isinstance(qm, B5CLMHeadQuantMethod):
        ret = original_fn(self, embed_tokens=embed_tokens, lm_head=lm_head)
    else:
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        qm.fold_markov_head(self.markov_head, self.logits_mup_width_multiplier)
        if _is_hip():
            from sglang.srt.models import inkling2_mtp_hip
            inkling2_mtp_hip.attach_zero_state(self.markov_head, self.markov_head._fold_weight)
        def _refresh(_w, mult):
            qm.fold_markov_head(self.markov_head, mult)
            if _is_hip():
                from sglang.srt.models import inkling2_mtp_hip
                inkling2_mtp_hip.attach_zero_state(self.markov_head, self.markov_head._fold_weight)
            if quantize_markov:
                _install_draft_w4_markov(self.markov_head)
        self.markov_head.refresh_fold = _refresh
        self.markov_head._gather_logits = self._gather_logits
        self.markov_head._get_staged_f = lambda: self._f_rnn_rows
        ret = None

    if os.environ.get("SGLANG_TRELLIS_DRAFT_ADD_RMSNORM", "1") == "1":
        # DFlash starts with residual=None and closes the chain at self.norm.
        for i, layer in enumerate(self.layers):
            if i:
                _install_draft_add_rmsnorm(layer.input_layernorm)
            _install_draft_add_rmsnorm(layer.post_attention_layernorm)
        _install_draft_add_rmsnorm(self.norm)

    n_lin = 0
    if quantize_linears:
        for layer in getattr(self, "layers", ()):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                for attr in ("qkv_proj", "kv_proj_ctx", "o_proj"):
                    if _install_draft_linear(getattr(attn, attr, None), w8=w8):
                        n_lin += 1
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                for attr in ("gate_up_proj", "down_proj"):
                    if _install_draft_linear(getattr(mlp, attr, None), w8=w8):
                        n_lin += 1
    if quantize_linears or quantize_markov or lm_bits:
        ok_m = quantize_markov and _install_draft_w4_markov(self.markov_head)
        ok_lm = False
        if (
            lm_bits in (3, 4)
            and isinstance(qm, B5CLMHeadQuantMethod)
            and self.markov_head.vocab_shard is None
            and qm.words is not None
            and qm.scales is not None
            and int(qm.cols) == 2304
        ):
            mult = float(self.logits_mup_width_multiplier) if self.logits_mup_width_multiplier else 1.0
            lm_w, lm_s = ops.draft_pack_from_b5c_hmma(
                qm.words, qm.scales, int(qm.rows), int(qm.cols),
                is_w3=(lm_bits == 3), clip_ratio=0.85, scale_mul=(1.0 / mult),
            )
            self._st_draft_lm_words = lm_w
            self._st_draft_lm_scales = lm_s
            self._st_draft_lm_rows = int(qm.rows)
            self._st_draft_lm_bits = lm_bits
            orig_cbl = self.compute_base_logits

            def _fast_compute_base_logits(hidden: torch.Tensor):
                if hidden.is_cuda and hidden.dtype == torch.bfloat16 and int(hidden.shape[-1]) == 2304:
                    B_h = int(hidden.numel() // 2304)
                    if 0 < B_h <= 16:
                        if lm_bits == 3:
                            logits = ops.draft_w3_lmhead_k2304(lm_w, lm_s, hidden, int(qm.rows))
                        else:
                            logits = ops.draft_w4_hmma_linear(lm_w, lm_s, hidden, int(qm.rows), 2304)
                        _log_b1_once(
                            f"draft_lmhead_w{lm_bits}_{B_h}_{torch.cuda.is_current_stream_capturing()}",
                            f"DRAFT_LMHEAD_W{lm_bits} ACTIVE B={B_h} capturing={torch.cuda.is_current_stream_capturing()}",
                        )
                        return self._gather_logits(logits), None
                return orig_cbl(hidden)

            self.compute_base_logits = _fast_compute_base_logits
            ok_lm = True
        elif (
            lm_bits == 0
            and quantize_markov
            and isinstance(qm, B5CLMHeadQuantMethod)
            and self.markov_head.vocab_shard is None
            and qm.words is not None
            and qm.scales is not None
            and int(qm.cols) == 2304
        ):
            mult = float(self.logits_mup_width_multiplier) if self.logits_mup_width_multiplier else 1.0
            inv_mult = 1.0 / mult
            orig_cbl = self.compute_base_logits

            def _fast_b5c_bf16_base_logits(hidden: torch.Tensor):
                if hidden.is_cuda and hidden.dtype == torch.bfloat16 and int(hidden.shape[-1]) == 2304:
                    B_h = int(hidden.numel() // 2304)
                    if 0 < B_h <= 16:
                        h_in = hidden if inv_mult == 1.0 else (hidden * inv_mult).to(torch.bfloat16)
                        logits = ops.b5c_linear(
                            qm.words, qm.scales, h_in, int(qm.rows), out_dtype=torch.bfloat16, softcap=0.0
                        )
                        return self._gather_logits(logits), None
                return orig_cbl(hidden)

            self.compute_base_logits = _fast_b5c_bf16_base_logits
            ok_lm = True
        _log_b1_once(
            "draft_mtp_quant_summary",
            f"draft MTP: linears_w{8 if w8 else 4}={n_lin}, markov_w4={ok_m}, lmhead_w{lm_bits}={ok_lm}",
        )
    if _is_hip():
        torch.cuda.empty_cache()
    return ret


def _around_get_logits(
    original_fn,
    self,
    hidden_states,
    lm_head,
    logits_metadata,
    embedding_bias=None,
    use_logits_buffer=True,
):
    from .modules import B5CLMHeadQuantMethod

    qm = getattr(lm_head, "quant_method", None)
    if (
        get_trellis_ckpt_dir() is not None
        and isinstance(qm, B5CLMHeadQuantMethod)
        and qm.words is not None
        and embedding_bias is None
        and not self.do_tensor_parallel_all_gather
        and not self.do_tensor_parallel_all_gather_dp_attn
        and not self._is_lm_head_vp(lm_head)
        and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
        and (self.logit_scale is None or self.logit_scale == 1.0)
        and not (
            self.verify_lm_head is not None
            and logits_metadata.forward_mode.is_target_verify()
        )
        and hidden_states.is_cuda
        and hidden_states.ndim == 2
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.shape[0] > 0
        and qm.rows == int(self.vocab_size)
    ):
        softcap = float(self.shard_softcap or self.final_logit_softcapping or 0.0)
        vocab_mask_from = int(self.config.vocab_size)
        keeps_lm_head_dtype = bool(
            logits_metadata.logits_in_lm_head_dtype and not self.final_logit_softcapping
        )
        out_dtype = qm.out_dtype if keeps_lm_head_dtype else torch.float32
        logits_buffer = logits_metadata.next_token_logits_buffer if use_logits_buffer else None
        out_buf = (
            logits_buffer
            if (
                logits_buffer is not None
                and not keeps_lm_head_dtype
                and tuple(logits_buffer.shape) == (int(hidden_states.shape[0]), int(self.vocab_size))
                and logits_buffer.dtype == torch.float32
                and logits_buffer.is_contiguous()
            )
            else None
        )
        return qm.apply_fused(
            lm_head,
            hidden_states,
            softcap=softcap,
            vocab_mask_from=vocab_mask_from,
            out=out_buf,
            out_dtype=out_dtype,
        )
    return original_fn(
        self,
        hidden_states,
        lm_head,
        logits_metadata,
        embedding_bias=embedding_bias,
        use_logits_buffer=use_logits_buffer,
    )


def _around_compact_walk_prepare(original_fn, self, *, bs, sampling_info):
    if (
        bs == 1
        and getattr(self, "_st_compact_requires_greedy", False)
        and not sampling_info.facts.all_greedy
    ):
        raise ValueError(
            "Sampled request on a greedy-only compact graph; restart "
            "without SGLANG_TRELLIS_COMPACT_GREEDY_ONLY"
        )
    return original_fn(self, bs=bs, sampling_info=sampling_info)


def _around_compact_walk_call(original_fn, self, hidden_states, input_ids, req_pool_indices):
    def fallback():
        return original_fn(self, hidden_states, input_ids, req_pool_indices)

    est = self.acceptance_estimator
    head = self.markov_head
    g = self.gamma
    if not (
        est is not None
        and est.num_positions == g
        and g > 0
        and hidden_states.shape[0] == self.query_token_num
        and (self.greedy_draft or os.environ.get("SGLANG_TRELLIS_COMPACT_GREEDY_ONLY") == "1")
        and os.environ.get("SGLANG_TRELLIS_DRAFT_WALK_FUSED", "1") != "0"
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.shape[-1] == 2304
        and not self.sharded_accept
        and self._markov_walker is None
        and head.vocab_shard is None
        and head.step_logits_activation is None
        and getattr(head, "_st_w4_rnn_words", None) is not None
        and getattr(head, "_st_w4_fold_words", None) is not None
        and getattr(head, "_get_staged_f", None) is not None
    ):
        return fallback()

    from contextlib import nullcontext
    from sglang.srt.speculative.dspark_components import dspark_draft_sampler as ds

    f_rnn = head._get_staged_f()
    if (
        f_rnn is None
        or not f_rnn.is_cuda
        or f_rnn.shape[0] < 1
        or f_rnn.shape[-1] != 2304
        or self._tp_sync.enabled(ds.SpecTpSyncSite.DSPARK_DRAFT)
    ):
        return fallback()
    if self.sample_from_anchor:
        model_hidden = hidden_states
        sample_hidden = hidden_states.view(1, g, -1)
    else:
        model_hidden, sample_hidden = ds.select_draft_hidden_without_anchor(
            hidden_states, bs=1, gamma=g
        )
    layout = self._base_logits_layout
    with (nullcontext() if layout is None else ds.draft_tp_context(layout)):
        base, _ = self.model.compute_base_logits(model_hidden)
    if not base.is_cuda or base.dtype != torch.bfloat16:
        return fallback()
    base = base.view(1, g, -1)
    if not self.greedy_draft:
        self._step_logits(base)
        self._st_compact_requires_greedy = True
    ds.resolve_draft_params_by_slot(
        self.sampling_params_table,
        req_pool_indices[:1],
        force_greedy=self._force_greedy.flag,
        out=self.params,
    )
    vocab_limit = int(head.step_vocab_limit or base.shape[-1])
    ops.draft_markov_walk_fused_w4(
        head._st_w4_rnn_words,
        head._st_w4_rnn_scales,
        head._st_w4_rnn_bias,
        head.markov_w1.weight,
        head._st_w4_fold_words,
        head._st_w4_fold_scales,
        head._st_w4_fold_bias,
        input_ids.view(1, self.query_token_num)[:, 0],
        sample_hidden,
        f_rnn[:1],
        base,
        vocab_limit,
        out_tokens=self.out[:g].view(1, g),
        out_verify_ids=None if self.verify_ids is None else self.verify_ids[:1],
        out_log_odds=self.acceptance_features_out[:1],
        est_slope=est.slope,
        est_intercepts=est.intercepts,
        out_predictions=self.confidence_out[:1],
        step_softcap=float(head.step_softcap or 0.0),
    )
    _log_b1_once(
        f"draft_compact_walk_active_{g}_{torch.cuda.is_current_stream_capturing()}",
        f"DRAFT_WALK_COMPACT_FUSED_W4 ACTIVE gamma={g} vocab={vocab_limit} softcap={head.step_softcap} capturing={torch.cuda.is_current_stream_capturing()}",
    )


class _VerifyCtrlModule:
    """Leave both JIT preparation kernels and their scratch allocations alone."""

    def __init__(self, module, mode):
        self._module = module
        self._mode = mode

    def __getattr__(self, name):
        return getattr(self._module, name)

    def ctrl_bottleneck_rmsnorm(self, *args, **kwargs):
        if not kwargs and len(args) == 11 and ops.try_verify_ctrl_bottleneck(*args, mode=self._mode):
            return
        return self._module.ctrl_bottleneck_rmsnorm(*args, **kwargs)


def _ctrl_fused_mode() -> int:
    # 1: cooperative. 2/3: PDL with 16/32 down tiles per stream.
    default = "2" if os.environ.get("SGLANG_TRELLIS_CTRL_PDL_FUSED") == "1" else "0"
    mode = os.environ.get("SGLANG_TRELLIS_CTRL_FUSED", default)
    return int(mode) if mode in ("1", "2", "3") else 0


def install_inkling2_trellis_hooks() -> None:
    """Register all Inkling-2 Trellis hooks with SGLang's `HookRegistry` (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    if _is_hip():
        HookRegistry.register(
            "sglang.srt.arg_groups.model_overrides.inkling_hip.validate",
            _around_inkling_hip_validate,
            HookType.AROUND,
        )
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if (torch_lib / "libamdhip64.so").exists():
            def _around_jit_base_link_flags(original_fn, *, with_device: bool):
                flags = list(original_fn(with_device=with_device))
                if with_device and "-lamdhip64" in flags:
                    return [f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}"] + [
                        f for f in flags if not f.endswith("/rocm/lib")
                    ]
                return flags
            HookRegistry.register(
                "sglang.kernels.jit.utils.compile.toolchain.base_link_flags",
                _around_jit_base_link_flags,
                HookType.AROUND,
            )
        try:
            import triton
            _tver = tuple(int(p) for p in triton.__version__.split(".")[:2])
        except Exception:
            _tver = (99, 0)
        if _tver < (3, 6):
            def _disable_small_copy_triton(original_fn, *args, **kwargs):
                return False
            HookRegistry.register(
                "sglang.kernels.ops.memory.small_copy.try_small_copy",
                _disable_small_copy_triton,
                HookType.AROUND,
            )
        def _around_hip_rotary_forward_cuda(
            original_fn, self, positions, query, key, offsets=None, fused_set_kv_buffer_arg=None
        ):
            if fused_set_kv_buffer_arg is not None:
                return original_fn(self, positions, query, key, offsets, fused_set_kv_buffer_arg)
            if self.cos_sin_cache.device != query.device:
                self.cos_sin_cache = self.cos_sin_cache.to(query.device)
            return self.forward_native(positions, query, key, offsets, fused_set_kv_buffer_arg)
        HookRegistry.register(
            "sglang.srt.layers.rotary_embedding.base.RotaryEmbedding.forward_cuda",
            _around_hip_rotary_forward_cuda,
            HookType.AROUND,
        )
        def _after_hip_capture_cuda_graphs(result, *args, **kwargs):
            torch.cuda.empty_cache()
            return result
        HookRegistry.register(
            "sglang.srt.model_executor.model_runner_components.cuda_graph_setup.capture_cuda_graphs",
            _after_hip_capture_cuda_graphs,
            HookType.AFTER,
        )
        HookRegistry.register(
            "sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2.init_cuda_graphs",
            _after_hip_capture_cuda_graphs,
            HookType.AFTER,
        )

    ctrl_mode = 0 if _is_hip() else _ctrl_fused_mode()
    if ctrl_mode and get_trellis_ckpt_dir():
        def _around_verify_ctrl_module(original_fn):
            return _VerifyCtrlModule(original_fn(), ctrl_mode)

        HookRegistry.register(
            "sglang.kernels.ops.layernorm.inkling2_norm_ctrl_sm120._module",
            _around_verify_ctrl_module,
            HookType.AROUND,
        )

    sampler_cls = "sglang.srt.speculative.dspark_components.dspark_draft_sampler.DsparkDraftSampler"
    HookRegistry.register(f"{sampler_cls}.prepare_step", _around_compact_walk_prepare, HookType.AROUND)
    HookRegistry.register(f"{sampler_cls}.__call__", _around_compact_walk_call, HookType.AROUND)

    HookRegistry.register(
        "sglang.srt.models.inkling_common.inkling2_moe.Inkling2MoE.__init__",
        _around_moe_init,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.inkling_common.inkling2_attn.Inkling2Attention.__init__",
        _after_attn_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.models.inkling2.Inkling2CausalLLM.__init__",
        _after_llm_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.models.inkling2.Inkling2ForConditionalGeneration.load_weights",
        _around_load_weights,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.inkling_common.inkling2_attn.Inkling2Attention._project_sources",
        _around_project_sources,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.inkling_common.inkling2_attn.Inkling2Attention._forward",
        _around_attn_forward,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_hybrid_swa_kv_pool",
        _around_build_hybrid_swa_kv_pool,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.inkling2_mtp.Inkling2ForConditionalGenerationMTP.attach_shared_modules",
        _around_mtp_attach_shared_modules,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dspark_components.dspark_draft._draft_step",
        _around_draft_step,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dspark_components.dspark_draft.draft_markov_block",
        _around_draft_markov_block,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dspark_components.dspark_draft_sampler.draft_markov_block",
        _around_draft_markov_block,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.inkling_common.inkling2_moe.Inkling2Gate.forward",
        _around_gate_forward,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.inkling2.Inkling2DecoderLayer._forward",
        _around_layer_forward,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.inkling2.Inkling2LogitsProcessor._get_logits",
        _around_get_logits,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.inkling2.Inkling2CausalLLM.forward",
        _around_model_forward,
        HookType.AROUND,
    )
