# SPDX-License-Identifier: FSL-1.1-ALv2
"""Thin SGLang module adapters wrapping standalone `sglang_trellis.ops` kernels.

All kernel/packing math lives in `csrc/` and `sglang_trellis/{ops,loader}.py`.
This file only bridges SGLang's Inkling-2 module interfaces (`kvqr`, `wo_ud`,
`lm_head.quant_method`, `Inkling2MoE.experts`).
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.models.inkling_common.inkling2_moe import RoutedOutput

from .. import ops
from ..loader import PackedB5C, PackedTrellisLayer


class B5CLinear(nn.Module):
    """Drop-in replacement for SGLang `RowParallelLinear` (`wo_ud`) backed by packed b5c."""

    def __init__(self, cols: int, rows: int, *, out_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.cols = int(cols)
        self.rows = int(rows)
        self.out_dtype = out_dtype
        self.layout: str = "rg16"
        self.l2_pin: bool = False
        self._pending_sconv4: Optional[tuple | ops.Sconv4VerifyArgs] = None
        self._sconv4_done: bool = False
        self.register_buffer("words", None, persistent=False)
        self.register_buffer("scales", None, persistent=False)

    def load_packed(self, packed: PackedB5C, *, l2_pin: bool = False) -> None:
        self.l2_pin = bool(l2_pin)
        self.layout = packed.layout
        if packed.rows != self.rows or packed.cols != self.cols:
            raise ValueError(
                f"B5CLinear shape mismatch: expected ({self.rows}, {self.cols}), "
                f"got ({packed.rows}, {packed.cols})"
            )
        if self.words is not None and self.words.shape == packed.words.shape and self.words.device == packed.words.device:
            self.words.copy_(packed.words)
            self.scales.copy_(packed.scales)
        else:
            self.words = packed.words
            self.scales = packed.scales

    def forward(
        self,
        x: torch.Tensor,
        output_tensor: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, None]:
        pending = self._pending_sconv4
        if pending is not None and output_tensor is None and self.out_dtype == torch.bfloat16 and self.layout in ("rg8", "rg16"):
            if isinstance(pending, ops.Sconv4VerifyArgs):
                self._pending_sconv4 = None
                if (self.rows == 2304 and self.cols == 3072 and x.dtype == torch.bfloat16
                        and x.ndim == 2 and x.shape[1] == self.cols and x.is_contiguous()):
                    out = ops.b5c_wo_verify_sconv4(
                        self.words, self.scales, x, pending, rg8=self.layout == "rg8", l2_pin=self.l2_pin,
                    )
                    self._sconv4_done = True
                    return out, None
                return self.forward(x)
            sconv_w, cache, indices, mask, track_mask, track_indices, scale = pending
            self._pending_sconv4 = None
            n_tok = int(x.numel() // self.cols) if self.cols > 0 else 0
            if self.layout == "rg16" and n_tok > 16:
                pass  # rg16 fused sconv4 decode supports B <= 16; fall through to mpar b5c + sconv.
            else:
                fn = ops.b5c_linear_rg16_sconv4_decode if self.layout == "rg16" else ops.b5c_linear_rg8_sconv4_decode
                out = fn(
                    self.words,
                    self.scales,
                    x,
                    self.rows,
                    sconv_weight=sconv_w,
                    sconv_cache=cache,
                    indices=indices,
                    mask=mask,
                    track_mask=track_mask,
                    track_indices=track_indices,
                    sconv_scale=scale,
                    l2_pin=self.l2_pin,
                )
                self._sconv4_done = True
                return out, None
        self._sconv4_done = False
        if self.layout == "rg8":
            out = ops.b5c_linear_rg8(
                self.words,
                self.scales,
                x,
                self.rows,
                out=output_tensor,
                out_dtype=self.out_dtype,
                l2_pin=self.l2_pin,
            )
        else:
            out = ops.b5c_linear(
                self.words,
                self.scales,
                x,
                self.rows,
                out=output_tensor,
                out_dtype=self.out_dtype,
                l2_pin=self.l2_pin,
            )
        return out, None


class B5CKVQRLinear(nn.Module):
    """Drop-in replacement for `Inkling2Attention.kvqr` (b5c `[k,v,q,r,gate]` + exact BF16 `sink`)."""

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        *,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if len(output_sizes) < 6:
            raise ValueError(f"Expected 6 KVQR output slices [k,v,q,r,gate,sink], got {output_sizes}")
        self.input_size = int(input_size)
        self.output_sizes = list(output_sizes)
        self.k_rows = int(output_sizes[0])
        self.v_rows = int(output_sizes[1])
        self.b5c_rows = sum(int(s) for s in output_sizes[:5])
        self.sink_rows = int(output_sizes[5])
        if self.k_rows % 16 != 0 or self.v_rows % 16 != 0 or self.b5c_rows % 16 != 0:
            raise ValueError(f"KVQR b5c row slices must be multiples of 16: {output_sizes[:5]}")
        self.k_rg16 = self.k_rows // 16
        self.v_rg16 = self.v_rows // 16
        self.b5c_rg16 = self.b5c_rows // 16
        self.l2_pin: bool = False
        self.bias = None
        self.register_buffer("words", None, persistent=False)
        self.register_buffer("scales", None, persistent=False)
        self.sink_weight = nn.Parameter(
            torch.empty((self.sink_rows, self.input_size), dtype=dtype, device=device),
            requires_grad=False,
        )

    def load_packed(self, packed: PackedB5C, *, l2_pin: bool = False) -> None:
        self.l2_pin = bool(l2_pin)
        self.layout = packed.layout
        if packed.rows != self.b5c_rows or packed.cols != self.input_size:
            raise ValueError(
                f"B5CKVQRLinear shape mismatch: expected ({self.b5c_rows}, {self.input_size}), "
                f"got ({packed.rows}, {packed.cols})"
            )
        if self.words is not None and self.words.shape == packed.words.shape and self.words.device == packed.words.device:
            self.words.copy_(packed.words)
            self.scales.copy_(packed.scales)
        else:
            self.words = packed.words
            self.scales = packed.scales

    def forward_3src(
        self,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        x_q: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return ops.b5c_kvqr_3src(
            self.words,
            self.scales,
            self.sink_weight,
            x_k,
            x_v,
            x_q,
            k_rg16=self.k_rg16,
            v_rg16=self.v_rg16,
            b5c_rg16=self.b5c_rg16,
            out=out,
            l2_pin=self.l2_pin,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.forward_3src(x, x, x), None


class B5CLMHeadQuantMethod(QuantizeMethodBase):
    """SGLang `lm_head.quant_method` executing exact-FP32 packed b5c unembed logits."""

    def __init__(self, *, out_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.out_dtype = out_dtype
        self.words: Optional[torch.Tensor] = None
        self.scales: Optional[torch.Tensor] = None
        self.rows: int = 0
        self.cols: int = 0

    def create_weights(self, layer: nn.Module, *weight_args, **extra_weight_attrs) -> None:
        return None

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        # Packed b5c words/scales are already swizzled on GPU inside `_around_load_weights`.
        return None

    def restore_weights_before_loading(self, layer: nn.Module) -> None:
        return None

    def load_packed(self, packed: PackedB5C) -> None:
        self.rows = packed.rows
        self.cols = packed.cols
        if self.words is not None and self.words.shape == packed.words.shape and self.words.device == packed.words.device:
            self.words.copy_(packed.words)
            self.scales.copy_(packed.scales)
        else:
            self.words = packed.words
            self.scales = packed.scales

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Inkling2LogitsProcessor._compute_lm_head applies shard_softcap right after apply(),
        # and DSpark compute_base_logits expects un-softcapped logits -> keep softcap=0.0 here.
        logits = ops.b5c_linear(
            self.words,
            self.scales,
            x,
            self.rows,
            out_dtype=self.out_dtype,
            softcap=0.0,
        )
        if bias is not None:
            logits = logits + bias
        return logits

    def apply_fused(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        *,
        softcap: float = 0.0,
        vocab_mask_from: int = 0,
        out: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """1-Launch fused `lm_head + softcap + vocab_mask` directly into `out`."""
        return ops.b5c_linear(
            self.words,
            self.scales,
            x,
            self.rows,
            out=out,
            out_dtype=out_dtype or self.out_dtype,
            softcap=float(softcap),
            vocab_mask_from=int(vocab_mask_from),
        )

    @torch.no_grad()
    def fold_markov_head(self, markov_head: nn.Module, multiplier: float) -> None:
        """Compute DSpark Markov head folded weights directly via b5c without materializing BF16 lm_head."""
        proj = markov_head.hidden_out.weight  # [hidden_size, markov_rank]
        bias = markov_head.hidden_out.bias    # [hidden_size]
        device = self.words.device
        # Combine [markov_rank + 1, hidden_size] into one batched b5c_linear call.
        rhs = torch.cat([proj.T, bias.unsqueeze(0)], dim=0).to(device=device, dtype=torch.bfloat16).contiguous()
        out_f32 = ops.b5c_linear(
            self.words,
            self.scales,
            rhs,
            self.rows,
            out_dtype=torch.float32,
            softcap=0.0,
        )  # [markov_rank + 1, vocab]
        if multiplier:
            out_f32.div_(float(multiplier))
        fold_w = out_f32[:-1].T.to(dtype=proj.dtype).contiguous()
        fold_b = out_f32[-1].to(dtype=proj.dtype).contiguous()
        if markov_head._fold_weight is not None and markov_head._fold_weight.shape == fold_w.shape:
            markov_head._fold_weight.copy_(fold_w)
            markov_head._fold_bias.copy_(fold_b)
        else:
            markov_head._fold_weight = fold_w
            markov_head._fold_bias = fold_b


class Inkling2TrellisExperts(nn.Module):
    """Drop-in replacement for `Inkling2Experts` backed by packed mixed-bit Trellis CUDA ops.

    All expert execution funnels through one boundary (`ops.trellis_moe_forward`) so any
    new exact algebraic/dual-domain MoE kernel swaps in cleanly without touching SGLang wiring.
    """

    def __init__(self, config, layer_id: int) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.num_global_experts = int(config.n_routed_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.route_scale = float(config.route_scale)
        self.gate_cap = float(config.mlp_gate_softcap)
        self.up_cap = float(config.mlp_up_softcap)
        self.ep_size = 1
        self.tp_size = 1
        self.hip = False
        self.native_sm120 = False
        self.use_marlin = False
        self.mega = None
        self.output_sizes = {
            "w13": 2 * int(config.intermediate_size),
            "w2": int(config.hidden_size),
        }
        self._backing_tensors: list[torch.Tensor] = []
        self.register_buffer("gu_metas", None, persistent=False)
        self.register_buffer("dn_metas", None, persistent=False)
        self._tables_f32: Optional[tuple[torch.Tensor, ...]] = None
        self._h4_tables: Optional[torch.Tensor] = None

    def load_layer(
        self,
        packed: PackedTrellisLayer,
        tables_f32: tuple[torch.Tensor, ...],
        h4_tables: Optional[torch.Tensor] = None,
    ) -> None:
        self._backing_tensors = packed.backing_tensors
        self.gu_metas = packed.gu_metas
        self.dn_metas = packed.dn_metas
        self._tables_f32 = tables_f32
        self._h4_tables = h4_tables

    def uses_hip_path(self) -> bool:
        return False

    def mega_local_input_rows(self, tokens: int):
        return None

    def swizzle_nvfp4_scales(self) -> None:
        return None

    def prepare_mxfp8_cutlass_scales(self) -> None:
        return None

    def prepare_mega_moe(self) -> None:
        return None

    def prepare_routed_exchange(self) -> None:
        return None

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        combine: bool = True,
    ):
        if x.shape[0] == 0:
            return x
        tbl2, tbl3, tbl4, tbl5 = self._tables_f32
        result = ops.trellis_moe_forward(
            self.gu_metas,
            self.dn_metas,
            tbl2,
            tbl3,
            tbl4,
            tbl5,
            x,
            ids,
            weights,
            h4_tables=self._h4_tables,
            gate_cap=self.gate_cap,
            up_cap=self.up_cap,
            combine=combine,
        )
        if not combine:
            # Result is [B * top_k, 2304] BF16 already in token-major [tok*top_k + k] order,
            # so identity src2dst feeds SGLang's fused CUDA routed_sconv_epilogue directly.
            src2dst = ops.get_scratch(x.device).ensure_identity(x.shape[0] * self.top_k)
            return RoutedOutput(result, src2dst, self.top_k)
        return result

    def forward_verify_fused_sconv4(
        self, x, weights, ids, sconv, attention, partial, out, *, plan_ready=False,
    ):
        return ops.trellis_moe_verify_fused_sconv4(
            self.gu_metas, self.dn_metas, self._h4_tables, x, ids, weights,
            sconv, attention, partial, out, self.gate_cap, self.up_cap, plan_ready=plan_ready,
        )

    def forward_decode_fused_sconv4(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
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
    ) -> torch.Tensor:
        tbl2, tbl3, tbl4, tbl5 = self._tables_f32
        h4 = self._h4_tables
        if h4 is None:
            h4 = ops._get_or_build_h4_tables(tbl2, tbl3, tbl4, tbl5)
            self._h4_tables = h4
        return ops.trellis_moe_decode_fused_sconv4(
            self.gu_metas,
            self.dn_metas,
            h4,
            tbl2,
            tbl3,
            tbl4,
            tbl5,
            x,
            ids,
            weights,
            sconv_weight=sconv_weight,
            sconv_cache=sconv_cache,
            indices=indices,
            mask=mask,
            track_mask=track_mask,
            track_indices=track_indices,
            sconv_scale=sconv_scale,
            attention=attention,
            partial=partial,
            gate_cap=self.gate_cap,
            up_cap=self.up_cap,
        )
