# sglang-trellis

Out-of-tree **SGLang plugin** and native GPU kernels for **MasterQuant Box-12** mixed-bit `2–5 bpw` 8-state Ungerboeck Trellis MoE, `5-bit b5c` dense/unembed projections, and `glob8_k4_v3_pk8` TurboQuant global KV (`3.88x` smaller global KV cache) for [`Synkling-2-Mini`](https://huggingface.co/JohnVaught/Synkling-2-Mini) (`thinkingmachines/Inkling-2-Mini`, `9.45 GB` packed weights).

Stays 100% inert unless `SGLANG_TRELLIS_CKPT_DIR` is set in the environment, so non-Trellis SGLang workloads see zero overhead.

## Backends Included

- **NVIDIA CUDA (`csrc/` — Blackwell `sm_120` / Ampere+):** `54/54` compiled kernels with `STACK:0` / `LOCAL:0` (zero spills), supporting bare decode, DSpark speculative decoding (`gamma=7, V=8`), fused sliding-window / TurboQuant global KV attention, and high-batch `mxfp8` / BF16 serving.
- **AMD ROCm HIP (`csrc_hip/` — RDNA 4 `gfx1200`, Wave32):** `85/85` ELF kernels with `0` scratch / `0` VGPR spills, zero-copy pinned-host BF16 embeddings (`-922 MB` VRAM), 1-launch fused `WindowRail` SWA, 8-rg/CTA Wave32 WMMA Trellis MoE, and fused W4 Markov draft walk — running `Synkling-2-Mini` cleanly inside `<= 13.8 GB` VRAM on a `16 GB` RX 9060 XT with zero upstream SGLang modifications.

*(For zero-SGLang standalone serving on T4, L4, A100, and 6–8 GB UVA-offload GPUs, see the Apache-2.0 standalone runtime bundled under `third_party/sglang_trellis_runtime/` in [`superninjv/halo`](https://github.com/superninjv/halo/tree/ft-inkling).)*

## Verified Serving Benchmarks (`Synkling-2-Mini`, `9.45 GB`)

### NVIDIA RTX PRO 6000 Blackwell (`96 GB`, `sm_120`, CUDA 13.2, SGLang `f157ba0e` + `patches/sglang_serving_opt.patch`)

| Mode | Workload | Throughput | Notes |
|---|---|---:|---|
| `bs=1` DSpark (`gamma=7, V=8`) | `code-512` E2E | **`528.3 tok/s`** | `0.969s`, `accept=5.172`, zero env overrides |
| `bs=1` DSpark (`gamma=7, V=8`) | `math-512` E2E | **`335.9 tok/s`** | `9.02 ms/step`, `accept=3.030`, zero env overrides |
| Multi-stream DSpark `mxfp8` (`page_size=128`) | `bs=128` / `bs=256` / **`bs=384`** | **`3,687.1` / `4,550.9` / `4,719.9 tok/s`** | `accept=4.94`, `31.8 GB` VRAM free; `6,700–7,650 tok/s` steady full-batch decode |
| Multi-stream DSpark BF16 (`page_size=1`) | `bs=128` / `bs=256` | **`3,551.7` / `4,270.3 tok/s`** | `accept=4.97` |

### AMD Radeon RX 9060 XT (`16 GB` GDDR6, `gfx1200`, ROCm 6.4, upstream SGLang `ddaf816108`, `<= 13.8 GB` VRAM)

| Mode | Workload | Throughput | Peak VRAM |
|---|---|---:|---:|
| Bare (`bs=1`, 4096 ctx) | `code-512` / `math-512` | **`64.6` / `62.7 tok/s`** | `12.87 GB` |
| DSpark `gamma=7` (`bs=1`) | `codegen-256` / `math-512` | **`101.8` / `91.8 tok/s`** (`110.5 tok/s` `dspark_ms bs=1`) | `13.53 GB` |
| Multi-stream DSpark (`bs=2`) | `gamma=7` | **`154.4 tok/s`** (`77.2 tok/s/stream`, `accept=5.739`) | `13.63 GB` |
| Multi-stream Bare (`bs=8`) | `FUSED_SWA_DECODE` | **`236.0 tok/s`** (`29.5 tok/s/stream`) | `13.47 GB` |

## Installation & Quickstart

```bash
# 1. Install plugin into your SGLang Python environment (registers `sglang.srt.plugins` entry point)
pip install --no-deps --no-build-isolation -e .

# Optional (NVIDIA CUDA serving optimizations on SGLang f157ba0e):
# git -C /path/to/sglang apply /path/to/sglang-trellis/patches/sglang_serving_opt.patch

# 2. Launch SGLang pointing at the base model metadata + Synkling-2-Mini packed checkpoint
export SGLANG_TRELLIS_CKPT_DIR=/path/to/Synkling-2-Mini
export SGLANG_TRELLIS_TQ_SIGNS=/path/to/Synkling-2-Mini/turboquant_kv_signs_20261201.safetensors

python -m sglang.launch_server \
  --model-path thinkingmachines/Inkling-2-Mini \
  --host 0.0.0.0 --port 30000
```

Kernels auto-compile on first load into `.build/` (override with `SGLANG_TRELLIS_BUILD_DIR`, `SGLANG_TRELLIS_CUDA_ARCH`, or `SGLANG_TRELLIS_HIP_ARCH`).

### Key Environment Variables

- `SGLANG_TRELLIS_CKPT_DIR` — required to activate the plugin; directory containing packed Box-12 `.safetensors` shards.
- `SGLANG_TRELLIS_TQ_SIGNS` — path to `turboquant_kv_signs_20261201.safetensors`.
- `SGLANG_TRELLIS_DISABLE_TQ_KV=1` — disable TurboQuant global KV compression (falls back to BF16 global KV).
- `SGLANG_TRELLIS_UVA_EXPERT_BUDGET_MB` — optional VRAM expert budget for zero-copy UVA offload on small-VRAM NVIDIA GPUs.
- `SGLANG_TRELLIS_HIP_PINNED_EMBED=1` — (ROCm default on) keeps BF16 `embed_tokens` in pinned host RAM to save `922 MB` VRAM.

## Related Links

- Model checkpoint: [`JohnVaught/Synkling-2-Mini`](https://huggingface.co/JohnVaught/Synkling-2-Mini)
- Technical report & interactive charts: [`JohnVaught/Synkling-2-Mini-Report`](https://huggingface.co/spaces/JohnVaught/Synkling-2-Mini-Report)
- Public RLVR dataset & expert atlas: [`JohnVaught/Synkling-2-Mini-Public-RLVR`](https://huggingface.co/datasets/JohnVaught/Synkling-2-Mini-Public-RLVR)
- C++20 `sm_100a` QAH healing engine: [`Synoros-io/sm100-trellis-heal`](https://github.com/Synoros-io/sm100-trellis-heal)

## License

**FSL-1.1-ALv2** — Copyright 2026 Synoros. See [`LICENSE.md`](LICENSE.md) for full terms.
