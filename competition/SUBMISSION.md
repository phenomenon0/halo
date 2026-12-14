# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `other`
- Reference row (optimization tracks): `qwen3-4b-offline-grpo-1gpu`
- Best-use tracks: none
- Team lead: `@phenomenon0`
- Branch of the public fork that holds the final code: `opt/hf-gpu`

## What changed and why

**Plain-English Overview:** AI Training Infrastructure Speedup — Accelerates Qwen3-4B reinforcement-learning fine-tuning by 2.65× at batch 8 (1.628× overall) on a single NVIDIA H200 GPU by packing variable-length examples to eliminate wasted padding compute and avoiding giant output-probability tensors—with exact mathematical parity and zero accuracy loss.

**Technical Summary:** Auto-enables varlen microbatch packing, Hopper SDPA→FA3 auto-upgrade, zero-compile-warmup Triton chunked head logprobs (V=151,936), and dataset-bounded AdaptiveSAC across 7 active Halo modules (logprob_scoring.py, offline/trainer.py, fused_chunked_logprobs.py, head_logprobs.py, model_setup.py, model_preparation.py, qwen3_opt.py)—eliminating ~2.87× UltraFeedback padding waste and full [B, S, V] logits materialization on 1× H200 (1.628× geomean, 2.652× @ 6k×8) while passing all Halo parity checks.

## Result

- Headline (`samples per second per GPU, geometric mean over the reference row's points`, `samples/s/GPU`): baseline `7.21` -> head `11.7`
- Conditions: 1× H200, model `Qwen/Qwen3-4B-Instruct-2507`, seed `42`, repeats `3` (reference row qwen3-4b-offline-grpo-1gpu (scripts/benchmarks/reference/rows.yaml), 100 steps, one discarded warm-up launch per side per point, 3 interleaved repeats per side, base 70cd62be9e925056afac9b8fa005bb72573079f8, gain 1.6284 (+62.84%): the geometric mean of the speedups of the 2 points both sides fit, a point within noise counted as 1.0 (seq 6k, batch 1). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. (Full verbatim per-point timings, VRAM, grad norms, and update records in `competition/submission.yaml`.))
- seq 6k, batch 1: baseline `4.57` -> head `4.65` (samples/s/GPU)
- seq 6k, batch 8: baseline `11.4` -> head `30.2` (samples/s/GPU)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

Requires 1× H200 (~10 min cold-cache).

## What it builds on

FlashAttention-3, Triton; White Circle Halo 1.3.0 (`70cd62be9e925056afac9b8fa005bb72573079f8`) and `Qwen/Qwen3-4B-Instruct-2507`.

## Limits

At seq 6k, batch 1 (4.57 -> 4.65 samples/s/GPU), there is no cross-sequence padding to pack, so compare.py counts batch=1 as 1.000x (within noise); gains concentrate at batch=8 (2.652x, +0.3 GiB peak VRAM). Hopper FA3 auto-upgrade activates only when attn_implementation is unpinned and dtype != fp32. Shared multi-family kernel modules on this branch (Muse Glimmer ops) are cleanly gated by model family with zero overhead on Qwen3 and kept untouched to preserve measured result.json parity.

## Acknowledgment

- Rules read and accepted by: @phenomenon0, 2026-12-10
