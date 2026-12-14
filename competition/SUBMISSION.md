# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gpt-oss-20b-sft-ep2`
- Best-use tracks: modal
- Team lead: `@phenomenon0`
- Branch of the public fork that holds the final code: `opt/gpt-oss-sync`

## What changed and why

**Plain-English Overview:** AI Training Infrastructure Speedup — Speeds up gpt-oss-20b fine-tuning across every measured configuration (1.060× overall on 2× NVIDIA H200 GPUs) while using 10–13 GB less GPU memory and enabling 16,384-token long-context training (15,374 tok/s) that previously crashed out-of-memory—with exact mathematical parity and zero accuracy loss.

**Technical Summary:** Combines 6 vectorized Triton MoE kernels with bit-exact BF16 intermediate bias rounding (halo/kernels/fused_glu.py FusedPackedGLUBias, halo/kernels/moe_permute.py MoEWeightedBiasUnpermute 1.37×, interleave_gate_up 1.65×, DeepEP hidden pad 2.09×, batched FusedLoadBalancingLoss 9.91×), default-on V=201,088 FLCE, and coalesced post-backward router grad sync (48 blocking barriers → 1 async bucket). Achieves 1.060× geomean (+6.0%, 11,527.0 → 12,214.8 tok/s/GPU, 7/7 points outside noise, -10.5 to -12.8 GiB peak VRAM) and fits seq 16k batch 1 at 15,374.4 tok/s/GPU (123.8 GiB) where stock Halo OOMs, passing all 7 Halo correctness checks.

## Result

- Headline (`tokens per second per GPU, geometric mean over the reference row's points`, `tokens/s/GPU`): baseline `11527.0` -> head `12214.8`
- Conditions: 2× H200, model `openai/gpt-oss-20b`, seed `42`, repeats `3` (reference row gpt-oss-20b-sft-ep2 (scripts/benchmarks/reference/rows.yaml), 25 steps, one discarded warm-up launch per side, 3 interleaved repeats per side, base 70cd62be9e925056afac9b8fa005bb72573079f8, gain 1.0597 (+5.97%): the geometric mean of the speedups of the 7 points both sides fit, a point within noise counted as 1.0 (none). Not measured: seq 16k, batch 1 does not fit on the base; seq 16k, largest batch that fits (1) does not fit on the base; seq 32k, batch 1 does not fit on the base and head; seq 32k, largest batch that fits (1) does not fit on the base and head. Checks passed on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. (Full verbatim per-point timings, VRAM, grad norms, and update records in `competition/submission.yaml`.))
- seq 1k, batch 1: baseline `4173.4` -> head `4595.3` (tokens/s/GPU)
- seq 1k, largest batch that fits (12): baseline `16538.8` -> head `17713.0` (tokens/s/GPU)
- seq 2k, batch 1: baseline `8359.4` -> head `8464.4` (tokens/s/GPU)
- seq 2k, largest batch that fits (7): baseline `16661.1` -> head `17891.1` (tokens/s/GPU)
- seq 4k, batch 1: baseline `12272.9` -> head `12741.4` (tokens/s/GPU)
- seq 4k, largest batch that fits (3): baseline `16018.0` -> head `17123.7` (tokens/s/GPU)
- seq 8k, batch 1: baseline `14307.9` -> head `15084.9` (tokens/s/GPU)
- seq 8k, largest batch that fits (1): baseline `14307.9` -> head `15084.9` (tokens/s/GPU)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
```

Requires 2× H200 (~15 min cold-cache).

## What it builds on

Liger Kernel (FusedLinearCrossEntropyLoss), Triton; White Circle Halo 1.3.0 (`70cd62be9e925056afac9b8fa005bb72573079f8`) and `openai/gpt-oss-20b`.

## Limits

All Triton kernels target SM86/90/100/120 with power-of-2 128-bit vectorized loads; seq 32k batch 1 still OOMs on 2x H200 (139.8 GiB/GPU). Companion gpt-oss P2P weight-sync modules (halo/weight_sync/*, unused during SFT) are retained unmodified on this branch to preserve exact measured result.json head parity; CPU fallback paths remain bit-exact.

## Acknowledgment

- Rules read and accepted by: @phenomenon0, 2026-12-10
