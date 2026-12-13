# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gemma4-26b-a4b-sft-ep2`
- Best-use tracks: none
- Team lead: `@phenomenon0`
- Branch of the public fork that holds the final code: `opt/gemma-attn`

## What changed and why

Stock Gemma 4 26B-A4B SFT materializes full [B, S, 262144] softcapped logits tensors (thrashing the CUDA allocator at 135.4 GiB on 2× H200), serializes each decoder layer's dense MLP behind DeepEP routed-expert all-to-all collectives, and issues host-syncing contiguity checks on every sliding mask. We ship a fused chunked softcap linear cross-entropy head, bit-exact side-stream Dense-MLP + DeepEP overlap, and zero-sync contiguous mask tagging—achieving 1.166× geomean (+16.6%, 5,105.5 → 5,952.0 tok/s/GPU) and 2.098× at seq 1k max-batch (3,915.2 → 8,214.1 tok/s/GPU, -7.3 GiB VRAM) while passing all 7 Halo correctness checks.

## Result

- Headline (`tokens per second per GPU, geometric mean over the reference row's points`, `tokens/s/GPU`): baseline `5105.5` -> head `5952.0`
- Conditions: 2× H200, model `google/gemma-4-26B-A4B-it`, seed `42`, repeats `3` (reference row gemma4-26b-a4b-sft-ep2 (scripts/benchmarks/reference/rows.yaml), 25 steps, one discarded warm-up launch per side, 3 interleaved repeats per side, base 70cd62be9e925056afac9b8fa005bb72573079f8, gain 1.1658 (+16.58%): the geometric mean of the speedups of the 5 points both sides fit, a point within noise counted as 1.0 (seq 1k, batch 1; seq 2k, batch 1; seq 2k, largest batch that fits (2)). Not measured: seq 8k, batch 1 does not fit on the base and head; seq 8k, largest batch that fits (1) does not fit on the base and head; seq 16k, batch 1 does not fit on the base and head; seq 16k, largest batch that fits (1) does not fit on the base and head; seq 32k, batch 1 does not fit on the base and head; seq 32k, largest batch that fits (1) does not fit on the base and head. Checks passed on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. (Full verbatim per-point timings, VRAM, grad norms, and update records in `competition/submission.yaml`.))
- seq 1k, batch 1: baseline `2927.9` -> head `2895.5` (tokens/s/GPU)
- seq 1k, largest batch that fits (6): baseline `3915.2` -> head `8214.1` (tokens/s/GPU)
- seq 2k, batch 1: baseline `5318.6` -> head `5206.7` (tokens/s/GPU)
- seq 2k, largest batch that fits (2): baseline `7731.7` -> head `7700.9` (tokens/s/GPU)
- seq 4k, batch 1: baseline `7358.8` -> head `7553.0` (tokens/s/GPU)
- seq 4k, largest batch that fits (1): baseline `7358.8` -> head `7553.0` (tokens/s/GPU)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 1024x6
```

Requires 2× H200 (~5 min).

## What it builds on

White Circle Halo 1.3.0 (`70cd62be9e925056afac9b8fa005bb72573079f8`) and `google/gemma-4-26B-A4B-it`.

## Limits

Side-stream overlap requires CUDA EP layers. Optional Hopper FA3 sliding-window (HALO_FA3_SLIDING), Split-D WGMMA D=512 global attention (HALO_WIDE_HEAD_TRITON), and fused Triton RoPE (HALO_GEMMA4_FUSED_ROPE) remain opt-in behind environment flags and default off because Gemma 4 26B-A4B's large step-1 gradient norms (316-2,888) amplify BF16 attention/RoPE rounding outside compare.py's strict step-2 loss_band gate.

## Acknowledgment

- Rules read and accepted by: @phenomenon0, 2026-12-10
