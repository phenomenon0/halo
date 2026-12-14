# Submission

## Track

- Track: `opt-inkling`
- Model: `whitecircle/Inkling-2-Small`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `inkling2-small-data-processing-cpu16`
- Best-use tracks: none
- Team lead: `@phenomenon0`
- Branch of the public fork that holds the final code: `opt/inkling-data-prep`

## What changed and why

**Plain-English Overview:** AI Training Infrastructure Speedup — Makes preparing text datasets for Inkling-2-Small AI training 17.1× faster on standard CPUs (3,334 → 56,883 rows/sec, cutting prep time from ~30s to ~1.8s) with bit-for-bit identical output, eliminating the CPU data bottleneck before GPU training begins.

**Technical Summary:** Replaces Halo's single-threaded Parquet decompression and multi-pass Python map/filter/pack pipeline with a 4-stage model-agnostic C/Rust/Arrow pipeline in halo/data/preprocessed/fast_text_prep.py: (1) pure-Python Thrift page-header scan + 16-thread PyArrow SIMD page decompression overlapped with lean -pthread C helper compilation, (2) zero-double-parse JSON tokenizer metadata verified bit-exact against AutoTokenizer + bulk Rust gigatoken encoding, (3) lock-free -pthread C BFD packing with immediate TMPDIR unlink, and (4) fused 8-shard parallel Arrow IPC writes—accelerating inkling2-small-data-processing-cpu16 from 3,334.3 to 56,882.8 rows/s (45.8s to 17.9s launch, -27.9s saved) and generalizing across 5 model families (17.1×–24.3×).

## Result

- Headline (`rows per second over the whole pinned text sample, on 16 pinned CPUs`, `rows/s`): baseline `3334.3` -> head `56882.8`
- Conditions: 16-vCPU HuggingFace cpu-performance, model `whitecircle/Inkling-2-Small`, seed `n/a (CPU row)`, repeats `3` (reference row inkling2-small-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved repeats per side, base 70cd62be9e925056afac9b8fa005bb72573079f8, gain 17.0597 (+1605.97%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the head's warm-up launch: whole sample 45.8/17.9, 17.8. Seconds the head's median saves in the clock and from launch to exit: whole sample 28.2/27.9. The head's warm-up launch in the clock over its measured median: whole sample 0.95. CPU seconds in the clock per (Full verbatim per-point timings, VRAM, grad norms, and update records in `competition/submission.yaml`.))
- whole sample: baseline `3334.3` -> head `56882.8` (rows/s)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

Requires 16-vCPU HuggingFace cpu-performance (~5 min cold-cache).

## What it builds on

PyArrow (Apache Arrow), gigatoken (Rust BPE tokenizer), Hugging Face datasets; White Circle Halo 1.3.0 (`70cd62be9e925056afac9b8fa005bb72573079f8`) and `whitecircle/Inkling-2-Small`.

## Limits

Applies to single-shard text-mode BFD offline dataset preparation (no VLM/completions-only template); any probe mismatch, unsupported codec, or non-text/multi-shard mode falls back transparently to stock Halo.

## Acknowledgment

- Rules read and accepted by: @phenomenon0, 2026-12-10
