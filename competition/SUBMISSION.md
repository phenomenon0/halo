# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16`
- Best-use tracks: none
- Team lead: `@phenomenon0`
- Branch of the public fork that holds the final code: `opt/mistral-data-prep`

## What changed and why

**Plain-English Overview:** AI Training Infrastructure Speedup — Makes preparing text datasets for Mistral Small 4 AI training 19.5× faster on standard CPUs (3,344 → 65,317 rows/sec, cutting prep time from ~30s to ~1.5s) with bit-for-bit identical output, eliminating the CPU data bottleneck before GPU training begins.

**Technical Summary:** Replaces Halo's single-threaded Parquet decompression and multi-pass Python map/filter/pack pipeline with a 4-stage model-agnostic C/Rust/Arrow pipeline in halo/data/preprocessed/fast_text_prep.py: (1) pure-Python Thrift page-header scan + 16-thread PyArrow SIMD page decompression overlapped with lean -pthread C helper compilation, (2) zero-double-parse JSON tokenizer metadata verified bit-exact against AutoTokenizer + bulk Rust gigatoken encoding, (3) lock-free -pthread C BFD packing with immediate TMPDIR unlink, and (4) fused 8-shard parallel Arrow IPC writes—accelerating mistral-small-4-data-processing-cpu16 from 3,344.4 to 65,316.8 rows/s (45.9s to 17.7s launch, -28.2s saved) and generalizing across 5 model families (17.1×–24.3×).

## Result

- Headline (`rows per second over the whole pinned text sample, on 16 pinned CPUs`, `rows/s`): baseline `3344.4` -> head `65316.8`
- Conditions: 16-vCPU HuggingFace cpu-performance, model `mistralai/Mistral-Small-4-119B-2603`, seed `n/a (CPU row)`, repeats `3` (reference row mistral-small-4-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved repeats per side, base 70cd62be9e925056afac9b8fa005bb72573079f8, gain 19.5304 (+1853.04%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the head's warm-up launch: whole sample 45.9/17.7, 17.9. Seconds the head's median saves in the clock and from launch to exit: whole sample 28.4/28.2. The head's warm-up launch in the clock over its measured median: whole sample 1.02. CPU seconds in the clock pe (Full verbatim per-point timings, VRAM, grad norms, and update records in `competition/submission.yaml`.))
- whole sample: baseline `3344.4` -> head `65316.8` (rows/s)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Requires 16-vCPU HuggingFace cpu-performance (~5 min cold-cache).

## What it builds on

PyArrow (Apache Arrow), gigatoken (Rust BPE tokenizer), Hugging Face datasets; White Circle Halo 1.3.0 (`70cd62be9e925056afac9b8fa005bb72573079f8`) and `mistralai/Mistral-Small-4-119B-2603`.

## Limits

Applies to single-shard text-mode BFD offline dataset preparation (no VLM/completions-only template); any probe mismatch, unsupported codec, or non-text/multi-shard mode falls back transparently to stock Halo. Note: Mistral-Small-4-119B GPU EP8 rows with fp32_experts=true require ~216 GiB/GPU on base Halo 1.3.0 and OOM on 8x H200 (139.8 GiB) in baseline.

## Acknowledgment

- Rules read and accepted by: @phenomenon0, 2026-12-10
