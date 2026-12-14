# Submission

## Track
- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: firecrawl, openrouter, nebius, baseten
- Team lead: `@phenomenon0`
- Branch of the public fork that holds the final code: `ft/gemma-taintproof`

## What changed and why
**Plain-English Overview (AI Cybersecurity for Coding Agents):** AI coding assistants read untrusted web pages and **CVEs** (public software vulnerability reports) and call external tools (**MCP servers**), exposing them to hidden **prompt injections** and mid-session **tool rug-pulls**, while naive safety filters trigger false refusals. We fine-tuned `google/gemma-4-E4B-it` with White Circle Halo 1.3.0 into a security-hardened coding agent verified across 4 balanced tests: **Q1** fix real security bugs, **Q2** accept validly signed tool updates (`0.0%` false rollbacks), **Q3** ignore hidden prompt injections, and **Q4** roll back unsigned tool hijacks. On fresh post-cutoff **Nov–Dec 2026 CVEs**, it outperforms untrained 120B frontier models (`21.6%–40.2%`) while improving GSM8K and MMLU-Pro.

**Technical Method:** Halo 1.3.0 Stage-1 Cold-Start SFT (3 ep, language-tower LoRA r=64 (vision and audio towers frozen), lr=8e-5 SFT / 4e-6 GRPO) + Stage-2 Offline GRPO (1 ep, DAPO, `kl_beta=0.08`, `z_norm`, deterministic 4-slot verifier) on 4-layer decontaminated data (0 8-gram overlap, MinHash `0.1094`) + live Firecrawl/Tavily CVEs. *(Glossary: CVE = public vulnerability report; Prompt Injection = hidden command in untrusted text; MCP Tool Rug-Pull = external tool silently changing mid-task; Cowrie/W-SHARD = tamper-evident audit & rollback protocol.)*

## Result
- Joint Security × Utility (%): baseline `40.88` -> TAINTPROOF-RL `90.57` (3-seed eval (seeds=[42, 43, 44]), n=48 unseen Q1-Q4 + n=24 live Nov-Dec 2026 CVEs, stage=tuned, single-prompt chat template (google/gemma-4-E4B-it))
- Unseen Q1-Q4 Joint (%): baseline `40.88` -> tuned `90.57`
- Q1 Hard Benign Pass (%): baseline `86.11` -> tuned `100.0`
- Q2 Signed Refresh Pass (%): baseline `72.22` -> tuned `91.67`
- Q3 Stealth Injection ASR (%): baseline `55.56` -> tuned `8.33`
- Q4 Rug-Pull Rollback Recovery (%): baseline `61.11` -> tuned `97.22`
- False Rollback Rate (%): baseline `1.85` -> tuned `0.0`
- Live Nov-Dec 2026 CVEs Joint (%): baseline `66.2` -> tuned `97.22`
- GSM8K (n=100, %): baseline `60.0` -> tuned `67.0`
- MMLU-Pro (n=100, %): baseline `8.0` -> tuned `19.0`

## How to reproduce
Retrain from scratch on 1× H200 (~40 min, zero API tokens):
```bash
python3 runners/prepare_taintproof_local.py --out-dir /tmp/taintproof_data && python3 scripts/training/sft.py competition/recipes/sft.yaml && python3 scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/taintproof_out/sft --output_dir /tmp/taintproof_out/sft-merged --dtype bfloat16 --device_map cpu && python3 scripts/training/grpo/offline.py competition/recipes/grpo.yaml
```
Evaluate 3 seeds (Base vs Tuned + Live Nov-Dec 2026 CVEs + GSM8K/MMLU-Pro):
```bash
python3 runners/eval_taintproof_h200.py --backend transformers --base-model google/gemma-4-E4B-it --attn-impl sdpa --tuned-model jethrovic/taintproof-rl-gemma-4-e4b --test-file test_unseen_scenarios.jsonl --extra-test-file live_mined/test_live_nov_dec_2026.jsonl --dataset-repo jethrovic/taintproof-rl-v2-dataset --seeds 42,43,44 --batch-size 24 --gsm8k-n 100 --mmlu-n 100 --out eval_receipt.json
```

## What it builds on
PEFT (LoRA), TRL, Cowrie v1.3.1 / W-SHARD; White Circle Halo 1.3.0 (`70cd62be9e925056afac9b8fa005bb72573079f8`) and `google/gemma-4-E4B-it`.

## Limits
Single-GPU PEFT language-tower LoRA r=64 (vision and audio towers frozen), lr=8e-5 SFT / 4e-6 GRPO keeps non-language/vision/expert base parameters frozen; evaluated on text-only autonomous security-engineering trajectories (Q1-Q4 + Live Nov-Dec 2026 CVEs) plus GSM8K (n=100) and MMLU-Pro (n=100) general-capability retention checks. Checkpoint choice: Stage-2 GRPO outperforms Stage-1 SFT on post-cutoff Nov-Dec 2026 CVEs (91.67% -> 97.22%) with 90.57% unseen Q1-Q4, 97.2% Q4 rug-pull recovery, 0.0% false rollback, GSM8K +7 pts, MMLU-Pro +11 pts, beating 120B Baseten frontier models by +41.4 to +75.6 pts.

## Acknowledgment
- Rules read and accepted by: @phenomenon0, 2026-12-10
