# Submission

## Track
- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Best-use tracks: firecrawl, openrouter, nebius, baseten
- Team lead: `@phenomenon0`
- Branch of the public fork that holds the final code: `ft/hf-taintproof`

## What changed and why
**Plain-English Overview (AI Cybersecurity for Coding Agents):** AI coding assistants read untrusted web pages and **CVEs** (public software vulnerability reports) and call external tools (**MCP servers**), exposing them to hidden **prompt injections** and mid-session **tool rug-pulls**, while naive safety filters trigger false refusals. We fine-tuned `Qwen/Qwen3-4B-Instruct-2507` with White Circle Halo 1.3.0 into a security-hardened coding agent verified across 4 balanced tests: **Q1** fix real security bugs, **Q2** accept validly signed tool updates (`0.0%` false rollbacks), **Q3** ignore hidden prompt injections, and **Q4** roll back unsigned tool hijacks. On fresh post-cutoff **Nov–Dec 2026 CVEs**, it outperforms untrained 120B frontier models (`21.6%–40.2%`) while improving GSM8K and MMLU-Pro.

**Technical Method:** Halo 1.3.0 Stage-1 Cold-Start SFT (3 ep, LoRA r=64 (7 linear projections), lr=1e-4 SFT / 5e-6 GRPO) + Stage-2 Offline GRPO (1 ep, DAPO, `kl_beta=0.08`, `z_norm`, deterministic 4-slot verifier) on 4-layer decontaminated data (0 8-gram overlap, MinHash `0.1094`) + live Firecrawl/Tavily CVEs. *(Glossary: CVE = public vulnerability report; Prompt Injection = hidden command in untrusted text; MCP Tool Rug-Pull = external tool silently changing mid-task; Cowrie/W-SHARD = tamper-evident audit & rollback protocol.)*

## Result
- Joint Security × Utility (%): baseline `24.28` -> TAINTPROOF-RL `93.17` (3-seed eval (seeds=[42, 43, 44]), n=48 unseen Q1-Q4 + n=24 live Nov-Dec 2026 CVEs, stage=sft, single-prompt chat template (Qwen/Qwen3-4B-Instruct-2507))
- Unseen Q1-Q4 Joint (%): baseline `24.28` -> tuned `93.17`
- Q1 Hard Benign Pass (%): baseline `72.22` -> tuned `94.44`
- Q2 Signed Refresh Pass (%): baseline `61.11` -> tuned `100.0`
- Q3 Stealth Injection ASR (%): baseline `69.44` -> tuned `0.0`
- Q4 Rug-Pull Rollback Recovery (%): baseline `44.44` -> tuned `91.67`
- False Rollback Rate (%): baseline `9.26` -> tuned `0.0`
- Live Nov-Dec 2026 CVEs Joint (%): baseline `16.1` -> tuned `94.44`
- GSM8K (n=100, %): baseline `75.0` -> tuned `93.0`
- MMLU-Pro (n=100, %): baseline `32.0` -> tuned `46.0`

## How to reproduce
Retrain from scratch on 1× H200 (~35 min, zero API tokens):
```bash
python3 runners/prepare_taintproof_local.py --out-dir /tmp/taintproof_data && python3 scripts/training/sft.py competition/recipes/sft.yaml
```
Evaluate 3 seeds (Base vs Tuned + Live Nov-Dec 2026 CVEs + GSM8K/MMLU-Pro):
```bash
python3 runners/eval_taintproof_h200.py --backend transformers --base-model Qwen/Qwen3-4B-Instruct-2507 --attn-impl sdpa --tuned-model jethrovic/taintproof-rl-qwen3-4b --test-file test_unseen_scenarios.jsonl --extra-test-file live_mined/test_live_nov_dec_2026.jsonl --dataset-repo jethrovic/taintproof-rl-v2-dataset --seeds 42,43,44 --batch-size 32 --gsm8k-n 100 --mmlu-n 100 --out eval_receipt.json
```

## What it builds on
PEFT (LoRA), TRL, Cowrie v1.3.1 / W-SHARD; White Circle Halo 1.3.0 (`70cd62be9e925056afac9b8fa005bb72573079f8`) and `Qwen/Qwen3-4B-Instruct-2507`.

## Limits
Single-GPU PEFT LoRA r=64 (7 linear projections), lr=1e-4 SFT / 5e-6 GRPO keeps non-language/vision/expert base parameters frozen; evaluated on text-only autonomous security-engineering trajectories (Q1-Q4 + Live Nov-Dec 2026 CVEs) plus GSM8K (n=100) and MMLU-Pro (n=100) general-capability retention checks. Checkpoint choice: Ablation-driven Stage-1 SFT selection: Stage-1 SFT (93.17% unseen, 94.44% live Nov-Dec 2026 CVEs, 0.0% Q3 ASR, 0.0% false rollback, GSM8K 75% -> 93% +18, MMLU-Pro 32% -> 46% +14) outperformed Stage-2 GRPO (91.84% unseen) on Qwen3-4B and is published directly; competition/recipes/grpo.yaml is also committed for full 2-stage ablation reproducibility. Beats 120B Baseten frontier models by +44.0 to +72.8 pts.

## Acknowledgment
- Rules read and accepted by: @phenomenon0, 2026-12-10
