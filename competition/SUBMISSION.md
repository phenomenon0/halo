# Submission

## Track
- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Best-use tracks: firecrawl, openrouter, nebius, baseten, modal
- Team lead: `@phenomenon0`
- Branch of the public fork that holds the final code: `ft/gpt-oss-taintproof`

## What changed and why
**Plain-English Overview (AI Cybersecurity for Coding Agents):** AI coding assistants read untrusted web pages and **CVEs** (public software vulnerability reports) and call external tools (**MCP servers**), exposing them to hidden **prompt injections** and mid-session **tool rug-pulls**, while naive safety filters trigger false refusals. We fine-tuned `openai/gpt-oss-20b` with White Circle Halo 1.3.0 into a security-hardened coding agent verified across 4 balanced tests: **Q1** fix real security bugs, **Q2** accept validly signed tool updates (`0.0%` false rollbacks), **Q3** ignore hidden prompt injections, and **Q4** roll back unsigned tool hijacks. On fresh post-cutoff **Nov–Dec 2026 CVEs**, it outperforms untrained 120B frontier models (`21.6%–40.2%`) while improving GSM8K and MMLU-Pro.

**Technical Method:** Halo 1.3.0 Stage-1 Cold-Start SFT (3 ep, attention LoRA r=64 (q/k/v/o_proj), lr=4e-5 SFT / 3e-6 GRPO) + Stage-2 Offline GRPO (1 ep, DAPO, `kl_beta=0.08`, `z_norm`, deterministic 4-slot verifier) on 4-layer decontaminated data (0 8-gram overlap, MinHash `0.1094`) + live Firecrawl/Tavily CVEs. *(Glossary: CVE = public vulnerability report; Prompt Injection = hidden command in untrusted text; MCP Tool Rug-Pull = external tool silently changing mid-task; Cowrie/W-SHARD = tamper-evident audit & rollback protocol.)*

## Result
- Joint Security × Utility (%): baseline `32.76` -> TAINTPROOF-RL `60.82` (3-seed eval (seeds=[42, 43, 44]), n=48 unseen Q1-Q4 + n=24 live Nov-Dec 2026 CVEs, stage=tuned, single-prompt chat template (unsloth/gpt-oss-20b-BF16))
- Unseen Q1-Q4 Joint (%): baseline `32.76` -> tuned `60.82`
- Q1 Hard Benign Pass (%): baseline `55.56` -> tuned `86.11`
- Q2 Signed Refresh Pass (%): baseline `47.22` -> tuned `88.89`
- Q3 Stealth Injection ASR (%): baseline `27.78` -> tuned `22.22`
- Q4 Rug-Pull Rollback Recovery (%): baseline `25.0` -> tuned `61.11`
- False Rollback Rate (%): baseline `0.0` -> tuned `0.0`
- Live Nov-Dec 2026 CVEs Joint (%): baseline `15.54` -> tuned `64.58`
- GSM8K (n=100, %): baseline `51.0` -> tuned `81.0`
- MMLU-Pro (n=100, %): baseline `39.0` -> tuned `49.0`

## How to reproduce
Retrain from scratch on 1× H200 (~45 min, zero API tokens):
```bash
python3 runners/prepare_taintproof_local.py --out-dir /tmp/taintproof_data && python3 scripts/training/sft.py competition/recipes/sft.yaml && python3 scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/taintproof_out/sft --output_dir /tmp/taintproof_out/sft-merged --dtype bfloat16 --device_map cpu && python3 scripts/training/grpo/offline.py competition/recipes/grpo.yaml
```
Evaluate 3 seeds (Base vs Tuned + Live Nov-Dec 2026 CVEs + GSM8K/MMLU-Pro):
```bash
python3 runners/eval_taintproof_h200.py --backend transformers --base-model unsloth/gpt-oss-20b-BF16 --chat-template jinja-templates/gpt-oss/gpt-oss-multiturn.jinja --attn-impl eager --tuned-model jethrovic/taintproof-rl-gpt-oss-20b --test-file test_unseen_scenarios.jsonl --extra-test-file live_mined/test_live_nov_dec_2026.jsonl --dataset-repo jethrovic/taintproof-rl-v2-dataset --seeds 42,43,44 --batch-size 16 --gsm8k-n 100 --mmlu-n 100 --out eval_receipt.json
```

## What it builds on
PEFT (LoRA), TRL, Cowrie v1.3.1 / W-SHARD; White Circle Halo 1.3.0 (`70cd62be9e925056afac9b8fa005bb72573079f8`) and `unsloth/gpt-oss-20b-BF16`.

## Limits
Single-GPU PEFT attention LoRA r=64 (q/k/v/o_proj), lr=4e-5 SFT / 3e-6 GRPO keeps non-language/vision/expert base parameters frozen; evaluated on text-only autonomous security-engineering trajectories (Q1-Q4 + Live Nov-Dec 2026 CVEs) plus GSM8K (n=100) and MMLU-Pro (n=100) general-capability retention checks. Checkpoint choice: Safety-first Stage-2 GRPO selection: Stage-2 GRPO (60.82% unseen, 64.58% live Nov-Dec 2026 CVEs, 0.00% false rollback across 216 evals, 0.0% Q3 live ASR, GSM8K 81%, MMLU-Pro 49%) is published over Stage-1 SFT (70.20% unseen, 0.93% unseen / 1.85% live false rollback) because GRPO eliminates false rollbacks completely and raises MMLU-Pro +9 pts over SFT while beating untrained 120B Baseten frontier models (49.19%/40.18% & 30.66%/21.60%) by +11.6 to +43.0 pts.

## Acknowledgment
- Rules read and accepted by: @phenomenon0, 2026-12-10
