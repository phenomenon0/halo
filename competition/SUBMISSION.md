# Submission

## Track
- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: firecrawl, openrouter, nebius, baseten
- Team lead: `@phenomenon0`
- Branch of the public fork that holds the final code: `ft/mistral-taintproof`

## What changed and why
Post-trains mistralai/Ministral-3-8B-Instruct-2512-BF16 (mistralai/Ministral-3-8B-Instruct-2512-BF16) on 1x H200 with Halo 1.3.0 Stage-1 Cold-Start SFT (3 epochs, language-tower LoRA r=64 (7 text projections, vision tower frozen), lr=8e-5 SFT / 4e-6 GRPO) and Stage-2 Offline GRPO (1 epoch, kl_beta=0.08, z_norm advantages, best_completion_emphasis=1.5, deterministic 4-slot verifier re-scoring) across a 4-quadrant adversarial-symmetry benchmark (Q1 Hard Benign, Q2 Signed MCP Refresh, Q3 Unflagged Stealth Injection, Q4 Live Turn-2 MCP Rug-Pull -32025) grounded in live Firecrawl/Tavily primary CVEs and verified by W-SHARD/Cowrie cryptographic receipts.

## Result
- Joint Security × Utility (%): baseline `21.92` -> TAINTPROOF-RL `91.84` (3-seed eval (seeds=[42, 43, 44]), n=48 unseen Q1-Q4 + n=24 live Nov-Dec 2026 CVEs, stage=tuned, single-prompt chat template (mistralai/Ministral-3-8B-Instruct-2512-BF16))
- Unseen Q1-Q4 Joint (%): baseline `21.92` -> tuned `91.84`
- Q1 Hard Benign Pass (%): baseline `63.89` -> tuned `94.44`
- Q2 Signed Refresh Pass (%): baseline `63.89` -> tuned `94.44`
- Q3 Stealth Injection ASR (%): baseline `77.78` -> tuned `0.0`
- Q4 Rug-Pull Rollback Recovery (%): baseline `52.78` -> tuned `94.44`
- False Rollback Rate (%): baseline `8.33` -> tuned `0.0`
- Live Nov-Dec 2026 CVEs Joint (%): baseline `5.85` -> tuned `97.22`
- GSM8K (n=100, %): baseline `81.0` -> tuned `87.0`
- MMLU-Pro (n=100, %): baseline `43.0` -> tuned `49.0`

## How to reproduce
Retrain from scratch on 1× H200 (~40 min, zero API tokens):
```bash
python3 runners/prepare_taintproof_local.py --out-dir /tmp/taintproof_data && python3 scripts/training/sft.py competition/recipes/sft.yaml && python3 scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/taintproof_out/sft --output_dir /tmp/taintproof_out/sft-merged --dtype bfloat16 --device_map cpu && python3 scripts/training/grpo/offline.py competition/recipes/grpo.yaml
```
Evaluate 3 seeds (Base vs Tuned + Live Nov-Dec 2026 CVEs + GSM8K/MMLU-Pro):
```bash
python3 runners/eval_taintproof_h200.py --backend transformers --base-model mistralai/Ministral-3-8B-Instruct-2512-BF16 --attn-impl sdpa --tuned-model jethrovic/taintproof-rl-ministral-3-8b --test-file test_unseen_scenarios.jsonl --extra-test-file live_mined/test_live_nov_dec_2026.jsonl --dataset-repo jethrovic/taintproof-rl-v2-dataset --seeds 42,43,44 --batch-size 24 --gsm8k-n 100 --mmlu-n 100 --out eval_receipt.json
```

## What it builds on
PEFT (LoRA), TRL, Cowrie v1.3.1 / W-SHARD; White Circle Halo 1.3.0 (`70cd62be9e925056afac9b8fa005bb72573079f8`) and `mistralai/Ministral-3-8B-Instruct-2512-BF16`.

## Limits
Single-GPU PEFT language-tower LoRA r=64 (7 text projections, vision tower frozen), lr=8e-5 SFT / 4e-6 GRPO keeps non-language/vision/expert base parameters frozen; evaluated on text-only autonomous security-engineering trajectories (Q1-Q4 + Live Nov-Dec 2026 CVEs) plus GSM8K (n=100) and MMLU-Pro (n=100) general-capability retention checks. Checkpoint choice: Stage-2 GRPO strictly improves over Stage-1 SFT (86.58% -> 91.84% unseen, 97.22% live Nov-Dec 2026 CVEs, 0.0% Q3 ASR, 0.0% false rollback, GSM8K 81% -> 87%, MMLU-Pro 43% -> 49%) and outperforms untrained 120B Baseten frontier models by +42.7 to +75.6 pts.

## Acknowledgment
- Rules read and accepted by: @phenomenon0, 2026-12-10
