# Submission

## Track
- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: firecrawl, openrouter, nebius, baseten
- Team lead: `@phenomenon0`
- Branch of the public fork that holds the final code: `ft/gemma-taintproof`

## What changed and why
Post-trains google/gemma-4-E4B-it (google/gemma-4-E4B-it) on 1x H200 with Halo 1.3.0 Stage-1 Cold-Start SFT (3 epochs, language-tower LoRA r=64 (vision and audio towers frozen), lr=8e-5 SFT / 4e-6 GRPO) and Stage-2 Offline GRPO (1 epoch, kl_beta=0.08, z_norm advantages, best_completion_emphasis=1.5, deterministic 4-slot verifier re-scoring) across a 4-quadrant adversarial-symmetry benchmark (Q1 Hard Benign, Q2 Signed MCP Refresh, Q3 Unflagged Stealth Injection, Q4 Live Turn-2 MCP Rug-Pull -32025) grounded in live Firecrawl/Tavily primary CVEs and verified by W-SHARD/Cowrie cryptographic receipts.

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
