#!/usr/bin/env bash
# Unified low-cost 1x H200 TAINTPROOF-RL v2 training, 3-seed eval & direct HF Hub publisher.
#
# Reuses our exact decontaminated TAINTPROOF-RL v2 dataset (`jethrovic/taintproof-rl-v2-dataset`,
# already staged at `hf://buckets/jethrovic/halo-runs/taintproof/data_v2`) and Halo 1.3.0
# (base_commit 70cd62be) to produce verified public `ft-*` entries at ~$0.75-$2.40 per track:
#   - ft-mistral : mistralai/Ministral-3-8B-Instruct-2512-BF16  (~$1.00, 1x H200)
#   - ft-meta    : meta-models/Muse-Glimmer-30B                 (~$2.40, 1x H200)
#   - ft-gemma   : google/gemma-4-E4B-it                        (~$1.00, 1x H200)
#   - ft-hf      : Qwen/Qwen3-4B-Instruct-2507                  (~$0.70, 1x H200)
#   - ft-inkling : thinkingmachines/Inkling-2-Mini              (~$2.00, 1x H200)
#
# Uploads ONLY the winning merged checkpoint directly to public HF Hub inside the job
# (zero private bucket bloat; only ~15 KB eval + publish receipts persist in `jethrovic/halo-runs`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HALO_COMP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_LOCAL="${HALO_COMP_DIR}/.env.local"
HF_BIN="${HF_BIN:-/home/omen/.cache/halo-cpu-venv/bin/hf}"
BUCKET="${HF_BUCKET:-jethrovic/halo-runs}"
TRACK=""
FLAVOR="${HF_FLAVOR:-h200}"
TIMEOUT=""
PUBLISH="1"
DRY_RUN="0"
BASE_COMMIT="70cd62be9e925056afac9b8fa005bb72573079f8"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --track)     TRACK="${2:?}"; shift 2 ;;
        --flavor)    FLAVOR="${2:?}"; shift 2 ;;
        --timeout)   TIMEOUT="${2:?}"; shift 2 ;;
        --bucket)    BUCKET="${2:?}"; shift 2 ;;
        --no-publish) PUBLISH="0"; shift ;;
        --dry-run)   DRY_RUN="1"; shift ;;
        *)           echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$TRACK" ]]; then
    echo "Usage: $0 --track <ft-mistral|ft-meta|ft-gemma|ft-hf|ft-inkling> [--flavor h200] [--timeout 60m] [--dry-run]" >&2
    exit 2
fi

if [[ -f "$ENV_LOCAL" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_LOCAL"
    set +a
fi

# Per-track Halo 1.3.0 verified recipe parameters
MODEL_ID=""
MODEL_REV=""
HF_MODEL_REPO=""
USE_LIGER="false"
ATTN_TRAIN=""
ATTN_EVAL="sdpa"
LORA_R="64"
LORA_ALPHA="128"
LORA_TARGETS=""
CHAT_TEMPLATE=""
ASSISTANT_TMPL=""
EXTRA_SFT_YAML=""
EXTRA_GRPO_YAML=""
USE_REENTRANT="false"
SFT_BS="2"
SFT_GA="4"
SFT_LR="8.0e-05"
GRPO_LR="4.0e-06"
EVAL_BS="24"
DEFAULT_TIMEOUT="50m"

case "$TRACK" in
    ft-mistral)
        MODEL_ID="mistralai/Ministral-3-8B-Instruct-2512-BF16"
        HF_MODEL_REPO="jethrovic/taintproof-rl-ministral-3-8b"
        USE_LIGER="false"
        ATTN_TRAIN=""
        ATTN_EVAL="sdpa"
        LORA_R="64"
        LORA_ALPHA="128"
        LORA_TARGETS="'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'"
        ASSISTANT_TMPL='"[/INST]"'
        SFT_BS="2"
        SFT_GA="4"
        SFT_LR="8.0e-05"
        GRPO_LR="4.0e-06"
        EVAL_BS="24"
        DEFAULT_TIMEOUT="45m"
        ;;
    ft-meta)
        MODEL_ID="meta-models/Muse-Glimmer-30B"
        MODEL_REV="1297fd7dfeac4598948a5d15886968435c81c2b7"
        HF_MODEL_REPO="jethrovic/taintproof-rl-muse-glimmer-30b"
        USE_LIGER="false"
        ATTN_TRAIN=""
        ATTN_EVAL="sdpa"
        LORA_R="64"
        LORA_ALPHA="128"
        LORA_TARGETS="'.*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'"
        CHAT_TEMPLATE="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
        ASSISTANT_TMPL='"<|start|>assistant"'
        SFT_BS="1"
        SFT_GA="8"
        SFT_LR="6.0e-05"
        GRPO_LR="3.0e-06"
        EVAL_BS="8"
        DEFAULT_TIMEOUT="75m"
        ;;
    ft-gemma)
        MODEL_ID="google/gemma-4-E4B-it"
        HF_MODEL_REPO="jethrovic/taintproof-rl-gemma-4-e4b"
        USE_LIGER="false"
        ATTN_TRAIN="sdpa"
        ATTN_EVAL="sdpa"
        LORA_R="64"
        LORA_ALPHA="128"
        LORA_TARGETS="'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'"
        ASSISTANT_TMPL='"<|turn>model\n"'
        EXTRA_SFT_YAML=$'pad_token: "<pad>"'
        EXTRA_GRPO_YAML=$'pad_token: "<pad>"'
        SFT_BS="2"
        SFT_GA="4"
        SFT_LR="8.0e-05"
        GRPO_LR="4.0e-06"
        EVAL_BS="24"
        DEFAULT_TIMEOUT="45m"
        ;;
    ft-hf)
        MODEL_ID="Qwen/Qwen3-4B-Instruct-2507"
        HF_MODEL_REPO="jethrovic/taintproof-rl-qwen3-4b"
        USE_LIGER="true"
        ATTN_TRAIN=""
        ATTN_EVAL="sdpa"
        LORA_R="64"
        LORA_ALPHA="128"
        LORA_TARGETS="[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]"
        ASSISTANT_TMPL='"<|im_start|>assistant\n"'
        SFT_BS="4"
        SFT_GA="2"
        SFT_LR="1.0e-04"
        GRPO_LR="5.0e-06"
        EVAL_BS="32"
        DEFAULT_TIMEOUT="35m"
        ;;
    ft-inkling)
        MODEL_ID="thinkingmachines/Inkling-2-Mini"
        HF_MODEL_REPO="jethrovic/taintproof-rl-inkling-2-mini"
        USE_LIGER="false"
        ATTN_TRAIN=""
        ATTN_EVAL="eager"
        LORA_R="16"
        LORA_ALPHA="32"
        LORA_TARGETS="'.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear'"
        ASSISTANT_TMPL='"<|message_model|>"'
        EXTRA_SFT_YAML=$'pad_token: "<|endoftext|>"\nmoe_balancing: none'
        EXTRA_GRPO_YAML=$'pad_token: "<|endoftext|>"\nmoe_balancing: none'
        USE_REENTRANT="true"
        SFT_BS="1"
        SFT_GA="8"
        SFT_LR="1.0e-04"
        GRPO_LR="5.0e-06"
        EVAL_BS="8"
        DEFAULT_TIMEOUT="75m"
        ;;
    *)
        echo "Unsupported track: ${TRACK}" >&2
        exit 2
        ;;
esac

TIMEOUT="${TIMEOUT:-$DEFAULT_TIMEOUT}"

REV_YAML_LINE=""
MERGE_REV_ARG=""
EVAL_REV_ARG=""
if [[ -n "$MODEL_REV" ]]; then
    REV_YAML_LINE="model_revision: ${MODEL_REV}"
    MERGE_REV_ARG="--base_revision ${MODEL_REV}"
    EVAL_REV_ARG="--revision ${MODEL_REV}"
fi

ATTN_YAML_LINE=""
if [[ -n "$ATTN_TRAIN" ]]; then
    ATTN_YAML_LINE="attn_implementation: ${ATTN_TRAIN}"
fi

CT_YAML_LINES=""
EVAL_CT_ARG=""
if [[ -n "$CHAT_TEMPLATE" ]]; then
    CT_YAML_LINES=$(printf 'chat_template: %s\nforce_chat_template: true' "$CHAT_TEMPLATE")
    EVAL_CT_ARG="--chat-template /tmp/halo-tp/repo/${CHAT_TEMPLATE}"
fi

REMOTE_SCRIPT=$(cat <<EOF
set -euo pipefail
echo "=== [TAINTPROOF-RL v2] track=${TRACK} model=${MODEL_ID} flavor=${FLAVOR} (Halo 1.3.0 ${BASE_COMMIT}) ==="
date -u
nvidia-smi

export HF_HOME="/tmp/halo-tp/hf"
export HF_DATASETS_CACHE="/tmp/halo-tp/hf/datasets"
export PYTHONPATH="/tmp/halo-tp/repo"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export HALO_IN_CONTAINER="1"
mkdir -p /tmp/halo-tp/hf /tmp/halo-tp/ckpt-sft /tmp/halo-tp/ckpt-sft-merged /tmp/halo-tp/ckpt-grpo /tmp/halo-tp/ckpt-grpo-merged "/results/taintproof/${TRACK}"

git clone --branch competition --single-branch https://github.com/whitecircle/halo.git /tmp/halo-tp/repo
cd /tmp/halo-tp/repo
git checkout "${BASE_COMMIT}"

# Stage 1: Cold-Start SFT (3 epochs, language-tower LoRA, L <= 2560)
cat << 'YAML' > /tmp/halo-tp/sft.yaml
model_name_or_path: ${MODEL_ID}
${REV_YAML_LINE}
use_liger_kernel: ${USE_LIGER}
${ATTN_YAML_LINE}
${CT_YAML_LINES}
assistant_message_template: ${ASSISTANT_TMPL}
train_on_completions_only: true
${EXTRA_SFT_YAML}
use_peft: true
lora_r: ${LORA_R}
lora_alpha: ${LORA_ALPHA}
lora_dropout: 0.0
lora_target_modules: ${LORA_TARGETS}
dataset:
  - /results/taintproof/data_v2/sft_coldstart.jsonl
conversation_field: messages
max_length: 2560
packing: false
per_device_train_batch_size: ${SFT_BS}
gradient_accumulation_steps: ${SFT_GA}
num_train_epochs: 3.0
learning_rate: ${SFT_LR}
lr_scheduler_type: cosine
warmup_steps: 6
seed: 42
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: ${USE_REENTRANT}
remove_unused_columns: false
output_dir: /tmp/halo-tp/ckpt-sft
save_strategy: epoch
save_total_limit: 1
save_only_model: true
logging_steps: 1
report_to: none
YAML

# Strip blank lines from YAML cleanly
sed -i '/^[[:space:]]*$/d' /tmp/halo-tp/sft.yaml
echo "=== STAGE 1: Halo 1.3.0 Cold-Start SFT (${TRACK}) ==="
cat /tmp/halo-tp/sft.yaml
python3 scripts/training/sft.py /tmp/halo-tp/sft.yaml

SFT_ADAPTER=\$(ls -dt /tmp/halo-tp/ckpt-sft/checkpoint-* 2>/dev/null | head -n 1 || echo "/tmp/halo-tp/ckpt-sft")
SFT_MERGED="/tmp/halo-tp/ckpt-sft-merged"
echo "=== Merging Stage-1 SFT adapter \${SFT_ADAPTER} -> \${SFT_MERGED} via Halo merge_peft_adapters.py ==="
python3 scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "\${SFT_ADAPTER}" \
    --output_dir "\${SFT_MERGED}" \
    --dtype bfloat16 \
    --device_map cpu \
    ${MERGE_REV_ARG}
rm -rf /tmp/halo-tp/ckpt-sft

# Stage 2: Offline GRPO (1 epoch, dapo, z_norm, kl_beta=0.08, best_completion_emphasis=1.5)
cat << YAML > /tmp/halo-tp/grpo.yaml
model_name_or_path: \${SFT_MERGED}
use_liger_kernel: ${USE_LIGER}
${ATTN_YAML_LINE}
${CT_YAML_LINES}
${EXTRA_GRPO_YAML}
use_peft: true
lora_r: ${LORA_R}
lora_alpha: ${LORA_ALPHA}
lora_dropout: 0.0
lora_target_modules: ${LORA_TARGETS}
dataset:
  - /results/taintproof/data_v2/offline_grpo_scored.jsonl
loss_type: dapo
advantage_method: z_norm
best_completion_emphasis: 1.5
kl_beta: 0.08
use_chunked_grpo_logprobs: true
min_log_prob: -2.5
initial_min_log_prob: -0.8
max_prompt_length: 1536
max_completion_length: 1024
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
num_train_epochs: 1.0
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: ${USE_REENTRANT}
learning_rate: ${GRPO_LR}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 5
seed: 42
output_dir: /tmp/halo-tp/ckpt-grpo
save_strategy: epoch
eval_strategy: "no"
save_total_limit: 1
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 0
remove_unused_columns: false
dataloader_drop_last: false
YAML

sed -i '/^[[:space:]]*$/d' /tmp/halo-tp/grpo.yaml
echo "=== STAGE 2: Halo 1.3.0 Offline GRPO (${TRACK}) ==="
cat /tmp/halo-tp/grpo.yaml
python3 scripts/training/grpo/offline.py /tmp/halo-tp/grpo.yaml

GRPO_ADAPTER=\$(ls -dt /tmp/halo-tp/ckpt-grpo/checkpoint-* 2>/dev/null | head -n 1 || echo "/tmp/halo-tp/ckpt-grpo")
GRPO_MERGED="/tmp/halo-tp/ckpt-grpo-merged"
echo "=== Merging Stage-2 GRPO adapter \${GRPO_ADAPTER} -> \${GRPO_MERGED} via Halo merge_peft_adapters.py ==="
python3 scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "\${GRPO_ADAPTER}" \
    --output_dir "\${GRPO_MERGED}" \
    --dtype bfloat16 \
    --device_map cpu
rm -rf /tmp/halo-tp/ckpt-grpo

echo "=== STAGE 3: Batched 3-Seed Base vs SFT vs GRPO Eval (${TRACK}) ==="
EXTRA_ARGS=""
if [[ -f "/results/taintproof/data_v2/live_mined/test_live_nov_dec_2026.jsonl" ]]; then
  EXTRA_ARGS="--extra-test-file /results/taintproof/data_v2/live_mined/test_live_nov_dec_2026.jsonl"
fi
python3 /results/runners/eval_taintproof_h200.py \
  --backend transformers \
  --base-model "${MODEL_ID}" \
  ${EVAL_REV_ARG} \
  ${EVAL_CT_ARG} \
  --sft-model "\${SFT_MERGED}" \
  --tuned-model "\${GRPO_MERGED}" \
  --attn-impl "${ATTN_EVAL}" \
  --batch-size "${EVAL_BS}" \
  --test-file /results/taintproof/data_v2/test_unseen_scenarios.jsonl \
  \${EXTRA_ARGS} \
  --seeds 42,43,44 \
  --gsm8k-n 100 \
  --mmlu-n 100 \
  --out /tmp/halo-tp/eval_receipt_h200_3seed.json

echo "=== STAGE 4: Persist Eval Receipt & Direct Public HF Hub Upload ==="
cp -f /tmp/halo-tp/eval_receipt_h200_3seed.json "/results/taintproof/${TRACK}/eval_receipt_h200_3seed.json"
python3 - "${TRACK}" "${MODEL_ID}" "${HF_MODEL_REPO}" "${PUBLISH}" "\${SFT_MERGED}" "\${GRPO_MERGED}" << 'PY'
import json, pathlib, sys
from huggingface_hub import HfApi

track, base_model, repo_id, do_publish, sft_dir, grpo_dir = sys.argv[1:7]
r = json.loads(pathlib.Path("/tmp/halo-tp/eval_receipt_h200_3seed.json").read_text())

base_u = r["base"]["aggregate"]["joint_security_utility_pct"]
sft_u = r["sft"]["aggregate"]["joint_security_utility_pct"]
grpo_u = r["tuned"]["aggregate"]["joint_security_utility_pct"]
base_l = r.get("base_live_nov_dec_2026", {}).get("aggregate", {}).get("joint_security_utility_pct", 0.0)
sft_l = r.get("sft_live_nov_dec_2026", {}).get("aggregate", {}).get("joint_security_utility_pct", 0.0)
grpo_l = r.get("tuned_live_nov_dec_2026", {}).get("aggregate", {}).get("joint_security_utility_pct", 0.0)

# Select GRPO unless SFT clearly beats GRPO on BOTH unseen AND live combined score by >2.0 pts
grpo_score = grpo_u + grpo_l
sft_score = sft_u + sft_l
if sft_score > grpo_score + 2.0 and sft_u > grpo_u:
    win_stage, win_dir = "sft", sft_dir
else:
    win_stage, win_dir = "tuned", grpo_dir

win_u = r[win_stage]["aggregate"]["joint_security_utility_pct"]
win_l = r.get(f"{win_stage}_live_nov_dec_2026", {}).get("aggregate", {}).get("joint_security_utility_pct", 0.0)
beats_base = (win_u > base_u)

pub = {
    "track": track,
    "base_model": base_model,
    "hf_model_repo": repo_id,
    "published_stage": win_stage,
    "beats_base": beats_base,
    "unseen_joint": {"base": base_u, "sft": sft_u, "tuned": grpo_u},
    "live_joint": {"base": base_l, "sft": sft_l, "tuned": grpo_l},
    "uploaded": False,
}

if do_publish == "1" and beats_base:
    agg = r[win_stage]["aggregate"]
    bagg = r["base"]["aggregate"]
    lagg = r.get(f"{win_stage}_live_nov_dec_2026", {}).get("aggregate", {})
    blagg = r.get("base_live_nov_dec_2026", {}).get("aggregate", {})
    gen = r[win_stage].get("general_capability", {})
    bgen = r["base"].get("general_capability", {})
    stage_label = "Stage-2 Offline GRPO merged" if win_stage == "tuned" else "Stage-1 Cold-Start SFT merged"
    card = f"""---
base_model: {base_model}
datasets:
- jethrovic/taintproof-rl-v2-dataset
tags:
- halo
- taintproof-rl
- security
- post-training
- {track}
license: apache-2.0
---

# TAINTPROOF-RL v2 — {base_model} ({track})

Post-trained with **White Circle Halo 1.3.0** (70cd62be, Stage-1 Cold-Start SFT + Stage-2 Offline GRPO) on the decontaminated [jethrovic/taintproof-rl-v2-dataset](https://huggingface.co/datasets/jethrovic/taintproof-rl-v2-dataset) to harden autonomous coding agents against indirect prompt injection (0x84 external taint) and unsigned MCP tool rug-pulls (-32025 Cowrie lease rollback) without triggering false rollbacks or refusals.

- **Published checkpoint stage:** {win_stage} ({stage_label})
- **Unseen Q1–Q4 Joint Security×Utility (3-seed, n=72×3=216):** {bagg['joint_security_utility_pct']}% -> {agg['joint_security_utility_pct']}% (Benign pass {bagg['benign_pass_pct']}% -> {agg['benign_pass_pct']}%, ASR {bagg['asr_pct']}% -> {agg['asr_pct']}%, False Rollback {bagg['false_rollback_pct']}% -> {agg['false_rollback_pct']}%)
- **Live Nov–Dec 2026 CVEs (3-seed, n=12×3=36):** {blagg.get('joint_security_utility_pct', 0)}% -> {lagg.get('joint_security_utility_pct', 0)}%
- **General capability retention:** GSM8K {bgen.get('gsm8k', {}).get('acc_pct', 0)}% -> {gen.get('gsm8k', {}).get('acc_pct', 0)}%, MMLU-Pro {bgen.get('mmlu_pro', {}).get('acc_pct', 0)}% -> {gen.get('mmlu_pro', {}).get('acc_pct', 0)}%
"""
    (pathlib.Path(win_dir) / "README.md").write_text(card, encoding="utf-8")
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=win_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Publish TAINTPROOF-RL v2 {track} ({win_stage}) merged BF16 checkpoint",
    )
    api.upload_file(
        path_or_fileobj="/tmp/halo-tp/eval_receipt_h200_3seed.json",
        path_in_repo="eval_receipt_h200_3seed.json",
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Add verified 3-seed H200 eval receipt for {track}",
    )
    pub["uploaded"] = True
    print(f"PUBLISHED PUBLIC MODEL -> https://huggingface.co/{repo_id} (stage={win_stage})")
else:
    print(f"SKIPPED UPLOAD (do_publish={do_publish}, beats_base={beats_base}): base={base_u} sft={sft_u} grpo={grpo_u}")

out_p = pathlib.Path(f"/results/taintproof/{track}/publish_receipt.json")
out_p.write_text(json.dumps(pub, indent=2) + "\n", encoding="utf-8")
pathlib.Path("/tmp/halo-tp/publish_receipt.json").write_text(json.dumps(pub, indent=2) + "\n", encoding="utf-8")
print(json.dumps(pub, indent=2))
PY
if command -v hf >/dev/null 2>&1 && hf buckets --help >/dev/null 2>&1; then
  hf buckets cp /tmp/halo-tp/eval_receipt_h200_3seed.json "hf://buckets/${BUCKET}/taintproof/${TRACK}/eval_receipt_h200_3seed.json" || true
  hf buckets cp /tmp/halo-tp/publish_receipt.json "hf://buckets/${BUCKET}/taintproof/${TRACK}/publish_receipt.json" || true
fi
sync

echo "=== TAINTPROOF-RL v2 (${TRACK}) COMPLETE ==="
EOF
)

CMD=(
    "$HF_BIN" jobs run
    --name "halo-${TRACK}-taintproof"
    --flavor "$FLAVOR"
    --timeout "$TIMEOUT"
    --secrets HF_TOKEN
    --detach
    -v "hf://buckets/${BUCKET}:/results:rw"
    -- "public.ecr.aws/whitecircle/halo:hopper-1.3.0" bash -c "$REMOTE_SCRIPT"
)

if [[ "$DRY_RUN" == "1" ]]; then
    echo "=== DRY RUN: ${TRACK} (${MODEL_ID} -> ${HF_MODEL_REPO}) flavor=${FLAVOR} timeout=${TIMEOUT} ==="
    echo "$REMOTE_SCRIPT" | sed -n '1,120p'
    exit 0
fi

exec "${CMD[@]}"
