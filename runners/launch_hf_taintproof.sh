#!/usr/bin/env bash
# Turnkey Hugging Face Jobs 1x H200 training & 3-seed eval pipeline for TAINTPROOF-RL (ft-gpt-oss).
#
# Runs pure Halo 1.3.0 (whitehalo==1.3.0, base_commit 70cd62be) on unsloth/gpt-oss-20b-BF16:
#   - Stage 1: 3-epoch Cold-Start SFT (reset_sinks: false, gpt-oss-multiturn.jinja, L <= 2560, eager on H200)
#   - Stage 2: 1-epoch Offline GRPO (loss_type: dapo, advantage_method: z_norm, kl_beta: 0.08, verifiable rewards)
#   - Stage 3: Batched 3-seed Base vs SFT vs TAINTPROOF-RL eval on unseen Q1-Q4 + live Nov-Dec 2026 + GSM8K + MMLU-Pro
#
# All artifacts & checkpoints persist directly into private HF bucket `jethrovic/halo-runs`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HALO_COMP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_LOCAL="${HALO_COMP_DIR}/.env.local"
HF_BIN="${HF_BIN:-/home/omen/.cache/halo-cpu-venv/bin/hf}"
BUCKET="${HF_BUCKET:-jethrovic/halo-runs}"
FLAVOR="${HF_FLAVOR:-h200}"
TIMEOUT="${HF_TIMEOUT:-90m}"
NAMESPACE="${HF_NAMESPACE:-}"
DRY_RUN="0"
BASE_COMMIT="70cd62be9e925056afac9b8fa005bb72573079f8"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --flavor)    FLAVOR="${2:?}"; shift 2 ;;
        --timeout)   TIMEOUT="${2:?}"; shift 2 ;;
        --bucket)    BUCKET="${2:?}"; shift 2 ;;
        --namespace) NAMESPACE="${2:?}"; shift 2 ;;
        --dry-run)   DRY_RUN="1"; shift ;;
        *)           echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ -f "$ENV_LOCAL" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_LOCAL"
    set +a
fi

DATA_DIR="${HALO_COMP_DIR}/phase2-showcase/taintproof/data_v2"
if [[ ! -f "${DATA_DIR}/sft_coldstart.jsonl" || ! -f "${DATA_DIR}/offline_grpo_scored.jsonl" ]]; then
    echo "ERROR: Run expand_taintproof_data.py first so ${DATA_DIR}/{sft_coldstart,offline_grpo_scored}.jsonl exist." >&2
    exit 1
fi

REMOTE_SCRIPT=$(cat <<EOF
set -euo pipefail
echo "=== [TAINTPROOF-RL HF JOB] 1x ${FLAVOR} (Halo 1.3.0, base=${BASE_COMMIT}) ==="
date -u
nvidia-smi

export HF_HOME="/tmp/halo-tp/hf"
export HF_DATASETS_CACHE="/tmp/halo-tp/hf/datasets"
export PYTHONPATH="/tmp/halo-tp/repo"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export HALO_IN_CONTAINER="1"
mkdir -p /tmp/halo-tp/hf /tmp/halo-tp/ckpt-sft /tmp/halo-tp/ckpt-sft-merged /tmp/halo-tp/ckpt-grpo /tmp/halo-tp/ckpt-grpo-merged /results/taintproof

git clone --branch competition --single-branch https://github.com/whitecircle/halo.git /tmp/halo-tp/repo
cd /tmp/halo-tp/repo
git checkout "${BASE_COMMIT}"

# Stage 1: Cold-Start SFT (L <= 2560, reset_sinks: false, eager on Hopper H200 preserves live sinks!)
cat << 'YAML' > /tmp/halo-tp/sft.yaml
model_name_or_path: unsloth/gpt-oss-20b-BF16
attn_implementation: eager
reset_sinks: false
model_init_kwargs:
  router_aux_loss_coef: 0.001
chat_template: jinja-templates/gpt-oss/gpt-oss-multiturn.jinja
force_chat_template: true
assistant_message_template: "<|start|>assistant<|channel|>final<|message|>"
train_on_completions_only: true
moe_balancing: none
use_peft: true
lora_r: 64
lora_alpha: 128
lora_target_modules: [q_proj, k_proj, v_proj, o_proj]
dataset:
  - /results/taintproof/data_v2/sft_coldstart.jsonl
conversation_field: messages
max_length: 2560
packing: false
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
num_train_epochs: 3.0
learning_rate: 4.0e-05
lr_scheduler_type: cosine
warmup_steps: 6
seed: 42
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
remove_unused_columns: false
output_dir: /tmp/halo-tp/ckpt-sft
save_strategy: epoch
save_total_limit: 1
save_only_model: true
logging_steps: 1
report_to: none
YAML

echo "=== STAGE 1: Halo 1.3.0 Cold-Start SFT ==="
python3 scripts/training/sft.py /tmp/halo-tp/sft.yaml

# Merge Stage-1 PEFT adapter into standalone BF16 checkpoint for Stage-2 GRPO
SFT_ADAPTER=\$(ls -dt /tmp/halo-tp/ckpt-sft/checkpoint-* 2>/dev/null | head -n 1 || echo "/tmp/halo-tp/ckpt-sft")
SFT_MERGED="/tmp/halo-tp/ckpt-sft-merged"
echo "Merging Stage-1 SFT adapter \${SFT_ADAPTER} -> \${SFT_MERGED}"
python3 - "\${SFT_ADAPTER}" "\${SFT_MERGED}" << 'PY'
import sys, pathlib, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
src, dst = sys.argv[1], sys.argv[2]
if (pathlib.Path(src) / "adapter_config.json").exists():
    base = AutoModelForCausalLM.from_pretrained("unsloth/gpt-oss-20b-BF16", torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    merged = PeftModel.from_pretrained(base, src).merge_and_unload()
    merged.save_pretrained(dst, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    tok.save_pretrained(dst)
    print("Merged PEFT adapter ->", dst)
else:
    print("Already standalone model at", src)
PY
[[ -f "\${SFT_MERGED}/config.json" ]] || SFT_MERGED="\${SFT_ADAPTER}"

# Stage 2: Offline GRPO (dapo, quantile_norm, kl_beta: 0.04, live adapter-disabled ref, Hopper eager live sinks)
cat << YAML > /tmp/halo-tp/grpo.yaml
model_name_or_path: \${SFT_MERGED}
attn_implementation: eager
reset_sinks: false
model_init_kwargs:
  router_aux_loss_coef: 0.001
chat_template: jinja-templates/gpt-oss/gpt-oss-multiturn.jinja
force_chat_template: true
moe_balancing: none
use_peft: true
lora_r: 64
lora_alpha: 128
lora_target_modules: [q_proj, k_proj, v_proj, o_proj]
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
  use_reentrant: false
learning_rate: 3.0e-06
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

echo "=== STAGE 2: Halo 1.3.0 Offline GRPO ==="
python3 scripts/training/grpo/offline.py /tmp/halo-tp/grpo.yaml

GRPO_ADAPTER=\$(ls -dt /tmp/halo-tp/ckpt-grpo/checkpoint-* 2>/dev/null | head -n 1 || echo "/tmp/halo-tp/ckpt-grpo")
GRPO_MERGED="/tmp/halo-tp/ckpt-grpo-merged"
echo "Merging Stage-2 GRPO adapter \${GRPO_ADAPTER} -> \${GRPO_MERGED}"
python3 - "\${SFT_MERGED}" "\${GRPO_ADAPTER}" "\${GRPO_MERGED}" << 'PY'
import sys, pathlib, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base_src, adp_src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
if (pathlib.Path(adp_src) / "adapter_config.json").exists():
    base = AutoModelForCausalLM.from_pretrained(base_src, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    merged = PeftModel.from_pretrained(base, adp_src).merge_and_unload()
    merged.save_pretrained(dst, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(adp_src, trust_remote_code=True)
    tok.save_pretrained(dst)
    print("Merged GRPO adapter ->", dst)
else:
    print("Already standalone model at", adp_src)
PY
[[ -f "\${GRPO_MERGED}/config.json" ]] || GRPO_MERGED="\${GRPO_ADAPTER}"

echo "=== STAGE 3: Batched 3-Seed Base vs SFT vs GRPO Eval (Unseen Q1-Q4 + Live Nov-Dec 2026 + GSM8K + MMLU-Pro) ==="
EXTRA_ARGS=""
if [[ -f "/results/taintproof/data_v2/live_mined/test_live_nov_dec_2026.jsonl" ]]; then
  EXTRA_ARGS="--extra-test-file /results/taintproof/data_v2/live_mined/test_live_nov_dec_2026.jsonl"
fi
python3 /results/runners/eval_taintproof_h200.py \
  --backend transformers \
  --base-model unsloth/gpt-oss-20b-BF16 \
  --sft-model "\${SFT_MERGED}" \
  --tuned-model "\${GRPO_MERGED}" \
  --attn-impl eager \
  --batch-size 16 \
  --test-file /results/taintproof/data_v2/test_unseen_scenarios.jsonl \
  \${EXTRA_ARGS} \
  --seeds 42,43,44 \
  --gsm8k-n 100 \
  --mmlu-n 100 \
  --out /tmp/halo-tp/eval_receipt_h200_3seed.json

echo "=== Persisting eval receipt & final checkpoints to HF bucket ==="
cp -f /tmp/halo-tp/eval_receipt_h200_3seed.json /results/taintproof/eval_receipt_h200_3seed.json
if command -v hf >/dev/null 2>&1 && hf buckets --help >/dev/null 2>&1; then
  hf buckets cp /tmp/halo-tp/eval_receipt_h200_3seed.json "hf://buckets/${BUCKET}/taintproof/eval_receipt_h200_3seed.json"
  hf buckets sync "\${GRPO_MERGED}" "hf://buckets/${BUCKET}/taintproof/ckpt-grpo-merged"
  hf buckets sync "\${SFT_MERGED}" "hf://buckets/${BUCKET}/taintproof/ckpt-sft-merged"
else
  rm -rf /results/taintproof/ckpt-grpo-merged /results/taintproof/ckpt-sft-merged
  cp -r "\${GRPO_MERGED}" /results/taintproof/ckpt-grpo-merged
  cp -r "\${SFT_MERGED}" /results/taintproof/ckpt-sft-merged
  sync
fi

echo "=== TAINTPROOF-RL COMPLETE ==="
EOF
)

CMD=(
    "$HF_BIN" jobs run
    --name "halo-ft-gpt-oss-taintproof"
    --flavor "$FLAVOR"
    --timeout "$TIMEOUT"
    --secrets HF_TOKEN
    --detach
    -v "hf://buckets/${BUCKET}:/results:rw"
)
[[ -n "$NAMESPACE" ]] && CMD+=(--namespace "$NAMESPACE")
CMD+=(-- "public.ecr.aws/whitecircle/halo:hopper-1.3.0" bash -c "$REMOTE_SCRIPT")

if [[ "$DRY_RUN" == "1" ]]; then
    echo "=== DRY RUN: TAINTPROOF-RL (${FLAVOR}, timeout=${TIMEOUT}) ==="
    echo "Data: ${DATA_DIR}"
    echo "Bucket: hf://buckets/${BUCKET} -> /results"
    exit 0
fi

exec "${CMD[@]}"
