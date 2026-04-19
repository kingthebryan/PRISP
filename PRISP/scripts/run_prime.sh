#!/bin/bash
# PriME Baseline: End-to-end pipeline
# (Privacy-preserving evolutionary model merging, EMNLP 2025)
#
# Run from the PRISP/ directory:
#   bash scripts/run_prime.sh <task_name> [hf_model_path] [anchor_idx_path]
#
# Prerequisites (manual, done once):
#   - Anchor user index .pt file (anchor_selection/gen_idx.py from Per-Pcs repo)
#     Place at: ./anchor_selection/most_active/anchor_user_idx.pt
#   - LaMP data placed at ./data/<task_name>/
#
# Pipeline differences from Per-Pcs:
#   - No gate training step
#   - Uses evolutionary optimization (lora_composition_evo.py) instead of lora_composition.py
#   - Requires user profile (profile-id2text.json), auto-generated via gen_profile.py if missing
#   - Followed by postprocess.py to merge per-process tmp files and evaluate

set -e

# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------
usage() {
    echo ""
    echo "Usage: bash scripts/run_prime.sh <task_name> [hf_model_path] [anchor_idx_path]"
    echo ""
    echo "  task_name       LaMP task name (see supported tasks below)"
    echo "  hf_model_path   HuggingFace model ID or local path"
    echo "                  (default: meta-llama/Llama-3.1-8B-Instruct)"
    echo "  anchor_idx_path Path to anchor user index .pt file"
    echo "                  (default: ./anchor_selection/most_active/anchor_user_idx.pt)"
    echo ""
    echo "Supported tasks:"
    echo "  citation | movie_tagging | product_rating | news_headline | scholarly_title | tweet_paraphrase"
    echo ""
    echo "Example:"
    echo "  bash scripts/run_prime.sh movie_tagging"
    echo "  bash scripts/run_prime.sh citation Qwen/Qwen3-0.6B ./anchor_selection/most_active/anchor_user_idx.pt"
    echo ""
    exit 1
}

if [ $# -lt 1 ]; then
    usage
fi

# ---------------------------------------------------------------------------
# Arguments & derived paths
# ---------------------------------------------------------------------------
TASK_NAME="$1"
HF_MODEL_PATH="${2:-meta-llama/Llama-3.1-8B-Instruct}"
ANCHOR_IDX_PATH="${3:-./anchor_selection/${TASK_NAME}/anchor_user_idx.pt}"

MODEL_SHORT=$(basename "$HF_MODEL_PATH")

TASK_LORA_CKPT="./output/${MODEL_SHORT}/${TASK_NAME}/task-base_LLM/lora_ckpt.pt"
ANCHOR_PEFT_DIR="./output/${MODEL_SHORT}/${TASK_NAME}/prime/Anchor_PEFT"
COMPOSITION_DIR="./output/${MODEL_SHORT}/${TASK_NAME}/prime/evo-LoRA-Composition"

PROFILE_FILE="./data/${TASK_NAME}/profile-id2text.json"

declare -A TASK_MAP=(
    ["citation"]="LaMP_1"
    ["movie_tagging"]="LaMP_2M"
    ["news_categorize"]="LaMP_2N"
    ["news_headline"]="LaMP_4"
    ["product_rating"]="LaMP_3"
    ["scholarly_title"]="LaMP_5"
    ["tweet_paraphrase"]="LaMP_7"
)
LAMP_TASK="${TASK_MAP[$TASK_NAME]}"

# ---------------------------------------------------------------------------
# Validate
# ---------------------------------------------------------------------------
if [ -z "$LAMP_TASK" ]; then
    echo "ERROR: Unknown task '${TASK_NAME}'. Valid: ${!TASK_MAP[@]}"
    exit 1
fi

if [ ! -f "$ANCHOR_IDX_PATH" ]; then
    echo ""
    echo "ERROR: Anchor index file not found: ${ANCHOR_IDX_PATH}"
    echo ""
    echo "Generate anchor user indices first using anchor_selection/gen_idx.py"
    echo "from the Per-Pcs repository: https://github.com/TamSiuhin/Per-Pcs"
    echo ""
    exit 1
fi

echo ""
echo "=================================================================="
echo "PriME Baseline  |  ${TASK_NAME} (${LAMP_TASK})"
echo "=================================================================="
echo "  Model:           ${HF_MODEL_PATH}"
echo "  Anchor indices:  ${ANCHOR_IDX_PATH}"
echo "  Task LoRA ckpt:  ${TASK_LORA_CKPT}"
echo "  Anchor PEFT dir: ${ANCHOR_PEFT_DIR}"
echo "  Composition dir: ${COMPOSITION_DIR}"
echo "=================================================================="

# =========================================================================
# STEP 0: Task-level LoRA (skipped if checkpoint already exists)
# =========================================================================
echo ""
echo "------------------------------------------------------------------"
echo "STEP 0/3  Task-level LoRA fine-tuning"
echo "------------------------------------------------------------------"

if [ -f "$TASK_LORA_CKPT" ]; then
    echo "  Checkpoint found — skipping task LoRA training."
    echo "  Using: ${TASK_LORA_CKPT}"
else
    echo "  Checkpoint not found. Training task LoRA..."
    python baseline/task_LoRA.py \
        --task_name "${TASK_NAME}" \
        --model_type hf_standard \
        --hf_model_path "${HF_MODEL_PATH}" \
        --output_dir "./output/${MODEL_SHORT}/${TASK_NAME}/task-base_LLM" \
        --data_all \
        --epochs 3 \
        --lr 1e-4 \
        --lora_alpha 16 \
        --batch_size 6 \
        --grad_ckpt True
    echo "  ✓ Task LoRA saved to: ${TASK_LORA_CKPT}"
fi

# =========================================================================
# STEP 0b: User profile generation (skipped if profile already exists)
# =========================================================================
echo ""
echo "------------------------------------------------------------------"
echo "STEP 0b   User profile generation"
echo "------------------------------------------------------------------"

if [ -f "$PROFILE_FILE" ]; then
    echo "  Profile found — skipping profile generation."
    echo "  Using: ${PROFILE_FILE}"
else
    echo "  Profile not found. Generating user profiles via gen_profile.py..."
    python util/gen_profile.py \
        --task_name "${TASK_NAME}"
    echo "  ✓ Profile saved to: ${PROFILE_FILE}"
fi

# =========================================================================
# STEP 1: Train anchor-user LoRA adapters (sharer PEFT)
# =========================================================================
echo ""
echo "------------------------------------------------------------------"
echo "STEP 1/3  Train anchor-user LoRA adapters"
echo "------------------------------------------------------------------"

python baseline/train_anchor_PEFT.py \
    --task_name "${TASK_NAME}" \
    --model_type hf_standard \
    --hf_model_path "${HF_MODEL_PATH}" \
    --lora_ckpt "${TASK_LORA_CKPT}" \
    --anchor_path "${ANCHOR_IDX_PATH}" \
    --output_dir "${ANCHOR_PEFT_DIR}/LoRA" \
    --epochs 3 \
    --max_step 100 \
    --batch_size 6 \
    --lr 2e-5 \
    --lora_alpha 8 \
    --grad_ckpt True \
    --w_lora True

echo "✓ Step 1 complete — anchor LoRAs: ${ANCHOR_PEFT_DIR}/LoRA"

# =========================================================================
# STEP 2: Evolutionary LoRA composition + inference
# =========================================================================
echo ""
echo "------------------------------------------------------------------"
echo "STEP 2/3  Evolutionary LoRA composition and inference"
echo "------------------------------------------------------------------"

python baseline/lora_composition_evo.py \
    --task_name "${TASK_NAME}" \
    --model_type hf_standard \
    --hf_model_path "${HF_MODEL_PATH}" \
    --lora_ckpt "${TASK_LORA_CKPT}" \
    --anchor_dir "${ANCHOR_PEFT_DIR}/LoRA" \
    --test_idx_dir "${ANCHOR_IDX_PATH}" \
    --output_dir "${COMPOSITION_DIR}" \
    --lora_alpha 8 \
    --opt_type ngopt \
    --opt_budget 100 \
    --n_sim 3 \
    --topk 1 \
    --infer \
    --no-use_wandb

echo "✓ Step 2 complete — raw predictions in: ${COMPOSITION_DIR}/tmp"

# =========================================================================
# STEP 3: Postprocess (merge per-process tmp files + evaluate)
# =========================================================================
echo ""
echo "------------------------------------------------------------------"
echo "STEP 3/3  Postprocessing and evaluation"
echo "------------------------------------------------------------------"

python baseline/postprocess.py \
    --task_name "${TASK_NAME}" \
    --output_dir "${COMPOSITION_DIR}"

echo "✓ Step 3 complete — predictions and eval results: ${COMPOSITION_DIR}"

# =========================================================================
# Done
# =========================================================================
echo ""
echo "=================================================================="
echo "PriME pipeline complete!"
echo "  Anchor LoRAs:  ${ANCHOR_PEFT_DIR}/LoRA"
echo "  Predictions:   ${COMPOSITION_DIR}/output-k*.json"
echo "  Eval results:  ${COMPOSITION_DIR}/eval-k*.json"
echo "=================================================================="
