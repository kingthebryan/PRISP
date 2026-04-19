#!/bin/bash
# OPPU Baseline: per-user LoRA fine-tuning (lora_AB ablation of prisp_train.py)
#
# Run from the PRISP/ directory:
#   bash scripts/run_oppu.sh <task_name> [hf_model_path] [lora_ckpt_dir] [gpu_id]
#
# Prerequisites:
#   - LaMP data placed at ./data/<task_name>/
#   - Anchor LoRAs generated at ./text-to-lora/<model_short>/<task_name>/
#     (or pass lora_ckpt_dir explicitly)

set -e

# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------
usage() {
    echo ""
    echo "Usage: bash scripts/run_oppu.sh <task_name> [hf_model_path] [lora_ckpt_dir] [gpu_id]"
    echo ""
    echo "  task_name      LaMP task name (see supported tasks below)"
    echo "  hf_model_path  HuggingFace model ID or local path"
    echo "                 (default: Qwen/Qwen3-0.6B)"
    echo "  lora_ckpt_dir  Directory containing anchor LoRA checkpoints"
    echo "                 (default: ./text-to-lora/<model_short>/<task_name>)"
    echo "  gpu_id         CUDA device index (default: 0)"
    echo ""
    echo "Supported tasks:"
    echo "  citation | movie_tagging | product_rating | news_headline | scholarly_title | tweet_paraphrase"
    echo ""
    echo "Example:"
    echo "  bash scripts/run_oppu.sh news_headline"
    echo "  bash scripts/run_oppu.sh citation Qwen/Qwen3-0.6B ./text-to-lora/Qwen3-0.6B/citation 0"
    echo ""
    exit 1
}

if [ $# -lt 1 ]; then
    usage
fi

# ---------------------------------------------------------------------------
# Arguments & defaults
# ---------------------------------------------------------------------------
TASK_NAME="$1"
HF_MODEL_PATH="${2:-Qwen/Qwen3-0.6B}"
MODEL_SHORT=$(basename "$HF_MODEL_PATH")
LORA_CKPT_DIR="${3:-./text-to-lora/${MODEL_SHORT}/${TASK_NAME}}"
GPU_ID="${4:-0}"

OUTPUT_DIR="./output/${MODEL_SHORT}/${TASK_NAME}/OPPU"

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

echo ""
echo "=================================================================="
echo "OPPU Baseline  |  ${TASK_NAME} (${LAMP_TASK})"
echo "=================================================================="
echo "  Model:         ${HF_MODEL_PATH}"
echo "  LoRA ckpt dir: ${LORA_CKPT_DIR}"
echo "  Output dir:    ${OUTPUT_DIR}"
echo "  GPU:           ${GPU_ID}"
echo "=================================================================="

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=${GPU_ID} python baseline/prisp_train.py \
    --model_type hf_standard \
    --task_name "${TASK_NAME}" \
    --hf_model_path "${HF_MODEL_PATH}" \
    --tokenizer_path "${HF_MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --lora_ckpt_dir "${LORA_CKPT_DIR}" \
    --num_splits 1 \
    --batch_size 16 \
    --epochs 1 \
    --lr 1e-3 \
    --max_gen_len 20 \
    --lora_alpha 8 \
    --recent_k 10 \
    --ablation_mode lora_AB

echo ""
echo "=================================================================="
echo "OPPU complete!"
echo "  Predictions: ${OUTPUT_DIR}"
echo "=================================================================="
