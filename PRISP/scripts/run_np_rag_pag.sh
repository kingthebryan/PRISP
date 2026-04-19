#!/bin/bash
# NP / RAG / PAG / RAG+PAG Baselines: prompt-only inference via task_LoRA.py
#
# Run from the PRISP/ directory:
#   bash scripts/run_np_rag_pag.sh <task_name> [hf_model_path] [gpu_id]
#
# A single inference pass produces four output files:
#   output-task-kNP-no-profile.json   → NP
#   output-task-k1-no-profile.json    → RAG (k=1)
#   output-task-kNP-with-profile.json → PAG
#   output-task-k1-with-profile.json  → RAG+PAG (k=1)

set -e

# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------
usage() {
    echo ""
    echo "Usage: bash scripts/run_np_rag_pag.sh <task_name> [hf_model_path] [gpu_id]"
    echo ""
    echo "  task_name      LaMP task name (see supported tasks below)"
    echo "  hf_model_path  HuggingFace model ID or local path"
    echo "                 (default: Qwen/Qwen3-0.6B)"
    echo "  gpu_id         CUDA device index (default: 0)"
    echo ""
    echo "Supported tasks:"
    echo "  citation | movie_tagging | product_rating | news_headline | scholarly_title | tweet_paraphrase"
    echo ""
    echo "Example:"
    echo "  bash scripts/run_np_rag_pag.sh news_headline"
    echo "  bash scripts/run_np_rag_pag.sh citation Qwen/Qwen3-0.6B 0"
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
GPU_ID="${3:-0}"

MODEL_SHORT=$(basename "$HF_MODEL_PATH")
OUTPUT_DIR="./output/${MODEL_SHORT}/${TASK_NAME}/NP_RAG_PAG"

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

EVAL_SCRIPT="./eval/eval_task.py"
GOLD_FILE="./data/${TASK_NAME}/test_100/user_test_100_label.json"
TEST_FILE="./data/${TASK_NAME}/test_100/user_test_100.json"

# ---------------------------------------------------------------------------
# Validate
# ---------------------------------------------------------------------------
if [ -z "$LAMP_TASK" ]; then
    echo "ERROR: Unknown task '${TASK_NAME}'. Valid: ${!TASK_MAP[@]}"
    exit 1
fi

echo ""
echo "=================================================================="
echo "NP / RAG / PAG / RAG+PAG  |  ${TASK_NAME} (${LAMP_TASK})"
echo "=================================================================="
echo "  Model:      ${HF_MODEL_PATH}"
echo "  Output dir: ${OUTPUT_DIR}"
echo "  GPU:        ${GPU_ID}"
echo "=================================================================="

# ---------------------------------------------------------------------------
# Inference (single pass produces all four output files)
# ---------------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=${GPU_ID} python baseline/task_LoRA.py \
    --model_type hf_standard \
    --task_name "${TASK_NAME}" \
    --hf_model_path "${HF_MODEL_PATH}" \
    --tokenizer_path "${HF_MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --base_model_only \
    --infer \
    --k_list "[1]" \
    --batch_size 16 \
    --max_gen_len 20

echo ""
echo "=================================================================="
echo "Inference complete!"
echo "  NP       → ${OUTPUT_DIR}/output/output-task-kNP-no-profile.json"
echo "  RAG      → ${OUTPUT_DIR}/output/output-task-k1-no-profile.json"
echo "  PAG      → ${OUTPUT_DIR}/output/output-task-kNP-with-profile.json"
echo "  RAG+PAG  → ${OUTPUT_DIR}/output/output-task-k1-with-profile.json"
echo "=================================================================="

# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------
if [ ! -f "$EVAL_SCRIPT" ] || [ ! -f "$GOLD_FILE" ]; then
    echo "Warning: eval script or gold labels missing — skipping evaluation."
    exit 0
fi

RESULTS_DIR="./results/${MODEL_SHORT}/${TASK_NAME}/NP_RAG_PAG"
mkdir -p "${RESULTS_DIR}"

declare -A NAME_MAP=(
    ["output-task-kNP-no-profile"]="NP"
    ["output-task-k1-no-profile"]="RAG"
    ["output-task-kNP-with-profile"]="PAG"
    ["output-task-k1-with-profile"]="RAG+PAG"
)

echo ""
echo "------------------------------------------------------------------"
echo "Evaluating outputs"
echo "------------------------------------------------------------------"

shopt -s nullglob
for PRED_FILE in "${OUTPUT_DIR}"/output/output-task-k*.json; do
    BASENAME=$(basename "$PRED_FILE" .json)
    LABEL="${NAME_MAP[$BASENAME]:-$BASENAME}"
    RESULT_FILE="${RESULTS_DIR}/eval-${BASENAME}.json"
    echo "  [${LABEL}] ${BASENAME}"
    if python "${EVAL_SCRIPT}" \
            --golds_json "${GOLD_FILE}" \
            --preds_json "${PRED_FILE}" \
            --task_name "${LAMP_TASK}" \
            --output_file "${RESULT_FILE}" \
            --test_data_json "${TEST_FILE}" \
            --per_user; then
        python3 -c "
import json
try:
    d = json.load(open('${RESULT_FILE}'))
    print('   ', {k: v for k, v in d.items() if k not in ('per_user_metrics', 'anchor_usage_data')})
except: pass
" 2>/dev/null || true
    else
        echo "  ✗ Failed: ${BASENAME}"
    fi
done
shopt -u nullglob

echo ""
echo "=================================================================="
echo "Done!  Results: ${RESULTS_DIR}"
echo "=================================================================="
