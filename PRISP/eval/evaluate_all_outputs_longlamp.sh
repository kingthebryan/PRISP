#!/bin/bash
#
# Evaluate LongLaMP outputs (ROUGE) for a directory of prediction JSONs.
#
# It evaluates files matching:
#   - output-task-*.json   (legacy LongLaMP inference outputs)
#   - output-*.json        (other LongLaMP-style outputs)
#
# Usage:
#   ./evaluate_all_outputs_longlamp.sh <input_dir> <task_name> <output_dir> [--test_data <path>] [--python <python>]
#
# Examples:
#   ./evaluate_all_outputs_longlamp.sh \
#     ./output/qwen3-0.6B/generation_abstract/task-base_LLM/output \
#     generation_abstract \
#     ./results/qwen3-0.6B/generation_abstract
#
#   ./evaluate_all_outputs_longlamp.sh \
#     ./output/.../output \
#     topic_writing \
#     ./results/topic_writing \
#     --test_data ./data/LongLaMP/topic_writing_user
#

set +e  # continue even if one evaluation fails

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

usage() {
  echo "Usage: $0 <input_dir> <task_name> <output_dir> [--test_data <path>] [--python <python>]"
  echo ""
  echo "Arguments:"
  echo "  input_dir   : Directory containing prediction JSON files (output-task-*.json, output-*.json)"
  echo "  task_name   : LongLaMP task name: generation_abstract | topic_writing | product_review_writing"
  echo "  output_dir  : Directory to save evaluation results (eval-*.json)"
  echo ""
  echo "Optional flags:"
  echo "  --test_data <path> : Test data parquet file/dir (default inferred from task_name)"
  echo "  --python <python>  : Python executable (default: python3)"
  echo ""
  exit 1
}

if [ $# -lt 3 ]; then
  usage
fi

INPUT_DIR="$1"
TASK_NAME="$2"
OUTPUT_DIR="$3"
shift 3

PYTHON_BIN="python3"
TEST_DATA=""

while [ $# -gt 0 ]; do
  case "$1" in
    --test_data)
      TEST_DATA="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo -e "${RED}Unknown argument: $1${NC}"
      usage
      ;;
  esac
done

if [ ! -d "$INPUT_DIR" ]; then
  echo -e "${RED}Error: input_dir does not exist: $INPUT_DIR${NC}"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRISP_DIR="$(dirname "$SCRIPT_DIR")"
EVAL_SCRIPT="$PRISP_DIR/eval/eval_longlamp.py"

if [ ! -f "$EVAL_SCRIPT" ]; then
  echo -e "${RED}Error: eval script not found: $EVAL_SCRIPT${NC}"
  exit 1
fi

# Infer default test data directory if not provided
if [ -z "$TEST_DATA" ]; then
  case "$TASK_NAME" in
    generation_abstract)
      TEST_DATA="$PRISP_DIR/data/LongLaMP/abstract_generation_user"
      ;;
    topic_writing)
      TEST_DATA="$PRISP_DIR/data/LongLaMP/topic_writing_user"
      ;;
    product_review_writing)
      TEST_DATA="$PRISP_DIR/data/LongLaMP/product_review_user"
      ;;
    *)
      echo -e "${RED}Error: invalid task_name: $TASK_NAME${NC}"
      echo "Valid: generation_abstract | topic_writing | product_review_writing"
      exit 1
      ;;
  esac
fi

if [ ! -e "$TEST_DATA" ]; then
  echo -e "${RED}Error: test_data not found: $TEST_DATA${NC}"
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
echo -e "${BLUE}Input dir:   $INPUT_DIR${NC}"
echo -e "${BLUE}Task:        $TASK_NAME${NC}"
echo -e "${BLUE}Test data:   $TEST_DATA${NC}"
echo -e "${BLUE}Output dir:  $OUTPUT_DIR${NC}"
echo -e "${BLUE}Python:      $PYTHON_BIN${NC}"

# Collect candidate prediction JSONs
PRED_FILES=()
while IFS= read -r -d '' f; do
  PRED_FILES+=("$f")
done < <(find "$INPUT_DIR" -maxdepth 1 -type f \( -name "output-task-*.json" -o -name "output-*.json" \) -print0 | sort -z)

if [ ${#PRED_FILES[@]} -eq 0 ]; then
  echo -e "${YELLOW}No prediction JSON files found in: $INPUT_DIR${NC}"
  exit 0
fi

TOTAL=0
SUCCESS=0
FAILED=0

echo -e "\n${BLUE}===========================================================${NC}"
echo -e "${BLUE}Starting LongLaMP evaluation (${#PRED_FILES[@]} files)...${NC}"
echo -e "${BLUE}===========================================================${NC}\n"

for PRED_FILE in "${PRED_FILES[@]}"; do
  base="$(basename "$PRED_FILE" .json)"
  RESULT_FILE="$OUTPUT_DIR/eval-${base}.json"
  ((TOTAL++))

  echo -e "${YELLOW}-----------------------------------------------------------${NC}"
  echo -e "${YELLOW}Evaluating: $(basename "$PRED_FILE")${NC}"
  echo -e "${YELLOW}-> $RESULT_FILE${NC}"
  echo -e "${YELLOW}-----------------------------------------------------------${NC}"

  "$PYTHON_BIN" "$EVAL_SCRIPT" \
    --preds_json "$PRED_FILE" \
    --test_data "$TEST_DATA" \
    --output_file "$RESULT_FILE"
  CODE=$?

  if [ $CODE -eq 0 ] && [ -f "$RESULT_FILE" ]; then
    echo -e "${GREEN}✓ Success${NC}\n"
    ((SUCCESS++))
  else
    echo -e "${RED}✗ Failed (exit code: $CODE)${NC}\n"
    ((FAILED++))
  fi
done

echo -e "${BLUE}===========================================================${NC}"
echo -e "${BLUE}Evaluation Summary${NC}"
echo -e "${BLUE}===========================================================${NC}"
echo -e "Total files:   $TOTAL"
echo -e "${GREEN}Successful:    $SUCCESS${NC}"
if [ $FAILED -gt 0 ]; then
  echo -e "${RED}Failed:        $FAILED${NC}"
fi
echo -e "${BLUE}Results dir:   $OUTPUT_DIR${NC}"
echo -e "${BLUE}===========================================================${NC}\n"

