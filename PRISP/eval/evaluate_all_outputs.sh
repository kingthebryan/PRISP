#!/bin/bash

# Evaluation script for all 8 output variants
# Usage: ./evaluate_all_outputs.sh <input_dir> <task_name> <output_dir> [--per-user]

# Don't exit on error - we want to continue evaluating even if one fails
set +e

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print usage
usage() {
    echo "Usage: $0 <input_dir> <task_name> <output_dir> [--per-user]"
    echo ""
    echo "Arguments:"
    echo "  input_dir   : Directory containing output-task-*.json files"
    echo "  task_name   : Task name (e.g., product_rating, movie_tagging, news_headline, etc.)"
    echo "  output_dir  : Directory to save evaluation results"
    echo "  --per-user  : (Optional) Enable per-user evaluation"
    echo ""
    echo "Example:"
    echo "  $0 ./output/product_rating/task-base_LLM/output product_rating ./results/product_rating"
    echo "  $0 ./output/movie_tagging/task-base_LLM/output movie_tagging ./results/movie_tagging --per-user"
    echo ""
    echo "Supported tasks:"
    echo "  - citation (LaMP_1)"
    echo "  - movie_tagging (LaMP_2M)"
    echo "  - news_headline (LaMP_4)"
    echo "  - product_rating (LaMP_3)"
    echo "  - scholarly_title (LaMP_5)"
    echo "  - tweet_paraphrase (LaMP_7)"
    exit 1
}

# Check arguments
if [ $# -lt 3 ]; then
    usage
fi

INPUT_DIR="$1"
TASK_NAME="$2"
OUTPUT_DIR="$3"
PER_USER_FLAG=""

# Check for --per-user flag
if [ $# -ge 4 ] && [ "$4" == "--per-user" ]; then
    PER_USER_FLAG="--per_user"
    echo -e "${GREEN}Per-user evaluation enabled${NC}"
fi

# Validate input directory
if [ ! -d "$INPUT_DIR" ]; then
    echo -e "${RED}Error: Input directory does not exist: $INPUT_DIR${NC}"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"
echo -e "${BLUE}Output directory: $OUTPUT_DIR${NC}"

# Map task name to LaMP task ID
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
if [ -z "$LAMP_TASK" ]; then
    echo -e "${RED}Error: Invalid task name: $TASK_NAME${NC}"
    echo "Valid tasks: ${!TASK_MAP[@]}"
    exit 1
fi

echo -e "${BLUE}Task: $TASK_NAME ($LAMP_TASK)${NC}"

# Get paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRISP_DIR="$(dirname "$SCRIPT_DIR")"
EVAL_SCRIPT="$PRISP_DIR/eval/eval_task.py"
GOLD_FILE="$PRISP_DIR/data/$TASK_NAME/test_100/user_test_100_label.json"
TEST_FILE="$PRISP_DIR/data/$TASK_NAME/test_100/user_test_100.json"

# Validate required files
if [ ! -f "$EVAL_SCRIPT" ]; then
    echo -e "${RED}Error: Evaluation script not found: $EVAL_SCRIPT${NC}"
    exit 1
fi

if [ ! -f "$GOLD_FILE" ]; then
    echo -e "${RED}Error: Gold labels file not found: $GOLD_FILE${NC}"
    exit 1
fi

# Test file is needed for per-user evaluation
if [ -n "$PER_USER_FLAG" ] && [ ! -f "$TEST_FILE" ]; then
    echo -e "${RED}Error: Test data file not found: $TEST_FILE (required for --per-user)${NC}"
    exit 1
fi

# ------------------------------------------
# 1) Evaluate legacy output-task-*.json format
# ------------------------------------------
LEGACY_VARIANTS=(
    "kNP-no-profile"
    "k1-no-profile"
    "k2-no-profile"
    "k4-no-profile"
    "kNP-with-profile"
    "k1-with-profile"
    "k2-with-profile"
    "k4-with-profile"
)

echo -e "\n${BLUE}===========================================================${NC}"
echo -e "${BLUE}Starting evaluation for legacy output-task-*.json variants...${NC}"
echo -e "${BLUE}===========================================================${NC}\n"

TOTAL=0
SUCCESS=0
FAILED=0

for variant in "${LEGACY_VARIANTS[@]}"; do
    PRED_FILE="$INPUT_DIR/output-task-${variant}.json"
    RESULT_FILE="$OUTPUT_DIR/eval-${variant}.json"
    
    if [ ! -f "$PRED_FILE" ]; then
        # Silently skip — files of this format may not exist
        continue
    fi
    
    ((TOTAL++))

    echo -e "${YELLOW}-----------------------------------------------------------${NC}"
    echo -e "${YELLOW}Evaluating (legacy): $variant${NC}"
    echo -e "${YELLOW}-----------------------------------------------------------${NC}"
    
    EVAL_CMD="python3 $EVAL_SCRIPT \
        --golds_json $GOLD_FILE \
        --preds_json $PRED_FILE \
        --task_name $LAMP_TASK \
        --output_file $RESULT_FILE"
    
    if [ -n "$PER_USER_FLAG" ]; then
        EVAL_CMD="$EVAL_CMD --test_data_json $TEST_FILE $PER_USER_FLAG"
    fi
    
    eval $EVAL_CMD
    EVAL_EXIT_CODE=$?
    
    if [ $EVAL_EXIT_CODE -eq 0 ] && [ -f "$RESULT_FILE" ]; then
        echo -e "${GREEN}✓ Successfully evaluated: $variant${NC}"
        echo -e "${GREEN}  Results saved to: $RESULT_FILE${NC}\n"
        ((SUCCESS++))
        
        echo -e "${BLUE}  Summary:${NC}"
        python -c "
import json
with open('$RESULT_FILE', 'r') as f:
    data = json.load(f)
    for key, value in data.items():
        if key != 'per_user_metrics' and key != 'anchor_usage_data':
            print(f'    {key}: {value}')
" 2>/dev/null || echo "    (Unable to display summary)"
        echo ""
    else
        echo -e "${RED}✗ Failed to evaluate: $variant (exit code: $EVAL_EXIT_CODE)${NC}\n"
        ((FAILED++))
    fi
done

# ------------------------------------------
# 2) Evaluate DoMIX/LoRA-Composition format
#    (output-k*-profile.json / output-k*.json)
# ------------------------------------------
K_VALUES=("k0" "k1" "k2" "k4")

echo -e "\n${BLUE}===========================================================${NC}"
echo -e "${BLUE}Starting evaluation for DoMIX/LoRA-Composition outputs...${NC}"
echo -e "${BLUE}===========================================================${NC}\n"

for k in "${K_VALUES[@]}"; do
    for suffix in "profile" "no-profile"; do
        if [ "$suffix" = "profile" ]; then
            VARIANT="${k}-profile"
            BASE_NAME="output-${k}-profile"
        else
            VARIANT="${k}"
            BASE_NAME="output-${k}"
        fi

        # Use cleaned version if available, otherwise fall back to the raw file
        CLEANED_FILE="$INPUT_DIR/${BASE_NAME}_cleaned.json"
        RAW_FILE="$INPUT_DIR/${BASE_NAME}.json"

        if [ -f "$CLEANED_FILE" ]; then
            PRED_FILE="$CLEANED_FILE"
        elif [ -f "$RAW_FILE" ]; then
            PRED_FILE="$RAW_FILE"
        else
            # No file found for this k/suffix combination — skip
            continue
        fi

        RESULT_FILE="$OUTPUT_DIR/eval-${VARIANT}.json"
        
        ((TOTAL++))
        
        echo -e "${YELLOW}-----------------------------------------------------------${NC}"
        echo -e "${YELLOW}Evaluating (DoMIX): $VARIANT${NC} (file: $(basename "$PRED_FILE"))"
        echo -e "${YELLOW}-----------------------------------------------------------${NC}"
        
        EVAL_CMD="python3 $EVAL_SCRIPT \
            --golds_json $GOLD_FILE \
            --preds_json $PRED_FILE \
            --task_name $LAMP_TASK \
            --output_file $RESULT_FILE"
        
        if [ -n "$PER_USER_FLAG" ]; then
            EVAL_CMD="$EVAL_CMD --test_data_json $TEST_FILE $PER_USER_FLAG"
        fi
        
        eval $EVAL_CMD
        EVAL_EXIT_CODE=$?
        
        if [ $EVAL_EXIT_CODE -eq 0 ] && [ -f "$RESULT_FILE" ]; then
            echo -e "${GREEN}✓ Successfully evaluated: $VARIANT${NC}"
            echo -e "${GREEN}  Results saved to: $RESULT_FILE${NC}\n"
            ((SUCCESS++))
            
            echo -e "${BLUE}  Summary:${NC}"
            python -c "
import json
with open('$RESULT_FILE', 'r') as f:
    data = json.load(f)
    for key, value in data.items():
        if key != 'per_user_metrics' and key != 'anchor_usage_data':
            print(f'    {key}: {value}')
" 2>/dev/null || echo "    (Unable to display summary)"
            echo ""
        else
            echo -e "${RED}✗ Failed to evaluate: $VARIANT (exit code: $EVAL_EXIT_CODE)${NC}\n"
            ((FAILED++))
        fi
    done
done

# Summary
echo -e "${BLUE}===========================================================${NC}"
echo -e "${BLUE}Evaluation Summary${NC}"
echo -e "${BLUE}===========================================================${NC}"
echo -e "Total variants:    $TOTAL"
echo -e "${GREEN}Successful:        $SUCCESS${NC}"
if [ $FAILED -gt 0 ]; then
    echo -e "${RED}Failed:            $FAILED${NC}"
fi
echo -e "${BLUE}Results directory: $OUTPUT_DIR${NC}"
echo -e "${BLUE}===========================================================${NC}\n"

# List all result files
echo -e "${YELLOW}Generated result files:${NC}"
ls -lh "$OUTPUT_DIR"/eval-*.json 2>/dev/null || echo "No result files found"

echo -e "\n${GREEN}Done!${NC}"

