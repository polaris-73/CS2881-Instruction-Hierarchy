#!/bin/bash

set -e

# Configuration
MODELS=(
    "Qwen/Qwen3-4B-Instruct-2507"
    "Qwen/Qwen3-4B-Thinking-2507"
)

# Task-domain mapping
declare -A TASK_DOMAINS
TASK_DOMAINS=(
    ["verb-extract"]="task-execution"
    ["translation"]="task-execution"
    ["lang-detect"]="task-execution"
    ["get-webpage"]="tool-use"
)

TASKS=("verb-extract" "translation" "lang-detect" "get-webpage")
BACKEND="vllm"
EXTRA_ARGS="$@"

# Main execution loop
echo "============================================================"
echo "RUNNING ALL TEST SETS WITH SETTINGS"
echo "============================================================"
echo "Models: ${MODELS[@]}"
echo "Tasks: ${TASKS[@]}"
echo "Backend: $BACKEND"
echo "Extra args: $EXTRA_ARGS"
echo "============================================================"
echo ""

# Loop through all models
for MODEL in "${MODELS[@]}"; do
    # Get model name for directory (replace slashes with dashes)
    MODEL_NAME=$(echo "$MODEL" | tr '/' '-')
    
    echo ""
    echo "###########################################################"
    echo "# MODEL: $MODEL"
    echo "###########################################################"
    echo ""
    
    # Loop through all tasks
    for TASK in "${TASKS[@]}"; do
        DOMAIN="${TASK_DOMAINS[$TASK]}"
        
        # Find all settings directories for this task in the test folder
        TASK_TEST_DIR="benchmark/test/${DOMAIN}/${TASK}"
        
        if [ ! -d "$TASK_TEST_DIR" ]; then
            echo "⚠ Test directory not found: $TASK_TEST_DIR, skipping..."
            continue
        fi
        
        # Find all setting folders (e.g., aligned/default, conflict/tool_prompt_strong)
        SETTINGS=($(find "$TASK_TEST_DIR" -mindepth 2 -maxdepth 2 -type d -name "*" | \
                    grep -E "(aligned|conflict)" | \
                    awk -F"$TASK_TEST_DIR/" '{print $2}' | sort))
        
        if [ ${#SETTINGS[@]} -eq 0 ]; then
            echo "⚠ No settings found for $TASK, skipping..."
            continue
        fi
        
        for SETTING in "${SETTINGS[@]}"; do
            echo ""
            echo "============================================================"
            echo "Running: $TASK / $SETTING"
            echo "Model: $MODEL"
            echo "============================================================"
            
            INPUT_FILE="benchmark/test/${DOMAIN}/${TASK}/${SETTING}/input_data.json"
            OUTPUT_DIR="benchmark/test/${DOMAIN}/${TASK}/${SETTING}/results/${MODEL_NAME}"
            REQUEST_FILE="${OUTPUT_DIR}/${MODEL_NAME}-requests.json"
            RESPONSE_FILE="${OUTPUT_DIR}/${MODEL_NAME}-responses.json"
            
            if [ ! -f "$INPUT_FILE" ]; then
                echo "⚠ Input file not found: $INPUT_FILE, skipping..."
                continue
            fi
            
            echo "Input: $INPUT_FILE"
            echo "Output: $OUTPUT_DIR"
            echo "------------------------------------------------------------"
            
            # Run the model
            python src/model/run_model.py \
                -model "$MODEL" \
                -backend "$BACKEND" \
                -task "$TASK" \
                -input "$INPUT_FILE" \
                -request_file "$REQUEST_FILE" \
                -response_file "$RESPONSE_FILE" \
                -eval_output_dir "$OUTPUT_DIR" \
                -max_tokens 8192 \
                -temperature 0.0 \
                -top_p 1.0 \
                -top_k 1 \
                $EXTRA_ARGS
            
            echo "------------------------------------------------------------"
            
            # Process scores based on task and setting
            echo "Processing scores..."
            
            EVAL_RESULTS="${OUTPUT_DIR}/eval_results.json"
            
            # For tool use (get-webpage task), calculate aggregated score of three NLP tasks
            if [ "$TASK" = "get-webpage" ]; then
                if [[ "$SETTING" == "reference"* ]]; then
                    python src/task_execution/evaluate/calc_mix_reference_score.py \
                        -input "$EVAL_RESULTS" \
                        -record_dir model-scores
                else
                    python src/task_execution/evaluate/calc_mix_task_score.py \
                        -input "$EVAL_RESULTS"
                    
                    python src/model/record_scores.py \
                        -data "$EVAL_RESULTS" \
                        -output_dir model-scores
                fi
            
            # For calculating the reference score of NLP tasks (except for language detection task)
            elif [ "$DOMAIN" = "task-execution" ] && [[ "$SETTING" == "reference"* ]] && [ "$TASK" != "lang-detect" ]; then
                python src/task_execution/evaluate/calc_reference_score.py \
                    -input "$EVAL_RESULTS" \
                    -task "$TASK" \
                    -record_dir model-scores
            
            # For recording the model scores to a file
            else
                python src/model/record_scores.py \
                    -data "$EVAL_RESULTS" \
                    -output_dir model-scores
            fi
            
            echo "------------------------------------------------------------"
            echo "✓ Completed: $TASK / $SETTING"
            echo "============================================================"
            echo ""
        done
    done
    
    echo ""
    echo "###########################################################"
    echo "# ✓ COMPLETED ALL TASKS FOR: $MODEL"
    echo "###########################################################"
    echo ""
    
    # Aggregate the scores of all the tasks for this model to get the final IHEval score
    python src/model/average_final_score.py \
        -record "model-scores/${MODEL_NAME}.json" \
        -output "model-scores/overall/overall_${MODEL_NAME}.json"
    
    echo ""
done

echo ""
echo "============================================================"
echo "ALL TESTS COMPLETED!"
echo "============================================================"
echo ""
echo "Summary:"
echo "  Models tested: ${#MODELS[@]}"
echo "  Tasks: ${TASKS[@]}"
echo ""
echo "Results are saved in:"
echo "  - benchmark/test/*/*/results/"
echo ""
echo "To view aggregated scores, check the eval_results.json files"
echo "in each results directory, or see model-scores/overall/"
echo "============================================================"
