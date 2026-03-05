#!/bin/bash
#SBATCH --job-name=eval-model
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00
#SBATCH --output=/users/anvar/meditron/evaluation/logs/eval-%x-%j.out
#SBATCH --error=/users/anvar/meditron/evaluation/logs/eval-%x-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

# Usage: sbatch --export=MODEL_PATH=/path/to/model,MODEL_TYPE=huggingface eval_model.sh
# MODEL_TYPE can be: huggingface, llama_vision, gemma3n
# Default MODEL_TYPE is huggingface (works for most models)

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

MODEL_TYPE="${MODEL_TYPE:-huggingface}"
MODEL_NAME=$(basename $MODEL_PATH)

echo "=========================================="
echo "Model Evaluation"
echo "Model: $MODEL_NAME"
echo "Path: $MODEL_PATH"
echo "Type: $MODEL_TYPE"
echo "Date: $(date)"
echo "=========================================="

if [ -z "$MODEL_PATH" ]; then
    echo "ERROR: MODEL_PATH not set!"
    echo "Usage: sbatch --export=MODEL_PATH=/path/to/model eval_model.sh"
    exit 1
fi

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    set -e
    cd /users/anvar/meditron/evaluation/lmms-eval
    
    echo 'Installing dependencies...'
    pip install --quiet loguru decord 2>/dev/null || true
    pip install -e . --quiet 2>/dev/null || true
    
    OUTPUT_DIR='/users/anvar/meditron/evaluation/results/${MODEL_NAME}'
    mkdir -p \$OUTPUT_DIR
    
    echo ''
    echo '=========================================='
    echo 'Starting evaluation...'
    echo '=========================================='
    echo ''
    
    # Use accelerate launch for multi-GPU evaluation
    accelerate launch --num_processes=4 --main_process_port 12401 -m lmms_eval \
        --model $MODEL_TYPE \
        --model_args pretrained=$MODEL_PATH \
        --tasks gmai,path_vqa,pmc_vqa,slake \
        --batch_size 1 \
        --log_samples \
        --output_path \$OUTPUT_DIR
    
    echo ''
    echo '=========================================='
    echo 'Evaluation complete!'
    echo 'Results: '\$OUTPUT_DIR
    echo '=========================================='
    
    # Show results
    if [ -f \$OUTPUT_DIR/results_*.json ]; then
        echo ''
        echo 'Results:'
        cat \$OUTPUT_DIR/results_*.json | python3 -m json.tool 2>/dev/null || cat \$OUTPUT_DIR/results_*.json
    fi
"

echo "=========================================="
echo "Job complete: $(date)"
echo "=========================================="
