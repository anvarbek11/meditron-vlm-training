#!/bin/bash
#SBATCH --job-name=eval-gemma3n
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00
#SBATCH --output=/users/anvar/meditron/evaluation/logs/eval-gemma3n-%j.out
#SBATCH --error=/users/anvar/meditron/evaluation/logs/eval-gemma3n-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "=========================================="
echo "Gemma3n Evaluation"
echo "Date: $(date)"
echo "=========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

# Model to evaluate (can be changed)
MODEL_PATH="${MODEL_PATH:-/capstor/store/cscs/swissai/a127/homes/anvar/models/gemma3n-pmcvqa-full-4nodes}"
MODEL_NAME=$(basename $MODEL_PATH)

srun $SRUN_ARGS bash -c "
    set -e
    cd /users/anvar/meditron/evaluation/lmms-eval
    
    echo 'Installing dependencies...'
    pip install --quiet loguru decord || true
    pip install -e . --quiet 2>/dev/null || true
    
    echo ''
    echo '=========================================='
    echo 'Model: $MODEL_NAME'
    echo 'Path: $MODEL_PATH'
    echo '=========================================='
    echo ''
    
    OUTPUT_DIR='/users/anvar/meditron/evaluation/results/${MODEL_NAME}'
    mkdir -p \$OUTPUT_DIR
    
    # Use accelerate launch for multi-GPU evaluation
    accelerate launch --num_processes=4 --main_process_port 12400 -m lmms_eval \
        --model huggingface \
        --model_args pretrained=$MODEL_PATH \
        --tasks gmai,path_vqa,pmc_vqa,slake \
        --batch_size 1 \
        --log_samples \
        --output_path \$OUTPUT_DIR
    
    echo ''
    echo '=========================================='
    echo 'Evaluation complete!'
    echo 'Results saved to: '\$OUTPUT_DIR
    echo '=========================================='
    
    # Show results summary
    if [ -f \$OUTPUT_DIR/results_*.json ]; then
        echo ''
        echo 'Results summary:'
        cat \$OUTPUT_DIR/results_*.json | grep -E '(gmai|path_vqa|pmc_vqa|slake)' || true
    fi
"

echo "=========================================="
echo "Job complete: $(date)"
echo "=========================================="
