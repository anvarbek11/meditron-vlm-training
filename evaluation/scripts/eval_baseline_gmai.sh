#!/bin/bash
#SBATCH --job-name=eval-base-gmai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=02:00:00
#SBATCH --output=/users/anvar/meditron/evaluation/logs/eval-base-gmai-%j.out
#SBATCH --error=/users/anvar/meditron/evaluation/logs/eval-base-gmai-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "=========================================="
echo "Baseline LLaMA 3.2 - GMAI Evaluation"
echo "Model: alpindale/Llama-3.2-11B-Vision-Instruct"
echo "Date: $(date)"
echo "=========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    set -e
    cd /users/anvar/meditron/evaluation/lmms-eval
    
    echo 'Installing dependencies...'
    pip install --quiet loguru decord || true
    pip install -e . --quiet 2>/dev/null || true
    
    OUTPUT_DIR='/users/anvar/meditron/evaluation/results/baseline-llama32-gmai'
    mkdir -p \$OUTPUT_DIR
    
    echo ''
    echo '=========================================='
    echo 'Evaluating GMAI benchmark...'
    echo '=========================================='
    echo ''
    
    accelerate launch --num_processes=4 --main_process_port 12402 -m lmms_eval \
        --model llama_vision \
        --model_args pretrained=alpindale/Llama-3.2-11B-Vision-Instruct \
        --tasks gmai \
        --batch_size 1 \
        --log_samples \
        --output_path \$OUTPUT_DIR
    
    echo ''
    echo '=========================================='
    echo 'GMAI Evaluation complete!'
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
