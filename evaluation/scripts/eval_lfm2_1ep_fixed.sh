#!/bin/bash
#SBATCH --job-name=eval-lfm2-1ep
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00
#SBATCH --output=/users/anvar/meditron/evaluation/logs/eval-lfm2-1ep-%j.out
#SBATCH --error=/users/anvar/meditron/evaluation/logs/eval-lfm2-1ep-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-8datasets-1epoch"
MODEL_NAME="lfm2-8datasets-1epoch"

echo "=========================================="
echo "LFM2-VL-450M Evaluation (1 Full Epoch)"
echo "Model: $MODEL_NAME"
echo "Path: $MODEL_PATH"
echo "Datasets: 8 datasets, 5.7M samples"
echo "Training: 1.0 epoch completed (179,952 steps)"
echo "Date: $(date)"
echo "=========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    set -e
    cd /users/anvar/meditron/evaluation/lmms-eval

    echo 'Installing dependencies...'
    echo 'Installing loguru...'
    pip install loguru 2>&1 | head -20

    echo 'Installing decord...'
    pip install decord 2>&1 | head -20

    echo 'Installing lmms-eval...'
    pip install -e . 2>&1 | tail -10

    OUTPUT_DIR='/users/anvar/meditron/evaluation/results/${MODEL_NAME}'
    mkdir -p \$OUTPUT_DIR

    echo ''
    echo '=========================================='
    echo 'Starting evaluation on 4 benchmarks...'
    echo 'GMAI, PathVQA, PMC-VQA, SLAKE'
    echo '=========================================='
    echo ''

    # Use accelerate launch for multi-GPU evaluation
    accelerate launch --num_processes=4 --main_process_port 12401 -m lmms_eval \
        --model huggingface \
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
