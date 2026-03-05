#!/bin/bash
#SBATCH --job-name=eval-gemma3n-full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=4:00:00
#SBATCH --output=/users/anvar/meditron/experiments/logs/%x-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/%x-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "=========================================="
echo "Gemma3n Full FT Evaluation"
echo "Model: gemma3n-pmcvqa-full-4nodes"
echo "Benchmarks: GMAI, PathVQA, PMC-VQA, SLAKE"
echo "Date: $(date)"
echo "=========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    cd /users/anvar/meditron/evaluation/lmms-eval

    # Install decord into a temp location (PYTHONNOUSERSITE blocks --user)
    pip install decord --target=/tmp/eval_deps --quiet 2>/dev/null
    export PYTHONPATH=/tmp/eval_deps:$PYTHONPATH

    pip install -e . --quiet 2>/dev/null

    echo ""
    echo "=========================================="
    echo "Evaluating: gemma3n-pmcvqa-full-4nodes"
    echo "=========================================="

    MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/gemma3n-pmcvqa-full-4nodes"
    OUTPUT_DIR="/users/anvar/meditron/evaluation/results/gemma3n-pmcvqa-full-4nodes"
    mkdir -p $OUTPUT_DIR

    python -m lmms_eval \
        --model huggingface \
        --model_args pretrained=$MODEL_PATH \
        --tasks gmai,path_vqa,pmc_vqa,slake \
        --batch_size 1 \
        --log_samples \
        --output_path $OUTPUT_DIR

    echo ""
    echo "=========================================="
    echo "Evaluation complete!"
    echo "Results saved to: $OUTPUT_DIR"
    echo "=========================================="
'

echo "=========================================="
echo "Job complete: $(date)"
echo "=========================================="
