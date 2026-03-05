#!/bin/bash
#SBATCH --job-name=eval-job3-4x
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
echo "LFM2-VL-450M Evaluation - Job3-4x (4.85 epochs)"
echo "Model: lfm2-job3-streaming-4x"
echo "Benchmarks: GMAI, PathVQA, PMC-VQA, SLAKE"
echo "Date: $(date)"
echo "=========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    cd /users/anvar/meditron/evaluation/lmms-eval

    pip install --user --upgrade git+https://github.com/huggingface/transformers.git --quiet
    pip install --user --upgrade mistral_common pillow loguru tenacity --quiet
    pip install -e . --quiet

    export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH

    echo ""
    echo "=========================================="
    echo "Evaluating: lfm2-job3-streaming-4x"
    echo "Training: 100K steps, 4.85 epochs, 7 datasets"
    echo "=========================================="
    
    MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-job3-streaming-4x"
    OUTPUT_DIR="/users/anvar/meditron/evaluation/results/lfm2-job3-streaming-4x"
    mkdir -p $OUTPUT_DIR

    python -m lmms_eval         --model lfm2_vl         --model_args pretrained=$MODEL_PATH         --tasks gmai,path_vqa,pmc_vqa,slake         --batch_size 1         --log_samples         --output_path $OUTPUT_DIR

    echo ""
    echo "=========================================="
    echo "Evaluation complete!"
    echo "Results saved to: $OUTPUT_DIR"
    echo "=========================================="
'

echo "=========================================="
echo "Job complete: $(date)"
echo "=========================================="
