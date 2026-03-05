#!/bin/bash
#SBATCH --job-name=eval-lfm2-all
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/users/anvar/meditron/experiments/logs/%x-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/%x-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "==========================================="
echo "LFM2-VL-450M Evaluation - All 3 Models"
echo "Date: $(date)"
echo "==========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    cd /users/anvar/meditron/evaluation/lmms-eval

    pip install --user --upgrade git+https://github.com/huggingface/transformers.git --quiet
    pip install --user --upgrade mistral_common pillow loguru tenacity --quiet
    pip install -e . --quiet

    export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH

    # Model 1: job3-4nodes (4-node trained)
    echo ""
    echo "=========================================="
    echo "MODEL 1: lfm2-job3-4nodes"
    echo "=========================================="
    MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-job3-4nodes"
    OUTPUT_DIR="/users/anvar/meditron/evaluation/results/lfm2-job3-4nodes"
    mkdir -p $OUTPUT_DIR

    python -m lmms_eval --model lfm2_vl --model_args pretrained=$MODEL_PATH --tasks slake,gmai,path_vqa,pmc_vqa --batch_size 1 --log_samples --output_path $OUTPUT_DIR

    # Model 2: job1-stream (PMC-VQA + MedTrinity + LLaVA)
    echo ""
    echo "=========================================="
    echo "MODEL 2: lfm2-job1-stream"
    echo "=========================================="
    MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-job1-stream/checkpoint-33500"
    OUTPUT_DIR="/users/anvar/meditron/evaluation/results/lfm2-job1-stream-ckpt33500"
    mkdir -p $OUTPUT_DIR

    python -m lmms_eval --model lfm2_vl --model_args pretrained=$MODEL_PATH --tasks slake,gmai,path_vqa,pmc_vqa --batch_size 1 --log_samples --output_path $OUTPUT_DIR

    # Model 3: job2-stream (PMC-VQA + 5 medical + LLaVA)
    echo ""
    echo "=========================================="
    echo "MODEL 3: lfm2-job2-stream"
    echo "=========================================="
    MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-job2-stream/checkpoint-35000"
    OUTPUT_DIR="/users/anvar/meditron/evaluation/results/lfm2-job2-stream-ckpt35000"
    mkdir -p $OUTPUT_DIR

    python -m lmms_eval --model lfm2_vl --model_args pretrained=$MODEL_PATH --tasks slake,gmai,path_vqa,pmc_vqa --batch_size 1 --log_samples --output_path $OUTPUT_DIR
'

echo "==========================================="
echo "All evaluations complete: $(date)"
echo "==========================================="
