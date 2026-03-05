#!/bin/bash
#SBATCH --job-name=eval-lfm2-slake
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=06:00:00
#SBATCH --output=/users/anvar/meditron/reports/R-%x.%j.out
#SBATCH --error=/users/anvar/meditron/reports/R-%x.%j.err
#SBATCH -A a127

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "==========================================="
echo "LFM2-VL SLAKE Benchmark Evaluation"
echo "Date: $(date)"
echo "==========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    cd /users/anvar/meditron/evaluation/lmms-eval
    
    # Install dependencies to user space, overriding conflicting packages
    pip install --user --upgrade git+https://github.com/huggingface/transformers.git --quiet
    pip install --user --upgrade mistral_common pillow loguru --quiet
    pip install -e . --quiet
    
    # Force user packages first in path
    export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH
    
    python -m lmms_eval         --model lfm2_vl         --model_args pretrained=LiquidAI/LFM2-VL-450M         --tasks slake         --batch_size 1         --log_samples         --output_path /users/anvar/meditron/evaluation/results/lfm2-vl-450m
'

echo "==========================================="
echo "Evaluation complete: $(date)"
echo "==========================================="
