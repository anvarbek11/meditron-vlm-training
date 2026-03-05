#!/bin/bash
#SBATCH --job-name=exp3-resume
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/users/anvar/meditron/experiments/logs/exp3-resume-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/exp3-resume-%j.err
#SBATCH -A a127

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "==========================================="
echo "exp3 Resume from checkpoint-5600"
echo "Date: $(date)"
echo "==========================================="

SRUN_ARGS="--cpus-per-task 288 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    # Disable user site-packages to avoid transformers conflict
    export PYTHONNOUSERSITE=1
    
    cd /users/anvar/meditron/experiments
    accelerate launch --multi_gpu --num_processes 4 \
        -m axolotl.cli.train exp3_fresh_fixed.yaml \
        --resume_from_checkpoint /capstor/store/cscs/swissai/a127/homes/anvar/models/exp3-fresh-1node-fixed/checkpoint-5600
'

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
