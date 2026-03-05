#!/bin/bash
#SBATCH --job-name=exp3-resume2
#SBATCH --output=/users/anvar/meditron/experiments/logs/exp3-resume2-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/exp3-resume2-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "==========================================="
echo "Starting training: $(date)"
echo "==========================================="

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    export PYTHONNOUSERSITE=1
    cd /users/anvar/meditron/experiments
    
    # Use wrapper script to fix PyTorch 2.6+ pickle security
    accelerate launch --multi_gpu --num_processes 4 \
        /users/anvar/meditron/experiments/resume_wrapper.py \
        exp3_fresh_fixed.yaml \
        --resume_from_checkpoint /capstor/store/cscs/swissai/a127/homes/anvar/models/exp3-fresh-1node-fixed/checkpoint-5600
'

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
