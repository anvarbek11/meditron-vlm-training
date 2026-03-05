#!/bin/bash
#SBATCH --job-name exp3-1node-resume
#SBATCH --chdir /users/anvar/meditron/experiments
#SBATCH --output /users/anvar/meditron/experiments/logs/%x-%j.out
#SBATCH --error /users/anvar/meditron/experiments/logs/%x-%j.err
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --gres gpu:4
#SBATCH --cpus-per-task 72
#SBATCH --time 11:59:59
#SBATCH -A a127

CONFIG_FILE=/users/anvar/meditron/experiments/exp3_pmcvqa_medtrinity_llava_fixed.yaml
CHECKPOINT=/capstor/store/cscs/swissai/a127/homes/anvar/models/exp3-pmcvqa-medtrinity-llava-4096/checkpoint-1000

echo "========================================"
echo "EXP3 TRAINING - 1 NODE RESUME"
echo "Config: $CONFIG_FILE"
echo "Checkpoint: $CHECKPOINT"
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"
echo "========================================"

export WANDB_DIR=/capstor/store/cscs/swissai/a127/homes/anvar/wandb
export WANDB_MODE="online"
export TRITON_CACHE_DIR=$SCRATCH/triton_cache
export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
export PNG_MAX_TEXT_CHUNK=104857600

mkdir -p $TRITON_CACHE_DIR $HF_HOME

set -o pipefail
set -x

SRUN_ARGS="--cpus-per-task $SLURM_CPUS_PER_TASK --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    accelerate launch --num_processes=4 --main_process_port 12399 -m axolotl.cli.train $CONFIG_FILE --resume_from_checkpoint $CHECKPOINT
"

echo "========================================"
echo "Training completed: $(date)"
echo "========================================"
