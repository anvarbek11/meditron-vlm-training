#!/bin/bash
#SBATCH --job-name=gemma3n-full-multinode
#SBATCH --chdir=/users/anvar/meditron/experiments
#SBATCH --output=/users/anvar/meditron/reports/R-%x.%j.out
#SBATCH --error=/users/anvar/meditron/reports/R-%x.%j.err
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --time=12:00:00
#SBATCH -A a127

export WANDB_DIR=/capstor/store/cscs/swissai/a127/homes/anvar/wandb
export WANDB_MODE="disabled"

export TRITON_CACHE_DIR=$SCRATCH/triton_cache
mkdir -p $TRITON_CACHE_DIR

echo "=== GEMMA3N FULL FINE-TUNING (MULTI-NODE) START ==="
echo "START TIME: $(date)"
echo "Configuration: 4 nodes × 4 GPUs = 16 GPUs"
echo "Following Ayman's successful multi-node approach"
set -x

GPUS_PER_NODE=4
echo "NODES: $SLURM_NNODES"

AXOLOTL_CONFIG_FILE=/users/anvar/meditron/experiments/gemma3n_pmcvqa_full_multinode.yaml

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
mkdir -p $HF_HOME

# Master node setup
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=6301

# Torchrun launcher with proper rendezvous
LAUNCHER="torchrun \
  --nproc_per_node $GPUS_PER_NODE \
  --nnodes $SLURM_NNODES \
  --node_rank $SLURM_PROCID \
  --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
  --rdzv_backend c10d \
  --max_restarts 0 \
  --tee 3"

CMD="$LAUNCHER -m axolotl.cli.train $AXOLOTL_CONFIG_FILE"
echo "COMMAND: $CMD"

SRUN_ARGS=" \
  --cpus-per-task $SLURM_CPUS_PER_TASK \
  --jobid $SLURM_JOB_ID \
  --wait 60 \
  -A a127 \
  --environment /users/anvar/.edf/axolotl_latest.toml
  "

export PNG_MAX_TEXT_CHUNK=104857600

srun $SRUN_ARGS bash -c "python3 -c 'import PIL.PngImagePlugin; PIL.PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024; print(\"PNG limit increased to 100MB\")' && $CMD"

echo "=== GEMMA3N FULL FINE-TUNING (MULTI-NODE) END ==="
echo "END TIME: $(date)"
