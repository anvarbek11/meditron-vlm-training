#!/bin/bash
#SBATCH --job-name=exp4-4nodes
#SBATCH --chdir=/users/anvar/meditron/experiments
#SBATCH --output=/users/anvar/meditron/experiments/logs/exp4-4nodes-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/exp4-4nodes-%j.err
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=72
#SBATCH --time=12:00:00
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
export PYTHONNOUSERSITE=1
export WANDB_MODE="disabled"

mkdir -p $HF_HOME

echo "=========================================="
echo "EXPERIMENT 4: Comprehensive Multi-Dataset (4 nodes)"
echo "Datasets: PMC-VQA, X-ray, COVID-US, DDTI, BUSI, LLaVA, MedTrinity"
echo "Nodes: 4 (16 GPUs total)"
echo "START TIME: $(date)"
echo "=========================================="
set -x

GPUS_PER_NODE=4
AXOLOTL_CONFIG_FILE=/users/anvar/meditron/experiments/exp4_4nodes.yaml

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500

echo "Master node: $MASTER_ADDR:$MASTER_PORT"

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

srun $SRUN_ARGS bash -c "$CMD"

echo "=========================================="
echo "Training complete: $(date)"
echo "=========================================="
