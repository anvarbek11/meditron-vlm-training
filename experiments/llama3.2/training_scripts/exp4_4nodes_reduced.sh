#!/bin/bash
#SBATCH --job-name=exp4-reduced
#SBATCH --output=/users/anvar/meditron/experiments/logs/exp4-reduced-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/exp4-reduced-%j.err
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=450G
#SBATCH --time=12:00:00
#SBATCH --partition=normal
#SBATCH --account=a127
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:4

echo "EXPERIMENT 4 REDUCED: Multi-Dataset with 10% MedTrinity (4 nodes)"
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

# Configuration
AXOLOTL_CONFIG_FILE=/users/anvar/meditron/experiments/exp4_4nodes_reduced.yaml
MASTER_PORT=29500
GPUS_PER_NODE=4

# Get master node
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
echo "Master node: $MASTER_ADDR:$MASTER_PORT"

# Launcher setup
LAUNCHER="torchrun   --nproc_per_node $GPUS_PER_NODE   --nnodes $SLURM_NNODES   --node_rank $SLURM_NODEID   --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT   --rdzv_backend c10d   --max_restarts 0   --tee 3"

CMD="$LAUNCHER -m axolotl.cli.train $AXOLOTL_CONFIG_FILE"
echo "COMMAND: $CMD"

# Run training
export PYTHONNOUSERSITE=1
srun --cpus-per-task 72 --jobid $SLURM_JOB_ID --wait 60 -A a127   --environment /users/anvar/.edf/axolotl_latest.toml   bash -c "$CMD"

echo "End time: $(date)"
