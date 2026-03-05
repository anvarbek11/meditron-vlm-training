#!/bin/bash
#SBATCH --job-name=exp4-4nodes
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/users/anvar/meditron/experiments/logs/exp4-4nodes-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/exp4-4nodes-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
export PYTHONNOUSERSITE=1

echo "=========================================="
echo "EXPERIMENT 4: Comprehensive Multi-Dataset (4 nodes)"
echo "Datasets: PMC-VQA, X-ray, COVID-US, DDTI, BUSI, LLaVA, MedTrinity"
echo "Nodes: 4 (16 GPUs total)"
echo "Date: $(date)"
echo "=========================================="

# Get master node info
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500

echo "Master node: $MASTER_ADDR:$MASTER_PORT"
echo "Node rank: $SLURM_NODEID"

# Create wrapper script with torch.load patch
cat > /tmp/train_wrapper.py << 'WRAPPER_EOF'
import sys
import torch

# Patch torch.load to handle weights_only parameter
_original_load = torch.load
def patched_load(*args, **kwargs):
    kwargs.pop('weights_only', None)
    return _original_load(*args, **kwargs)
torch.load = patched_load

# Now import and run axolotl
from axolotl.cli.train import do_cli
sys.exit(do_cli())
WRAPPER_EOF

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

cd /users/anvar/meditron/experiments

srun $SRUN_ARGS bash -c "
    torchrun \
        --nnodes=4 \
        --nproc_per_node=4 \
        --node_rank=\$SLURM_NODEID \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        /tmp/train_wrapper.py exp4_4nodes.yaml
"

echo "=========================================="
echo "Training complete: $(date)"
echo "=========================================="
