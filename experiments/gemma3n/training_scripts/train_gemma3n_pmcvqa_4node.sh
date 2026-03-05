#!/bin/bash
#SBATCH --job-name=gemma3n-fft-vision
#SBATCH --output=/users/anvar/meditron/experiments/logs/gemma3n-fft-vision-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/gemma3n-fft-vision-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "==========================================="
echo "Gemma3n Full FT (Vision+Language) - 4 nodes"
echo "Starting: $(date)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_NODELIST: $SLURM_NODELIST"
echo "==========================================="

# Get master node
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500

echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    export MASTER_ADDR=$MASTER_ADDR
    export MASTER_PORT=$MASTER_PORT

    cd /users/anvar/meditron/experiments

    # Create wrapper script with torch.load patch
    cat > /tmp/train_wrapper.py << PYSCRIPT
import sys
import torch

_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if \"weights_only\" not in kwargs:
        kwargs[\"weights_only\"] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load
print(\"[PATCH] Applied torch.load patch\", flush=True)

from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
PYSCRIPT

    # Run with torchrun for multi-node
    torchrun \\
        --nnodes=4 \\
        --nproc_per_node=4 \\
        --node_rank=\$SLURM_NODEID \\
        --master_addr=$MASTER_ADDR \\
        --master_port=$MASTER_PORT \\
        /tmp/train_wrapper.py \\
        gemma3n_pmcvqa_4node.yaml
"

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
