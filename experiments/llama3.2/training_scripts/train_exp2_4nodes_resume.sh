#!/bin/bash
#SBATCH --job-name=exp2-4nodes-r2
#SBATCH --output=/users/anvar/meditron/experiments/logs/exp2-4nodes-r2-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/exp2-4nodes-r2-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "==========================================="
echo "Starting 4-node training resume: $(date)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_NODELIST: $SLURM_NODELIST"
echo "==========================================="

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
    
    cat > /tmp/train_wrapper.py << 'PYSCRIPT'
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
    
    LATEST_CKPT=\$(ls -d /capstor/store/cscs/swissai/a127/homes/anvar/models/exp2-fresh-1node-fixed/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
    echo \"Resuming from: \$LATEST_CKPT\"
    
    torchrun \\
        --nnodes=4 \\
        --nproc_per_node=4 \\
        --node_rank=\$SLURM_NODEID \\
        --master_addr=$MASTER_ADDR \\
        --master_port=$MASTER_PORT \\
        /tmp/train_wrapper.py \\
        exp2_fresh_fixed.yaml \\
        --resume_from_checkpoint \$LATEST_CKPT
"

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
