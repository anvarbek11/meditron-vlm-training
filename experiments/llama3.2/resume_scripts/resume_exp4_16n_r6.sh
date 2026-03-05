#!/bin/bash
#SBATCH --job-name=exp4-16n-r6
#SBATCH --output=/users/anvar/meditron/experiments/logs/exp4-16n-r6-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/exp4-16n-r6-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "=========================================="
echo "exp4 Resume #6 - FINAL RUN"
echo "Progress: 36,500 / 41,458 steps (88.0%)"
echo "Remaining: 4,958 steps (~11 hours)"
echo "THIS SHOULD COMPLETE THE TRAINING!"
echo "Date: $(date)"
echo "=========================================="

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    export PYTHONNOUSERSITE=1
    cd /users/anvar/meditron/experiments

    cat > /tmp/train_wrapper.py << "PYSCRIPT"
import sys
import torch

_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load
print("[PATCH] Applied torch.load patch", flush=True)

from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
PYSCRIPT

    CHECKPOINT=/capstor/store/cscs/swissai/a127/homes/anvar/models/exp4-16nodes-20pct/checkpoint-36500
    echo "Resuming from: $CHECKPOINT"
    echo "This is the FINAL resume - training should complete!"

    torchrun --nproc_per_node 4 --nnodes $SLURM_NNODES \
        --node_rank $SLURM_NODEID \
        --master_addr $(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1) \
        --master_port 29500 \
        /tmp/train_wrapper.py \
        exp4_16nodes_20pct.yaml \
        --resume_from_checkpoint $CHECKPOINT
'

echo "=========================================="
echo "Training complete: $(date)"
echo "=========================================="
