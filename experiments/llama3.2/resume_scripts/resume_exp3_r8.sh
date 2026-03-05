#!/bin/bash
#SBATCH --job-name=exp3-fresh-r8
#SBATCH --output=/users/anvar/meditron/experiments/logs/exp3-fresh-r8-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/exp3-fresh-r8-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "=========================================="
echo "exp3 Resume #8 - FINAL RUN"
echo "Progress: 83,800 / 88,000 steps (95.2%)"
echo "Remaining: 4,200 steps (~11 hours)"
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

    CHECKPOINT=/capstor/store/cscs/swissai/a127/homes/anvar/models/exp3-fresh-1node-fixed/checkpoint-83800
    echo "Resuming from: $CHECKPOINT"
    echo "This is the FINAL resume - training should complete!"

    torchrun --nproc_per_node 4 /tmp/train_wrapper.py \
        exp3_fresh_fixed.yaml \
        --resume_from_checkpoint $CHECKPOINT
'

echo "=========================================="
echo "Training complete: $(date)"
echo "=========================================="
