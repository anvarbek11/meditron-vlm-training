#!/bin/bash
#SBATCH --job-name=exp2-resume5
#SBATCH --output=/users/anvar/meditron/experiments/logs/exp2-resume5-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/exp2-resume5-%j.err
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
    
    # Create wrapper script that patches torch.load before importing axolotl
    cat > /tmp/train_wrapper.py << "PYSCRIPT"
import sys
import torch

# Patch torch.load to use weights_only=False
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load
print("[PATCH] Applied torch.load patch for PyTorch 2.6+ compatibility", flush=True)

# Now run axolotl training
from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
PYSCRIPT
    
    # Run with torchrun for multi-GPU
    torchrun --nproc_per_node 4 /tmp/train_wrapper.py \
        exp2_fresh_fixed.yaml \
        --resume_from_checkpoint /capstor/store/cscs/swissai/a127/homes/anvar/models/exp2-fresh-1node-fixed/checkpoint-10200
'

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
