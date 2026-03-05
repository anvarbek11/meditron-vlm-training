#!/bin/bash
#SBATCH --job-name=gemma3n-sol2-fsdp-1n
#SBATCH --output=/users/anvar/meditron/experiments/logs/gemma3n-sol2-fsdp-1n-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/gemma3n-sol2-fsdp-1n-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "==========================================="
echo "Solution 2: FSDP (single-node)"
echo "Starting: $(date)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "==========================================="

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    
    cd /users/anvar/meditron/experiments
    
    cat > /tmp/train_wrapper.py << PYSCRIPT
import sys
import torch

# Patch torch.load to handle weights_only warning
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

# Run Axolotl
from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
PYSCRIPT

    python /tmp/train_wrapper.py gemma3n_sol2_fsdp_1node.yaml
"

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
