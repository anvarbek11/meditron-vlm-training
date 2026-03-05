#!/bin/bash
#SBATCH --job-name=gemma3n-full-1node
#SBATCH --account=a127
#SBATCH --output=/users/anvar/meditron/experiments/logs/gemma3n-full-1node-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/gemma3n-full-1node-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --partition=normal

echo "===========================================" 
echo "Starting Gemma3n Full Fine-tuning (Single-Node): $(date)"
echo "Configuration matching Ayman's successful approach"
echo "1 node × 4 GPUs, batch=4, GA=4, LR=1e-5"
echo "===========================================" 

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
print("[PATCH] Applied torch.load patch for PyTorch 2.6+ compatibility", flush=True)

from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
PYSCRIPT

    torchrun --nproc_per_node 4 /tmp/train_wrapper.py gemma3n_pmcvqa_full_1node.yaml
'

echo "Training completed: $(date)"
