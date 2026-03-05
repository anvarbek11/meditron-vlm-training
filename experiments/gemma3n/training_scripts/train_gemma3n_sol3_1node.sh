#!/bin/bash
#SBATCH --job-name=gemma3n-sol3-upcast-1n
#SBATCH --output=/users/anvar/meditron/experiments/logs/gemma3n-sol3-upcast-1n-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/gemma3n-sol3-upcast-1n-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "==========================================="
echo "Solution 3: Conv2D float32 upcast (single-node)"
echo "Starting: $(date)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "==========================================="

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    export MASTER_ADDR=localhost
    export MASTER_PORT=29500
    
    cd /users/anvar/meditron/experiments
    
    cat > /tmp/train_wrapper.py << 'PYSCRIPT'
import sys
import torch

# Patch torch.load
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

# Patch model loading to upcast Conv2D layers to float32
import axolotl.utils.models as model_utils

_orig_load_model = model_utils.load_model

def _patched_load_model(cfg, **kwargs):
    print('[PATCH] Loading model with Conv2D upcast fix...', flush=True)
    model, tokenizer = _orig_load_model(cfg, **kwargs)
    
    # Upcast all Conv2D layers in vision encoder to float32
    conv2d_count = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            # Only upcast vision encoder Conv2D layers
            if 'vision' in name.lower():
                module.float()
                conv2d_count += 1
                print(f'[PATCH] Upcast {name} to float32', flush=True)
    
    print(f'[PATCH] Total Conv2D layers upcast: {conv2d_count}', flush=True)
    return model, tokenizer

model_utils.load_model = _patched_load_model

# Run Axolotl
from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
PYSCRIPT

    python /tmp/train_wrapper.py gemma3n_sol3_upcast_1node.yaml
"

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
