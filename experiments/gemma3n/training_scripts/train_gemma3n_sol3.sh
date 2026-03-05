#!/bin/bash
#SBATCH --job-name=gemma3n-sol3-upcast
#SBATCH --output=/users/anvar/meditron/experiments/logs/gemma3n-sol3-upcast-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/gemma3n-sol3-upcast-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "==========================================="
echo "Solution 3: Conv2D float32 upcast (root cause fix)"
echo "Starting: $(date)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "==========================================="

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    export MASTER_ADDR=$MASTER_ADDR
    export MASTER_PORT=$MASTER_PORT

    cd /users/anvar/meditron/experiments

    cat > /tmp/train_wrapper.py << PYSCRIPT
import sys
import torch

# Patch 1: torch.load weights_only
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if \"weights_only\" not in kwargs:
        kwargs[\"weights_only\"] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

# Patch 2: Upcast Conv2D layers to float32 after model loading
# This fixes the MobileNet V5 vision encoder fp16 overflow
import axolotl.loaders.model as model_loader
_orig_load_model = model_loader.load_model

def _patched_load_model(*args, **kwargs):
    model, tokenizer = _orig_load_model(*args, **kwargs)

    conv2d_count = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            module.float()
            conv2d_count += 1
    print(f\"[PATCH] Upcast {conv2d_count} Conv2D layers to float32\", flush=True)

    return model, tokenizer

model_loader.load_model = _patched_load_model

from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
PYSCRIPT

    torchrun --nnodes=4 --nproc_per_node=4 --node_rank=\$SLURM_NODEID \
        --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
        /tmp/train_wrapper.py gemma3n_sol3_conv2d_upcast.yaml
"

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
