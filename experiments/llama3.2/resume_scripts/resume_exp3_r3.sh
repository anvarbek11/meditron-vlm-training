#!/bin/bash
#SBATCH --job-name=exp3-fresh-r3
#SBATCH --output=/users/anvar/meditron/experiments/logs/exp3-fresh-r3-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/exp3-fresh-r3-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=72
#SBATCH --account=a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "=========================================="
echo "exp3 Resume #3 from checkpoint-60800"
echo "Date: $(date)"
echo "=========================================="

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    export PYTHONNOUSERSITE=1
    export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH
    
    cd /users/anvar/meditron/axolotl_config
    
    CHECKPOINT=/capstor/store/cscs/swissai/a127/homes/anvar/models/exp3-fresh-1node-fixed/checkpoint-60800
    
    echo "Resuming from: $CHECKPOINT"
    
    cat > /tmp/train_wrapper.py << "WRAPPER_EOF"
import torch
import sys

original_load = torch.load

def patched_load(*args, **kwargs):
    if "map_location" not in kwargs:
        kwargs["map_location"] = "cpu"
    kwargs.pop("weights_only", None)
    return original_load(*args, **kwargs)

torch.load = patched_load

from axolotl.cli.train import do_cli
do_cli()
WRAPPER_EOF

    torchrun \
        --nproc_per_node 4 \
        /tmp/train_wrapper.py exp3_fresh_fixed.yaml \
        --resume_from_checkpoint $CHECKPOINT
'

echo "=========================================="
echo "Training complete: $(date)"
echo "=========================================="
