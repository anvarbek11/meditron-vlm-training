#!/bin/bash
#SBATCH --job-name=gemma3n-qlora
#SBATCH --account=a127
#SBATCH --output=/users/anvar/meditron/experiments/logs/gemma3n-qlora-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/gemma3n-qlora-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --partition=normal

echo "===========================================" 
echo "Starting Gemma3n QLoRA training: $(date)"
echo "Model type: AutoModelForImageTextToText"
echo "No cut_cross_entropy plugin"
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

    torchrun --nproc_per_node 4 /tmp/train_wrapper.py gemma3n_pmcvqa_qlora.yaml
'

echo "Training completed: $(date)"
