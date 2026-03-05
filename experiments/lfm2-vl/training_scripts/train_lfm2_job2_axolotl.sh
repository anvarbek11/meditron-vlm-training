#!/bin/bash
#SBATCH --job-name=lfm2-job2-axolotl
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-job2-axolotl-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-job2-axolotl-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "==========================================="
echo "LFM2 Job 2: PMC-VQA + BUSI + CT2 + IU-XRay + COVID-US + DDTI + LLaVA"
echo "Using Axolotl framework (like LLaMA training)"
echo "Date: $(date)"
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
print("[PATCH] Applied torch.load patch", flush=True)

from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
PYSCRIPT
    
    torchrun --nproc_per_node 4 /tmp/train_wrapper.py lfm2_job2_axolotl.yaml
'

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
