#!/bin/bash
#SBATCH --job-name=gemma3n-full
#SBATCH --output=/users/anvar/meditron/experiments/logs/gemma3n-full-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/gemma3n-full-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "===========================================" 
echo "Starting training: $(date)"
echo "Output dir: gemma3n-pmcvqa-full"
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

    torchrun --nproc_per_node 4 \
             --nnodes 4 \
             --node_rank $SLURM_NODEID \
             --master_addr $(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1) \
             --master_port 29500 \
             /tmp/train_wrapper.py gemma3n_pmcvqa_full.yaml
'

echo "Training completed: $(date)"
