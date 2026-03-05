#!/bin/bash
#SBATCH --job-name=gemma3n-full
#SBATCH --account=a127
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --output=/users/anvar/meditron/experiments/logs/gemma3n_pmcvqa_full_%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/gemma3n_pmcvqa_full_%j.err

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

# Get master node address
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_ADDR
export MASTER_PORT=29500

srun $SRUN_ARGS bash -c '
    cd /users/anvar/meditron/experiments
    
    # Create wrapper script to patch torch.load
    cat > /tmp/train_wrapper.py << "PYSCRIPT"
import torch
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
PYSCRIPT
    
    # Launch training with torchrun
    torchrun --nproc_per_node 4              --nnodes 4              --node_rank $SLURM_NODEID              --master_addr $MASTER_ADDR              --master_port $MASTER_PORT              /tmp/train_wrapper.py gemma3n_pmcvqa_full.yaml
'
