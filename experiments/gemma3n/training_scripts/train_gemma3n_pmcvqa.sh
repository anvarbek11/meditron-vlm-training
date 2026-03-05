#!/bin/bash
#SBATCH --job-name=gemma3n-pmcvqa
#SBATCH --account=a127
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --output=/users/anvar/meditron/experiments/logs/gemma3n_pmcvqa_%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/gemma3n_pmcvqa_%j.err

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    cd /users/anvar/meditron/experiments
    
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
    
    torchrun --nproc_per_node 4 /tmp/train_wrapper.py gemma3n_pmcvqa.yaml
'
