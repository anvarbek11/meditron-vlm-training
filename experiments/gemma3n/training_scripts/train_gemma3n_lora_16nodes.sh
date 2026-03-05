#!/bin/bash
#SBATCH --job-name=gemma3n-lora-16n
#SBATCH --output=/users/anvar/meditron/experiments/logs/gemma3n-lora-16n-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/gemma3n-lora-16n-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

set -e

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500

SRUN_ARGS="\
  --wait=60 \
  --kill-on-bad-exit=1 \
"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    export MASTER_ADDR=$MASTER_ADDR
    export MASTER_PORT=$MASTER_PORT

    cd /users/anvar/meditron/experiments

    cat > /tmp/train_wrapper.py << 'PYSCRIPT'
import torch
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_load(*args, **kwargs)
torch.load = _patched_load

from axolotl.cli.train import main
main()
PYSCRIPT

    torchrun --nnodes=16 --nproc_per_node=4 --node_rank=\$SLURM_NODEID \
        --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
        /tmp/train_wrapper.py gemma3n_lora_16nodes.yaml
"
