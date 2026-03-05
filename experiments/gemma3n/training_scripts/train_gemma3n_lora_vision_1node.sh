#!/bin/bash
#SBATCH --job-name=gemma3n-lora-vis-1n
#SBATCH --account=a127
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --partition=normal
#SBATCH --constraint=gpu

export PYTHONNOUSERSITE=1
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5

cd /users/anvar/meditron/experiments

srun bash -c "
    source /users/anvar/miniconda3/bin/activate axolotl
    accelerate launch -m axolotl.cli.train gemma3n_lora_vision_1node.yaml
"
