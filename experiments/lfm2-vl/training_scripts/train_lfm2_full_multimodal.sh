#!/bin/bash
#SBATCH --job-name=lfm2-full-mm
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-full-mm-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-full-mm-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "==========================================="
echo "LFM2-VL-450M Full Multimodal Training"
echo "Datasets: All available (PMC-VQA, MedTrinity 1&2, Medical imaging, LLaVA, Pixmo)"
echo "Configuration: 4 nodes x 4 GPUs = 16 GPUs"
echo "Start time: $(date)"
echo "==========================================="

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
export NCCL_DEBUG=WARN

MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
MASTER_PORT=29500

echo "Master node: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    export MASTER_ADDR=$MASTER_ADDR
    export MASTER_PORT=$MASTER_PORT
    export WORLD_SIZE=16
    export RANK=\$SLURM_PROCID
    export LOCAL_RANK=\$SLURM_LOCALID

    cd /users/anvar/meditron/experiments

    python /users/anvar/meditron/experiments/train_lfm2_vl_streaming.py
"

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
