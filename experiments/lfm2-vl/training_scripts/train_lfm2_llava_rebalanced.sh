#!/bin/bash
#SBATCH --job-name=lfm2-llava-rb
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-llava-rebalanced-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-llava-rebalanced-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "=========================================="
echo "LFM2 LLaVA-Rebalanced: 4 high-quality datasets"
echo "PMC-VQA + MedTrinity (1,2) + LLaVA-Instruct"
echo "Date: $(date)"
echo "=========================================="

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29501

echo "MASTER_ADDR: $MASTER_ADDR"

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONPATH=\$HOME/.local/lib/python3.12/site-packages:\$PYTHONPATH
    export MASTER_ADDR=$MASTER_ADDR
    export MASTER_PORT=$MASTER_PORT
    
    cd /users/anvar/meditron/experiments
    
    DATASETS='/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/PMC_VQA,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/medtrinity_conversations_1_formatted,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/medtrinity_conversations_2_formatted,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_instruct'
    
    torchrun \
        --nnodes=4 \
        --nproc_per_node=4 \
        --node_rank=\$SLURM_NODEID \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        train_lfm2_vl_streaming.py \
        --datasets \"\$DATASETS\" \
        --output_dir /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-llava-rebalanced \
        --max_steps 80000 \
        --batch_size 2 \
        --grad_accum 1 \
        --lr 1e-4 \
        --save_steps 5000
"

echo "=========================================="
echo "Training complete: $(date)"
echo "=========================================="
