#!/bin/bash
#SBATCH --job-name=lfm2-ext9-4n
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-ext9-4n-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-ext9-4n-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "==========================================="
echo "LFM2-VL-450M Extended Training (9 Datasets)"
echo "Base: Job3's 7 datasets (~660K)"
echo "Added: LLaVA-Instruct (624K) + Pixmo (101K)"
echo "Total: ~1.4M samples across 9 datasets"
echo "Hardware: 4 nodes × 4 GPUs = 16 GPUs"
echo "Date: $(date)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_NODELIST: $SLURM_NODELIST"
echo "==========================================="

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500

echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    export MASTER_ADDR=$MASTER_ADDR
    export MASTER_PORT=$MASTER_PORT
    export PYTHONPATH=\$HOME/.local/lib/python3.12/site-packages:\$PYTHONPATH
    
    cd /users/anvar/meditron/experiments
    
    # Job3's 7 datasets + 2 new datasets (LLaVA-Instruct, Pixmo)
    DATASETS=\"/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/PMC_VQA,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/BUSI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/ct2,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/iu_xray,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/COVID_US,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/DDTI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_pretrain_cleaned,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_instruct,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/pixmo_anything\"
    
    torchrun \\
        --nnodes=4 \\
        --nproc_per_node=4 \\
        --node_rank=\$SLURM_NODEID \\
        --master_addr=$MASTER_ADDR \\
        --master_port=$MASTER_PORT \\
        train_lfm2_vl_multi_v2.py \\
        --datasets \"\$DATASETS\" \\
        --output_dir /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-ext9-4n \\
        --max_steps 50000 \\
        --batch_size 2 \\
        --grad_accum 1 \\
        --lr 2e-5 \\
        --save_steps 500
"

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
