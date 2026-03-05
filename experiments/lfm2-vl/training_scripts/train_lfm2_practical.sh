#!/bin/bash
#SBATCH --job-name=lfm2-practical
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-practical-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-practical-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "==========================================="
echo "LFM2-VL Practical Training (9 datasets, excluding MedTrinity)"
echo "Datasets: PMC-VQA, 6 medical imaging, LLaVA-Instruct, Pixmo"
echo "Total: ~1.4M samples"
echo "4 nodes x 4 GPUs = 16 GPUs"
echo "Start: $(date)"
echo "==========================================="

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
export NCCL_DEBUG=WARN

MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
MASTER_PORT=29500

echo "Master: $MASTER_ADDR:$MASTER_PORT"

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    export MASTER_ADDR=$MASTER_ADDR
    export MASTER_PORT=$MASTER_PORT
    export PYTHONPATH=\$HOME/.local/lib/python3.12/site-packages:\$PYTHONPATH
    
    cd /users/anvar/meditron/experiments
    
    # Exclude MedTrinity-1 & MedTrinity-2 (10M samples) - too large for current approach
    # Include: PMC-VQA (61K), 6 medical (40K), LLaVA-Instruct (624K), LLaVA-Pretrain (558K), Pixmo (101K) = ~1.4M
    DATASETS=\"/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/PMC_VQA,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/BUSI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/ct2,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/iu_xray,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/COVID_US,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/DDTI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_instruct,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_pretrain_cleaned,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/pixmo_anything\"
    
    torchrun \\
        --nnodes=4 \\
        --nproc_per_node=4 \\
        --node_rank=\$SLURM_NODEID \\
        --master_addr=$MASTER_ADDR \\
        --master_port=$MASTER_PORT \\
        train_lfm2_vl_multi_v2.py \\
        --datasets \"\$DATASETS\" \\
        --output_dir /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-practical \\
        --max_steps 50000 \\
        --batch_size 2 \\
        --grad_accum 1 \\
        --lr 2e-5 \\
        --save_steps 500
"

echo "==========================================="
echo "Complete: $(date)"
echo "==========================================="
