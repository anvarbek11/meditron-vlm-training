#!/bin/bash
#SBATCH --job-name=lfm2-1ep-r1
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-1ep-r1-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-1ep-r1-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "=========================================="
echo "LFM2 Resume #1 from checkpoint-130000"
echo "Progress: 130,000 / 180,000 steps (72.2%)"
echo "Remaining: 50,000 steps (~4 hours)"
echo "Date: $(date)"
echo "=========================================="

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29600

echo "MASTER_ADDR: $MASTER_ADDR"

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONPATH=\$HOME/.local/lib/python3.12/site-packages:\$PYTHONPATH
    export MASTER_ADDR=$MASTER_ADDR
    export MASTER_PORT=$MASTER_PORT

    cd /users/anvar/meditron/experiments

    DATASETS='/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/PMC_VQA,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/BUSI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/ct2,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/iu_xray,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/COVID_US,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/DDTI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_instruct,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/medtrinity_conversations_1_formatted'

    CHECKPOINT=/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-8datasets-1epoch/checkpoint-130000

    echo \"Resuming from: \$CHECKPOINT\"
    echo \"Target: 1.0 epoch = ~180,000 steps\"
    echo \"Remaining: ~50,000 steps\"

    torchrun \
        --nnodes=4 \
        --nproc_per_node=4 \
        --node_rank=\$SLURM_NODEID \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        train_lfm2_vl_1epoch.py \
        --datasets \"\$DATASETS\" \
        --output_dir /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-8datasets-1epoch \
        --num_epochs 1.0 \
        --batch_size 2 \
        --grad_accum 1 \
        --lr 1e-4 \
        --save_steps 10000 \
        --resume_from_checkpoint \$CHECKPOINT
"

echo "=========================================="
echo "Training complete: $(date)"
echo "=========================================="
