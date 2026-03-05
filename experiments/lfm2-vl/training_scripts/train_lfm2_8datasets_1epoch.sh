#!/bin/bash
#SBATCH --job-name=lfm2-8ds-1ep
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-8ds-1ep-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-8ds-1ep-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "=========================================="
echo "LFM2-VL-450M: 8 Datasets Training (1 FULL EPOCH)"
echo "Previous run: 50K steps = 0.28 epochs in 4 hours"
echo "This run: 1.0 epoch = ~180K steps, ETA ~14-15 hours"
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

    # 8 Datasets Configuration:
    # Original 7 from job3 + medtrinity_conversations_1 (partial, 10%)
    DATASETS='/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/PMC_VQA,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/BUSI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/ct2,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/iu_xray,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/COVID_US,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/DDTI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_instruct,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/medtrinity_conversations_1_formatted'

    echo \"Training with 8 datasets for 1 FULL EPOCH\"
    echo \"Dataset size: ~5.7M samples\"
    echo \"Expected steps: ~180,000 steps\"
    echo \"ETA: 14-15 hours (may need 2 jobs)\"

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
        --save_steps 10000
"

echo "=========================================="
echo "Training complete: $(date)"
echo "=========================================="
