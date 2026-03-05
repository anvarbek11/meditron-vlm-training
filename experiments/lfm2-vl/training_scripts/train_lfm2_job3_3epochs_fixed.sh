#!/bin/bash
#SBATCH --job-name=lfm2-job3-3ep
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-job3-3epochs-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-job3-3epochs-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "=========================================""
echo "LFM2 Job 3: 3-epoch sweet spot training"
echo "Resume from checkpoint-25000 (1.21 ep) → 3.0 epochs"
echo "Date: $(date)"
echo "=========================================""

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500

echo "MASTER_ADDR: $MASTER_ADDR"

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONPATH=\$HOME/.local/lib/python3.12/site-packages:\$PYTHONPATH
    export MASTER_ADDR=
    export MASTER_PORT=
    
    cd /users/anvar/meditron/experiments
    
    # Same 7 datasets as job3
    DATASETS='/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/PMC_VQA,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/BUSI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/ct2,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/iu_xray,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/COVID_US,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/DDTI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_instruct'
    
    # Resume from job3 checkpoint and train to 62000 steps (3 epochs total)
    # 1.21 epochs = 25000 steps, so 3 epochs = 62000 steps
    torchrun \\
        --nnodes=4 \\
        --nproc_per_node=4 \\
        --node_rank=\$SLURM_NODEID \\
        --master_addr= \\
        --master_port= \\
        train_lfm2_vl_streaming.py \\
        --datasets \"\$DATASETS\" \\
        --output_dir /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-job3-3epochs \\
        --resume_from_checkpoint /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-job3-4nodes/checkpoint-25000 \\
        --max_steps 62000 \\
        --batch_size 2 \\
        --grad_accum 1 \\
        --lr 1e-4 \\
        --save_steps 5000
"

echo "=========================================""
echo "Training complete: $(date)"
echo "=========================================""
