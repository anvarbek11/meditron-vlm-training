#!/bin/bash
#SBATCH --job-name=lfm2-job2-stream
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-job2-stream-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-job2-stream-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "==========================================="
echo "LFM2 Job 2: Medical datasets (no LLaVA-pretrain)"
echo "Using streaming dataset loading"
echo "Date: $(date)"
echo "==========================================="

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH
    
    cd /users/anvar/meditron/experiments
    
    DATASETS="/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/PMC_VQA,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/BUSI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/ct2,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/iu_xray,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/COVID_US,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/DDTI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_instruct"
    
    torchrun --nproc_per_node=4 train_lfm2_vl_streaming.py         --datasets "$DATASETS"         --output_dir /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-job2-stream         --max_steps 100000         --batch_size 2         --grad_accum 4         --lr 2e-5         --save_steps 500
'

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
