#!/bin/bash
#SBATCH --job-name=lfm2-full-resume3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-full-resume3-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-full-resume3-%j.err
#SBATCH -A a127

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "==========================================="
echo "LFM2-VL-450M Full - Resume from checkpoint-89000"
echo "Date: $(date)"
echo "==========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    pip install --user --upgrade git+https://github.com/huggingface/transformers.git --quiet
    pip install --user --upgrade mistral_common accelerate --quiet
    export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH
    
    cd /users/anvar/meditron/experiments
    
    torchrun --nproc_per_node=4 train_lfm2_vl_custom.py \
        --dataset /capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/PMC_VQA \
        --output_dir /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-vl-450m-full \
        --max_steps 100000 \
        --batch_size 1 \
        --grad_accum 8 \
        --lr 2e-5 \
        --resume_from_checkpoint /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-vl-450m-full/checkpoint-89000
'

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
