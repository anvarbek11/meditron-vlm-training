#!/bin/bash
#SBATCH --job-name=lfm2-job2-expanded
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-job2-expanded-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-job2-expanded-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
DATASET_BASE=/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset

echo "==========================================="
echo "JOB 2: LFM2-VL-450M Expanded Datasets"
echo "Datasets: PMC-VQA, BUSI, CT2, IU-XRay, COVID-US, DDTI, LLaVA-Pretrain"
echo "Nodes: 1 (4 GPUs)"
echo "Date: $(date)"
echo "==========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    pip install --user --upgrade git+https://github.com/huggingface/transformers.git --quiet
    pip install --user --upgrade mistral_common accelerate --quiet
    export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH
    
    cd /users/anvar/meditron/experiments
    
    DATASETS="/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/PMC_VQA,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/BUSI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/ct2,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/iu_xray,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/COVID_US,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/DDTI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_pretrain_cleaned"
    
    torchrun --nproc_per_node=4 train_lfm2_vl_multi.py         --datasets "$DATASETS"         --output_dir /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-job2-expanded         --max_steps 100000         --batch_size 2         --grad_accum 4         --lr 2e-5         --save_steps 500
'

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
