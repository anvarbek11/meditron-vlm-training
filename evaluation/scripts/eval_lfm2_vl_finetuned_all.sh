#!/bin/bash
#SBATCH --job-name=eval-lfm2-ft-all
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=06:00:00
#SBATCH --output=/users/anvar/meditron/reports/R-%x.%j.out
#SBATCH --error=/users/anvar/meditron/reports/R-%x.%j.err
#SBATCH -A a127

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

FINETUNED_MODEL="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-vl-450m-pmcvqa"

echo "==========================================="
echo "LFM2-VL Fine-tuned Evaluation - All Benchmarks"
echo "Model: $FINETUNED_MODEL"
echo "Date: $(date)"
echo "==========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    cd /users/anvar/meditron/evaluation/lmms-eval
    
    pip install --user --upgrade git+https://github.com/huggingface/transformers.git --quiet
    pip install --user --upgrade mistral_common pillow loguru --quiet
    pip install -e . --quiet
    
    export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH
    
    FINETUNED_MODEL="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-vl-450m-pmcvqa"
    
    echo "=== Evaluating SLAKE ==="
    python -m lmms_eval \
        --model lfm2_vl \
        --model_args pretrained=$FINETUNED_MODEL \
        --tasks slake \
        --batch_size 1 \
        --log_samples \
        --output_path /users/anvar/meditron/evaluation/results/lfm2-vl-450m-finetuned
    
    echo "=== Evaluating GMAI ==="
    python -m lmms_eval \
        --model lfm2_vl \
        --model_args pretrained=$FINETUNED_MODEL \
        --tasks gmai \
        --batch_size 1 \
        --log_samples \
        --output_path /users/anvar/meditron/evaluation/results/lfm2-vl-450m-finetuned
    
    echo "=== Evaluating PathVQA ==="
    python -m lmms_eval \
        --model lfm2_vl \
        --model_args pretrained=$FINETUNED_MODEL \
        --tasks path_vqa \
        --batch_size 1 \
        --log_samples \
        --output_path /users/anvar/meditron/evaluation/results/lfm2-vl-450m-finetuned
    
    echo "=== Evaluating PMC-VQA ==="
    python -m lmms_eval \
        --model lfm2_vl \
        --model_args pretrained=$FINETUNED_MODEL \
        --tasks pmc_vqa \
        --batch_size 1 \
        --log_samples \
        --output_path /users/anvar/meditron/evaluation/results/lfm2-vl-450m-finetuned
'

echo "==========================================="
echo "All evaluations complete: $(date)"
echo "==========================================="
