#!/bin/bash
#SBATCH --job-name=eval-lfm2-full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=06:00:00
#SBATCH --output=/users/anvar/meditron/experiments/logs/%x-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/%x-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-vl-450m-full"
OUTPUT_DIR="/users/anvar/meditron/evaluation/results/lfm2-vl-450m-full"

echo "==========================================="
echo "LFM2-VL-450M Full Training Evaluation"
echo "Model: $MODEL_PATH"
echo "Date: $(date)"
echo "==========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    cd /users/anvar/meditron/evaluation/lmms-eval
    
    pip install --user --upgrade git+https://github.com/huggingface/transformers.git --quiet
    pip install --user --upgrade mistral_common pillow loguru --quiet
    pip install -e . --quiet
    
    export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH
    
    MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-vl-450m-full"
    OUTPUT_DIR="/users/anvar/meditron/evaluation/results/lfm2-vl-450m-full"
    mkdir -p $OUTPUT_DIR
    
    echo "=== Evaluating SLAKE ==="
    python -m lmms_eval         --model lfm2_vl         --model_args pretrained=$MODEL_PATH         --tasks slake         --batch_size 1         --log_samples         --output_path $OUTPUT_DIR
    
    echo "=== Evaluating GMAI ==="
    python -m lmms_eval         --model lfm2_vl         --model_args pretrained=$MODEL_PATH         --tasks gmai         --batch_size 1         --log_samples         --output_path $OUTPUT_DIR
    
    echo "=== Evaluating PathVQA ==="
    python -m lmms_eval         --model lfm2_vl         --model_args pretrained=$MODEL_PATH         --tasks path_vqa         --batch_size 1         --log_samples         --output_path $OUTPUT_DIR
    
    echo "=== Evaluating PMC-VQA ==="
    python -m lmms_eval         --model lfm2_vl         --model_args pretrained=$MODEL_PATH         --tasks pmc_vqa         --batch_size 1         --log_samples         --output_path $OUTPUT_DIR
'

echo "==========================================="
echo "All evaluations complete: $(date)"
echo "==========================================="
