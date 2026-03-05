#!/bin/bash
#SBATCH --job-name=eval-exp3-medical-only
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=450G
#SBATCH --gres=gpu:4
#SBATCH --time=06:00:00
#SBATCH --output=/users/anvar/meditron/logs/eval-exp3-medical-only-%j.out
#SBATCH --error=/users/anvar/meditron/logs/eval-exp3-medical-only-%j.err
#SBATCH --environment=/users/anvar/.edf/axolotl_latest.toml

# Evaluate exp3: LLaMA 3.2-11B-Vision fine-tuned on PMC+MedTrinity-25M (medical-only)
# This will complete after ~10 more resume cycles (currently at 67.4%)
MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/exp3-fresh-1node-fixed"
OUTPUT_DIR="/users/anvar/meditron/results/exp3-medical-only"

mkdir -p ${OUTPUT_DIR}
mkdir -p /users/anvar/meditron/logs

echo "=========================================="
echo "exp3 Medical-Only Evaluation"
echo "Model: PMC-VQA + MedTrinity-25M (no anti-forgetting data)"
echo "Path: ${MODEL_PATH}"
echo "Date: $(date)"
echo "=========================================="

accelerate launch --num_processes=4 --main_process_port 12399 -m lmms_eval \
    --model llama_vision \
    --model_args pretrained=${MODEL_PATH} \
    --tasks gmai,slake,path_vqa,pmc_vqa \
    --batch_size 1 \
    --output_path ${OUTPUT_DIR} \
    --log_samples

echo "=========================================="
echo "exp3 evaluation complete: $(date)"
echo "Results saved to: ${OUTPUT_DIR}"
echo "=========================================="
