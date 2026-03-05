#!/bin/bash
#SBATCH --job-name=eval-baseline
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=450G
#SBATCH --gres=gpu:4
#SBATCH --time=06:00:00
#SBATCH --output=/users/anvar/meditron/logs/eval-baseline-%j.out
#SBATCH --error=/users/anvar/meditron/logs/eval-baseline-%j.err
#SBATCH --environment=/users/anvar/.edf/axolotl_latest.toml

# Evaluate original LLaMA 3.2-11B-Vision-Instruct (baseline)
OUTPUT_DIR="/users/anvar/meditron/results/baseline-llama32"

mkdir -p ${OUTPUT_DIR}
mkdir -p /users/anvar/meditron/logs

echo "=========================================="
echo "Baseline Evaluation: LLaMA 3.2-11B-Vision-Instruct"
echo "Date: $(date)"
echo "=========================================="

accelerate launch --num_processes=4 --main_process_port 12399 -m lmms_eval \
    --model llama_vision \
    --model_args pretrained=meta-llama/Llama-3.2-11B-Vision-Instruct \
    --tasks gmai,slake,path_vqa,pmc_vqa \
    --batch_size 1 \
    --output_path ${OUTPUT_DIR} \
    --log_samples

echo "=========================================="
echo "Baseline evaluation complete: $(date)"
echo "Results saved to: ${OUTPUT_DIR}"
echo "=========================================="
