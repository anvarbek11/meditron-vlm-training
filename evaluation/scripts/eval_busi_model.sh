#!/bin/bash
#SBATCH --job-name eval-busi-vision
#SBATCH --chdir /users/anvar/meditron/evaluation
#SBATCH --output /users/anvar/meditron/reports/R-%x.%j.out
#SBATCH --error /users/anvar/meditron/reports/R-%x.%j.err
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --gres gpu:4
#SBATCH --cpus-per-task 72
#SBATCH --time 02:00:00
#SBATCH -A a127

# === Environment Setup ===
export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
export PATH="$HOME/.local/bin:$PATH"

# Path to your trained BUSI model
MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/meditron-llama3-2-vision-BUSI-only"

# Output directory for results
OUTPUT_DIR="/users/anvar/meditron/evaluation/results"
mkdir -p $OUTPUT_DIR

echo "START TIME: $(date)"
echo "Evaluating model: $MODEL_PATH"

cd /users/anvar/meditron/evaluation/lmms-eval

# Install decord from source if needed
pip install --no-cache-dir decord || echo "decord install failed, continuing..."

# === Evaluation using uv run ===
uv run accelerate launch --num_processes=4 --main_process_port 12399 -m lmms_eval \
    --model llama_vision \
    --model_args pretrained=$MODEL_PATH \
    --tasks ai2d \
    --batch_size 1 \
    --log_samples \
    --output_path $OUTPUT_DIR/busi_model_ai2d

echo "END TIME: $(date)"
echo "Results saved to: $OUTPUT_DIR/busi_model_ai2d"
