#!/bin/bash
#SBATCH --job-name eval-medical-models
#SBATCH --chdir /users/anvar/meditron/evaluation
#SBATCH --output /users/anvar/meditron/reports/R-%x.%j.out
#SBATCH --error /users/anvar/meditron/reports/R-%x.%j.err
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --gres gpu:4
#SBATCH --cpus-per-task 72
#SBATCH --time 08:00:00
#SBATCH -A a127

# === Configuration ===
export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
MODEL_BASE="/capstor/store/cscs/swissai/a127/homes/anvar/models"
OUTPUT_DIR="/users/anvar/meditron/evaluation/results"
mkdir -p $OUTPUT_DIR

# Model to evaluate (passed as argument or default)
MODEL_NAME=${1:-"meditron-llama3-2-vision-BUSI-only"}
MODEL_PATH="$MODEL_BASE/$MODEL_NAME"

# Benchmarks to run
BENCHMARKS=${2:-"slake,path_vqa,pmc_vqa"}

echo "START TIME: $(date)"
echo "Model: $MODEL_NAME"
echo "Benchmarks: $BENCHMARKS"

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    cd /users/anvar/meditron/evaluation/lmms-eval
    pip install loguru --quiet
    pip install -e . --quiet
    
    accelerate launch --num_processes=4 --main_process_port 12399 -m lmms_eval \
        --model llama_vision \
        --model_args pretrained=$MODEL_PATH \
        --tasks $BENCHMARKS \
        --batch_size 1 \
        --log_samples \
        --output_path $OUTPUT_DIR/${MODEL_NAME}_eval
"

echo "END TIME: $(date)"
echo "Results: $OUTPUT_DIR/${MODEL_NAME}_eval"
