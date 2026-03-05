#!/bin/bash
#SBATCH --job-name eval-base-llama
#SBATCH --chdir /users/anvar/meditron/evaluation
#SBATCH --output /users/anvar/meditron/reports/R-%x.%j.out
#SBATCH --error /users/anvar/meditron/reports/R-%x.%j.err
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --gres gpu:4
#SBATCH --cpus-per-task 72
#SBATCH --time 06:00:00
#SBATCH -A a127

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
MODEL_PATH="alpindale/Llama-3.2-11B-Vision-Instruct"
OUTPUT_DIR="/users/anvar/meditron/evaluation/results"
mkdir -p $OUTPUT_DIR

echo "START TIME: $(date)"
echo "Model: BASE LLaMA 3.2-Vision (no fine-tuning)"
echo "Benchmarks: pmc_vqa, path_vqa, ai2d"

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    cd /users/anvar/meditron/evaluation/lmms-eval
    pip install loguru --quiet
    pip install -e . --quiet
    
    accelerate launch --num_processes=4 --main_process_port 12399 -m lmms_eval \
        --model llama_vision \
        --model_args pretrained=$MODEL_PATH \
        --tasks pmc_vqa,path_vqa,ai2d \
        --batch_size 1 \
        --log_samples \
        --output_path $OUTPUT_DIR/base-llama-3.2-vision
"

echo "END TIME: $(date)"
echo "Results: $OUTPUT_DIR/base-llama-3.2-vision"
