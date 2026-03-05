#!/bin/bash
#SBATCH --job-name eval-meditron-medical
#SBATCH --chdir /users/anvar/meditron/evaluation
#SBATCH --output /users/anvar/meditron/reports/R-%x.%j.out
#SBATCH --error /users/anvar/meditron/reports/R-%x.%j.err
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --gres gpu:4
#SBATCH --cpus-per-task 72
#SBATCH --time 04:00:00
#SBATCH -A a127

# === Environment Setup ===
export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

# Path to your trained BUSI model
MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/meditron-llama3-2-vision-BUSI-only"

# Output directory for results
OUTPUT_DIR="/users/anvar/meditron/evaluation/results"
mkdir -p $OUTPUT_DIR

echo "START TIME: $(date)"
echo "Evaluating model: $MODEL_PATH"
echo "Running MEDICAL IMAGING benchmarks: pmc_vqa, path_vqa"

# Use srun with axolotl container environment
SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    cd /users/anvar/meditron/evaluation/lmms-eval
    
    # Install required dependencies
    pip install loguru --quiet
    pip install -e . --quiet
    
    # Run medical imaging evaluation
    accelerate launch --num_processes=4 --main_process_port 12399 -m lmms_eval \
        --model llama_vision \
        --model_args pretrained=$MODEL_PATH \
        --tasks pmc_vqa,path_vqa \
        --batch_size 1 \
        --log_samples \
        --output_path $OUTPUT_DIR/meditron_medical_eval
"

echo "END TIME: $(date)"
echo "Results saved to: $OUTPUT_DIR/meditron_medical_eval"
