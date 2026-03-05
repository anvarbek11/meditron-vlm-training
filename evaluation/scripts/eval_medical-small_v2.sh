#!/bin/bash
#SBATCH --job-name eval-medical-small-v2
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
MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/meditron-llama3-2-vision-medical-small"
OUTPUT_DIR="/users/anvar/meditron/evaluation/results"
mkdir -p $OUTPUT_DIR

echo "START TIME: $(date)"
echo "Model: medical-small"
echo "Benchmarks: pmc_vqa, path_vqa, ai2d (skipping slake due to image issues)"

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    cd /users/anvar/meditron/evaluation/lmms-eval
    pip install loguru --quiet
    pip install -e . --quiet
    
    # Run benchmarks (excluding slake)
    accelerate launch --num_processes=4 --main_process_port 12399 -m lmms_eval \
        --model llama_vision \
        --model_args pretrained=$MODEL_PATH \
        --tasks pmc_vqa,path_vqa,ai2d \
        --batch_size 1 \
        --log_samples \
        --output_path $OUTPUT_DIR/meditron-medical-small_eval_v2
"

echo "END TIME: $(date)"
echo "Results: $OUTPUT_DIR/meditron-medical-small_eval_v2"
