#!/bin/bash
#SBATCH --job-name=eval-gemma3n
#SBATCH --account=a127
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --partition=normal
#SBATCH --constraint=gpu

# Note: NOT setting PYTHONNOUSERSITE=1 to allow decord from user site-packages
export NCCL_DEBUG=INFO

MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/gemma3n-pmcvqa-full-4nodes"

cd /users/anvar/meditron/evaluation

srun bash -c "
    source /users/anvar/miniconda3/bin/activate lmms-eval
    
    # Ensure decord is installed
    pip install --user decord || true
    
    # Run evaluation on all 4 benchmarks
    for TASK in gmai_mmmu pathvqa pmc_vqa slake; do
        echo \"Evaluating \${TASK}...\"
        lmms_eval --model gemma3n \
            --model_args pretrained=${MODEL_PATH} \
            --tasks \${TASK} \
            --batch_size 1 \
            --output_path /capstor/store/cscs/swissai/a127/homes/anvar/meditron/evaluation/results/ \
            --log_samples
    done
"
