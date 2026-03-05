#!/bin/bash
#SBATCH --job-name=eval-pmc_vqa-fast
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=02:00:00
#SBATCH --output=/users/anvar/meditron/reports/R-%x.%j.out
#SBATCH --error=/users/anvar/meditron/reports/R-%x.%j.err
#SBATCH -A a127

CHECKPOINT=${1:-"/capstor/store/cscs/swissai/a127/homes/anvar/models/exp1-pmcvqa-only-4096"}
OUTPUT_NAME=${2:-"exp1"}
LIMIT=${3:-2000}
OUTPUT_DIR="/users/anvar/meditron/evaluation/results/${OUTPUT_NAME}"

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "=========================================="
echo "PMC-VQA Fast Evaluation (limit=${LIMIT})"
echo "Checkpoint: ${CHECKPOINT}"
echo "Output: ${OUTPUT_DIR}"
echo "Date: $(date)"
echo "=========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    cd /users/anvar/meditron/evaluation/lmms-eval
    pip install loguru --quiet
    pip install -e . --quiet
    
    accelerate launch --num_processes=4 --main_process_port 12399 -m lmms_eval \
        --model llama_vision \
        --model_args pretrained=${CHECKPOINT} \
        --tasks pmc_vqa \
        --batch_size 1 \
        --limit ${LIMIT} \
        --log_samples \
        --output_path ${OUTPUT_DIR}
"

echo "=========================================="
echo "Evaluation complete: $(date)"
echo "=========================================="
