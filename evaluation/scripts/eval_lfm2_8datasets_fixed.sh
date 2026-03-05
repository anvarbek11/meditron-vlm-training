#!/bin/bash
#SBATCH --job-name=eval-lfm2-8ds
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/users/anvar/meditron/reports/R-%x.%j.out
#SBATCH --error=/users/anvar/meditron/reports/R-%x.%j.err
#SBATCH -A a127

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "==========================================="
echo "LFM2 8-Dataset Model - Full Evaluation"
echo "Model: lfm2-8datasets-fixed (50K steps, 0.28 epochs)"
echo "Datasets: PMC-VQA + BUSI + ct2 + iu_xray + COVID_US + DDTI + LLaVA + MedTrinity (5.7M samples)"
echo "Benchmarks: GMAI, SLAKE, PathVQA, PMC-VQA"
echo "Date: $(date)"
echo "==========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A a127 --environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c '
    cd /users/anvar/meditron/evaluation/lmms-eval

    echo "Installing dependencies..."
    pip install --user --upgrade git+https://github.com/huggingface/transformers.git --quiet
    pip install --user --upgrade mistral_common pillow loguru --quiet
    pip install -e . --quiet

    export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH

    MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-8datasets-fixed"
    OUTPUT_DIR="/users/anvar/meditron/evaluation/results/lfm2-8datasets-fixed"

    mkdir -p ${OUTPUT_DIR}

    echo "==========================================="
    echo "Evaluating on all benchmarks..."
    echo "==========================================="

    python -m lmms_eval \
        --model lfm2_vl \
        --model_args pretrained=${MODEL_PATH} \
        --tasks gmai,slake,path_vqa,pmc_vqa \
        --batch_size 1 \
        --log_samples \
        --output_path ${OUTPUT_DIR}
'

echo "==========================================="
echo "Evaluation complete: $(date)"
echo "Results saved to: /users/anvar/meditron/evaluation/results/lfm2-8datasets-fixed"
echo "==========================================="
