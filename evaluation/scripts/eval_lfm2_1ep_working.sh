#!/bin/bash
#SBATCH --job-name=eval-lfm2-1ep
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/users/anvar/meditron/evaluation/logs/eval-lfm2-1ep-%j.out
#SBATCH --error=/users/anvar/meditron/evaluation/logs/eval-lfm2-1ep-%j.err
#SBATCH -A a127
#SBATCH --partition=normal

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf

echo "==========================================="
echo "LFM2-VL-450M Evaluation (1 Full Epoch)"
echo "Model: lfm2-8datasets-1epoch"
echo "Training: 1.0 epoch completed (179,952 steps)"
echo "Datasets: 8 datasets, 5.7M samples"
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

    MODEL_PATH="/capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-8datasets-1epoch"
    OUTPUT_DIR="/users/anvar/meditron/evaluation/results/lfm2-8datasets-1epoch"

    mkdir -p ${OUTPUT_DIR}

    echo "==========================================="
    echo "Evaluating on all benchmarks..."
    echo "Using lfm2_vl model type (NO decord required)"
    echo "==========================================="

    python -m lmms_eval \
        --model lfm2_vl \
        --model_args pretrained=${MODEL_PATH} \
        --tasks gmai,slake,path_vqa,pmc_vqa \
        --batch_size 1 \
        --log_samples \
        --output_path ${OUTPUT_DIR}

    echo ""
    echo "==========================================="
    echo "Evaluation complete!"
    echo "==========================================="

    # Show results if available
    if [ -f ${OUTPUT_DIR}/results_*.json ]; then
        echo ""
        echo "Results preview:"
        cat ${OUTPUT_DIR}/results_*.json | python3 -m json.tool 2>/dev/null || cat ${OUTPUT_DIR}/results_*.json
    fi
'

echo "==========================================="
echo "Job complete: $(date)"
echo "Results saved to: /users/anvar/meditron/evaluation/results/lfm2-8datasets-1epoch"
echo "==========================================="
