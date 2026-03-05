#!/bin/bash
# Submit all LFM2-VL baseline evaluations
# Usage: ./eval_lfm2_vl_all.sh [model_name] [output_prefix]

MODEL="LiquidAI/LFM2-VL-450M"
OUTPUT_PREFIX="lfm2-vl-450m"

echo "==========================================="
echo "Submitting LFM2-VL Baseline Evaluations"
echo "Model: ${MODEL}"
echo "Output prefix: ${OUTPUT_PREFIX}"
echo "==========================================="

cd /users/anvar/meditron/evaluation

# Submit all benchmark evaluations
JOB_GMAI=$(sbatch --parsable eval_lfm2_vl_gmai.sh "${MODEL}" "${OUTPUT_PREFIX}")
echo "Submitted GMAI evaluation: Job ${JOB_GMAI}"

JOB_SLAKE=$(sbatch --parsable eval_lfm2_vl_slake.sh "${MODEL}" "${OUTPUT_PREFIX}")
echo "Submitted SLAKE evaluation: Job ${JOB_SLAKE}"

JOB_PATHVQA=$(sbatch --parsable eval_lfm2_vl_pathvqa.sh "${MODEL}" "${OUTPUT_PREFIX}")
echo "Submitted PathVQA evaluation: Job ${JOB_PATHVQA}"

JOB_PMCVQA=$(sbatch --parsable eval_lfm2_vl_pmcvqa.sh "${MODEL}" "${OUTPUT_PREFIX}")
echo "Submitted PMC-VQA evaluation: Job ${JOB_PMCVQA}"

echo "==========================================="
echo "All jobs submitted. Monitor with:"
echo "  squeue -u anvar"
echo "==========================================="
