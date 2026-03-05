#!/bin/bash
# Copy LLaMA 3.2 configs
scp clariden:/users/anvar/meditron/experiments/exp{2,3,4}_*.yaml experiments/llama3.2/configs/
scp clariden:/users/anvar/meditron/experiments/base_config_4096.yaml experiments/llama3.2/configs/

# Copy LLaMA 3.2 training scripts
scp clariden:/users/anvar/meditron/experiments/train_exp{2,3}_*.sh experiments/llama3.2/training_scripts/
scp clariden:/users/anvar/meditron/experiments/exp4_*.sh experiments/llama3.2/training_scripts/

# Copy LLaMA 3.2 resume scripts
scp clariden:/users/anvar/meditron/experiments/resume_exp{2,3,4}_*.sh experiments/llama3.2/resume_scripts/

# Copy LFM2-VL configs
scp clariden:/users/anvar/meditron/experiments/lfm2_*.yaml experiments/lfm2-vl/configs/
scp clariden:/users/anvar/meditron/experiments/exp_lfm2_*.yaml experiments/lfm2-vl/configs/

# Copy LFM2-VL training scripts
scp clariden:/users/anvar/meditron/experiments/train_lfm2_*.sh experiments/lfm2-vl/training_scripts/
scp clariden:/users/anvar/meditron/experiments/lfm2-*.sh experiments/lfm2-vl/training_scripts/
scp clariden:/users/anvar/meditron/experiments/resume_lfm2_*.sh experiments/lfm2-vl/training_scripts/

# Copy Gemma3n configs (for reference)
scp clariden:/users/anvar/meditron/experiments/gemma3n_*.yaml experiments/gemma3n/configs/

# Copy Gemma3n training scripts
scp clariden:/users/anvar/meditron/experiments/train_gemma3n_*.sh experiments/gemma3n/training_scripts/

# Copy DeepSpeed configs
scp clariden:/users/anvar/meditron/experiments/deepspeed_*.json utils/deepspeed_configs/

# Copy evaluation scripts
scp clariden:/users/anvar/meditron/evaluation/eval_*.sh evaluation/scripts/
scp clariden:/users/anvar/meditron/evaluation/compare_models.py evaluation/tools/
scp clariden:/users/anvar/meditron/evaluation/EVALUATION_GUIDE.md evaluation/

# Copy documentation
scp clariden:/users/anvar/meditron/experiments/DATASET_STRATEGY.md experiments/docs/
scp clariden:/users/anvar/meditron/experiments/EXP5C_DOCUMENTATION.md experiments/docs/
scp clariden:/users/anvar/meditron/experiments/README.md experiments/docs/EXPERIMENTS_README.md

# Copy monitoring scripts
scp clariden:/users/anvar/meditron/experiments/monitor_jobs.sh utils/monitoring/

echo "✅ All files copied successfully!"
