# Meditron VLM Training System

## Overview
Multi-experiment training system for LLaMA 3.2 Vision on 16 nodes (64 GPUs).

## Directory Structure
```
experiments/
├── README.md                     # This file
├── base_config_4096.yaml         # Base config template (4096 seq len)
├── deepspeed_zero3_64gpu.json    # DeepSpeed config for 64 GPUs
├── exp1_pmcvqa_only.yaml         # Phase 1: PMC-VQA only
├── exp2_pmcvqa_medtrinity.yaml   # Phase 2: PMC-VQA + MedTrinity
├── exp3_pmcvqa_medtrinity_llava.yaml  # Phase 3: + LLaVA (anti-forgetting)
├── exp4_full_multimodal.yaml     # Phase 4: Full medical mix
├── train_16nodes.sh              # 16-node training script
├── submit_all_experiments.sh     # Submit all 4 phases
├── submit_single.sh              # Submit single experiment
├── submit_eval.sh                # Submit evaluation job
├── evaluate_model.py             # Evaluation with bee problem detection
├── param_sweep.py                # Parameter sweep framework
├── monitor_jobs.sh               # Monitor running jobs
├── logs/                         # Job output logs
└── sweep_configs/                # Generated sweep configs
```

## Quick Start

### 1. Submit All Experiments (Phases 1-4)
```bash
./submit_all_experiments.sh
```

### 2. Submit Single Experiment
```bash
./submit_single.sh exp1_pmcvqa_only.yaml
```

### 3. Monitor Jobs
```bash
./monitor_jobs.sh
squeue -u anvar
```

### 4. Evaluate a Checkpoint
```bash
MODEL_PATH=/path/to/checkpoint sbatch submit_eval.sh
```

### 5. Run Parameter Sweep
```bash
# Preview sweep (dry run)
python param_sweep.py --dry-run

# Run sweep with custom parameters
python param_sweep.py --lr 1e-5 2e-5 --epochs 1 2 --datasets pmcvqa_only pmcvqa_medtrinity
```

## Key Settings

| Parameter | Value | Notes |
|-----------|-------|-------|
| Sequence Length | 4096 | Increased from 2048 |
| Nodes | 16 | 64 GPUs total |
| GPUs per Node | 4 | |
| Learning Rate | 1e-5 | Conservative for full FT |
| Epochs | 1 | Start with 1, increase if needed |
| Batch Size | 1 per GPU | With grad accum = 4 |
| DeepSpeed | ZeRO-3 | For 64 GPU distributed |

## Experiment Phases

1. **exp1**: PMC-VQA only (baseline)
2. **exp2**: PMC-VQA + MedTrinity
3. **exp3**: PMC-VQA + MedTrinity + LLaVA (anti-forgetting)
4. **exp4**: Full multimodal (all medical + general)

## Evaluation

The evaluation script tests for the "bee problem" (medical hallucinations on general images):
- Checks if model correctly identifies non-medical images
- Detects if model outputs medical terms for general images
- Returns hallucination rate

**CRITICAL**: If hallucination rate > 20%, the model may be overfitting to medical domain.

## Outputs

Models saved to:
`/capstor/store/cscs/swissai/a127/homes/anvar/models/exp{1-4}-...`

Logs saved to:
`/users/anvar/meditron/experiments/logs/`

## Troubleshooting

### Job fails immediately
- Check logs in `logs/` directory
- Verify conda environment: `conda activate axolotl`
- Check SLURM allocation: `squeue -u anvar`

### Out of memory
- Reduce micro_batch_size to 1
- Enable gradient_checkpointing (already enabled)
- Try ZeRO-2 instead of ZeRO-3

### Training is slow
- Check GPU utilization: `nvidia-smi`
- Verify multi-node communication (NCCL logs)
