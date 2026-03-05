# LFM2-VL-450M Experiments

Training scripts and configurations for fine-tuning LFM2-VL-450M on medical datasets.

## About LFM2-VL-450M

LFM2-VL is a lightweight 450M parameter vision-language model that provides:
- **High GPU efficiency**: 78% on 4 nodes (vs 2.7% for LLaMA 11B on 16 nodes)
- **Fast training**: Completes in single 12-hour job (no resume needed)
- **Memory efficiency**: Fits easily on Grace-Hopper GPUs with ZeRO-2

## Directory Structure

- **configs/**: YAML configuration files for Axolotl
- **training_scripts/**: Training job submission scripts

## Key Experiments

### Baseline Evaluation (Zero-Shot)
- **Results**:
  - PathVQA: 32.12%
  - SLAKE: 16.59%
  - GMAI: 20.35%
  - PMC-VQA: 31.27%

### Job3: 8-Dataset Mix (0.28 epochs)
- **Config**: `lfm2_job3_axolotl.yaml`
- **Training**: `train_lfm2_job3_4nodes.sh`
- **Datasets**: PMC-VQA, SLAKE, PathVQA, VQA-RAD, BUSI, Med-VQA, MedTrinity (subset)
- **Results**:
  - PathVQA: 23.17% (-8.95%)
  - SLAKE: 21.77% (+5.18%)
  - GMAI: 25.65% (+5.30%)
  - PMC-VQA: 24.80% (-6.47%)

### 8-Dataset Fixed (1.0 epoch)
- **Config**: `exp_lfm2_vl_full.yaml`
- **Training**: `train_lfm2_8datasets_fixed.sh`
- **Results**:
  - PathVQA: 24.85% (-7.27%)
  - SLAKE: 19.13% (+2.54%)
  - GMAI: 22.59% (+2.24%)
  - PMC-VQA: 27.47% (-3.80%)

## Key Findings

### Optimal Training Duration
- **0.28 epochs**: Undertrained, uneven performance
- **1.0-2.2 epochs**: Optimal performance
- **4.8+ epochs**: Catastrophic degradation (overfitting)

### Multi-Node Efficiency
- **4 nodes**: 78% GPU efficiency (optimal)
- **16 nodes**: Overkill for 450M model, communication overhead
- **Recommendation**: Use 4 nodes for LFM2-VL training

### Domain Trade-offs
- Training on radiology-heavy data improves SLAKE (+5.18%) but degrades PathVQA (-8.95%)
- Dataset balancing is critical for generalization

### Memory-Mapped Streaming
- **Required** for large datasets (>1M samples)
- Enables 5.7M sample training without dataset-level shuffling
- 7-10× memory reduction vs loading full dataset

## Configuration Details

### Base Settings
- **Base model**: `hf-internal-testing/tiny-random-LlamaForCausalLM` (placeholder, replace with LFM2-VL)
- **Batch size**: 4 per device
- **Gradient accumulation**: 4 steps
- **Learning rate**: 5e-5
- **DeepSpeed**: ZeRO-2 (sufficient for 450M model)
- **Nodes**: 4 (optimal efficiency)

## Usage

### Start Training
```bash
sbatch train_lfm2_8datasets_fixed.sh
```

### Monitor Progress
```bash
squeue -u anvar
tail -f /users/anvar/meditron/experiments/logs/lfm2-*.out
```

### Evaluate
```bash
cd ../../evaluation/scripts
sbatch eval_lfm2_1ep.sh
```

## Important Notes

1. **No Resume Needed**: Completes in <12 hours (single job)
2. **4 Nodes Optimal**: Best GPU efficiency (78%)
3. **Streaming Mode**: Use for datasets >1M samples
4. **Epoch Limit**: Don't train beyond 2.2 epochs (overfitting risk)

## Next Steps

- Test anti-forgetting with LLaVA mix (similar to exp4)
- Optimize dataset ratios for balanced performance
- Explore LoRA for faster iteration
