# LLaMA 3.2-11B-Vision Experiments

Training scripts and configurations for fine-tuning LLaMA 3.2-11B-Vision-Instruct on medical datasets.

## Directory Structure

- **configs/**: YAML configuration files for Axolotl
- **training_scripts/**: Initial training job submission scripts
- **resume_scripts/**: Checkpoint resume scripts (12-hour timeout workaround)

## Key Experiments

### exp2: PMC-VQA + MedTrinity-25M (Multi-Node - Failed)
- **Config**: `exp2_fresh_fixed.yaml`
- **Training**: `train_exp2_4nodes.sh`
- **Issue**: Low GPU efficiency (2.7%) on 16 nodes
- **Status**: Abandoned for 1-node approach

### exp3: PMC-VQA + MedTrinity-25M (1-Node, Medical-Only)
- **Config**: `exp3_fresh_fixed.yaml`
- **Training**: `train_exp3_1node_resume.sh`
- **Resume**: `resume_exp3_r*.sh` (currently at r9)
- **Purpose**: Medical-only baseline without anti-forgetting data
- **Status**: 67.4% complete (needs ~10 more resume cycles)

### exp4: Anti-Forgetting with 20% LLaVA
- **Config**: `exp4_16nodes_20pct.yaml`
- **Training**: `exp4_16nodes_20pct.sh`
- **Resume**: `resume_exp4_16n_r*.sh` (currently at r6)
- **Purpose**: Test if 20% LLaVA prevents catastrophic forgetting
- **Status**: 95.3% complete (finishing soon)

## Configuration Details

### Base Config (`base_config_4096.yaml`)
- **Base model**: `meta-llama/Llama-3.2-11B-Vision-Instruct`
- **Batch size**: 1 per device
- **Gradient accumulation**: 16 steps
- **Learning rate**: 2e-5
- **DeepSpeed**: ZeRO-3 (for 11B model)
- **Precision**: bf16

### Training Strategies
1. **Full fine-tuning**: All parameters trainable
2. **DeepSpeed ZeRO-3**: Memory-efficient distributed training
3. **Checkpoint-resume**: 12-hour timeout requires resume cycles
4. **PyTorch 2.6+ patch**: `torch.load(weights_only=False)` wrapper

## Usage

### Start Training
```bash
sbatch train_exp3_1node_resume.sh
```

### Resume from Checkpoint
```bash
sbatch resume_exp3_r9.sh  # Update checkpoint path as needed
```

### Monitor Progress
```bash
squeue -u anvar
tail -f /users/anvar/meditron/experiments/logs/exp3-*.out
```

## Important Notes

1. **12-Hour Timeout**: CSCS cluster limits jobs to 12 hours. Use resume scripts.
2. **Checkpoint Path**: Update `CHECKPOINT` variable in resume scripts
3. **PyTorch 2.6+**: Always use wrapper script for `torch.load` patch
4. **GPU Memory**: 11B model requires ~94 GiB, fits on Grace-Hopper GPUs

## Results

Will be updated after evaluation completes.
