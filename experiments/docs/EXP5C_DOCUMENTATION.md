# EXPERIMENT 5C: High-Quality Training

## Overview
**Goal**: Train LLaMA 3.2-11B-Vision on curated medical + general vision data for optimal benchmark performance

**Key Innovation**: Use 4 nodes (sweet spot efficiency) with larger batch sizes and 1 full epoch for clear, stable training

---

## Configuration Summary

### Resources
- **Nodes**: 4
- **GPUs**: 16 total (4 per node)
- **Training duration**: 1 FULL EPOCH (no confusing steps!)
- **Expected time**: 5-7 days (with 12h job limit = 10-14 resume jobs)

### Training Parameters
- **Batch size per GPU**: 4
- **Gradient accumulation**: 2
- **Effective batch size**: 128 (4 × 4 GPUs × 2 accum × 4 nodes)
- **Learning rate**: 5e-6 (lower = more stable)
- **LR scheduler**: Cosine with 15% warmup
- **Precision**: BF16 + TF32
- **Optimizer**: AdamW 8-bit
- **DeepSpeed**: ZeRO-2 (faster than ZeRO-3 for 4 nodes)

---

## Dataset Composition

### Total: ~5.7M samples

#### Medical Data (~90%, 5.05M samples)
1. **PMC-VQA**: 61,041 samples
   - PubMed Central medical image Q&A

2. **MedTrinity 1+2 (50%)**: ~5,032,522 samples
   - Large-scale medical conversations & imaging
   - Using 50% shard (better than 20% in exp4)

3. **Small Medical Datasets**: ~35,000 samples
   - iu_xray: 2,964 (chest X-rays)
   - COVID_US: 30,101 (COVID ultrasound)
   - DDTI: 347 (dermatology)
   - BUSI: 773 (breast ultrasound)

#### General Vision Data (~10%, 650K samples)
4. **LLaVA-Instruct (full)**: ~624,252 samples
   - General vision-language instruction data
   - Anti-forgetting: prevents catastrophic forgetting of general vision

---

## Why This Configuration?

### 1. **4 Nodes = Efficiency Sweet Spot**
- **16 nodes**: 2.7% GPU efficiency ❌
- **1 node**: 100% GPU efficiency ✅ but slow
- **4 nodes**: Expected 30-40% efficiency ✅ faster

### 2. **Larger Batch Size (128) = Better Training**
- More stable gradients
- Better convergence
- Reduces noise in updates

### 3. **1 Full Epoch = Clear Goal**
- No confusion about "how many steps?"
- Everyone understands "1 epoch"
- Sees all 5.7M samples exactly once

### 4. **50% MedTrinity (vs 20%)**
- More medical data exposure
- Better medical knowledge
- Still balanced with general vision

### 5. **Lower Learning Rate (5e-6)**
- More stable training
- Less risk of divergence
- Better for multi-node

### 6. **DeepSpeed ZeRO-2 (not ZeRO-3)**
- Less communication overhead
- Faster for 4 nodes
- Still saves memory

---

## Expected Performance

### Speed
- **Expected throughput**: 1,200-1,800 steps/hour
- **Steps per epoch**: ~35,600 (5.7M ÷ 128 effective batch ÷ 16 GPUs)
- **Time per 12h job**: ~14,000-21,000 steps
- **Jobs needed**: ~2 jobs to complete 1 epoch (with resume)

### Comparison
| Setup | Nodes | Steps/hour | Time to complete |
|-------|-------|------------|------------------|
| exp3 (1 node) | 1 | 383 | ~93 hours |
| exp4 (16 nodes) | 16 | 671 | ~53 hours |
| **exp5c (4 nodes)** | **4** | **~1,500** | **~24 hours** |

### Quality
Expected to **outperform**:
- ✅ exp1 (catastrophic forgetting)
- ✅ exp4 (if efficiency holds)
- ✅ Potentially beat Ayman's baselines

Reasons:
- More medical data (50% MedTrinity vs 20%)
- Larger batch = better training
- Anti-forgetting (11% general vision)
- Stable training (lower LR, longer warmup)

---

## Anti-Forgetting Strategy

**Problem**: exp1 showed catastrophic forgetting (AI2D: 0%)

**Solution**: 11% LLaVA-Instruct data
- Medical: 5,050,000 samples (89%)
- General: 650,000 samples (11%)

**Expected**: Maintain general vision while learning medical

---

## Checkpointing

- **Save frequency**: Every 1,000 steps
- **Checkpoints kept**: 5 most recent
- **Location**: `/capstor/store/cscs/swissai/a127/homes/anvar/models/exp5c-high-quality-4nodes/`

---

## How to Submit

```bash
# SSH to cluster
ssh clariden

# Navigate to experiments
cd /users/anvar/meditron/experiments

# Submit the job
sbatch submit_exp5c_high_quality.sh
```

---

## How to Resume (when job times out)

The job will save checkpoints every 1,000 steps. When it hits the 12h limit, resume with:

```bash
# Check latest checkpoint
ls -lht /capstor/store/cscs/swissai/a127/homes/anvar/models/exp5c-high-quality-4nodes/

# Edit submit script to add resume line
# Add this before the torchrun command:
--resume_from_checkpoint /capstor/store/cscs/swissai/a127/homes/anvar/models/exp5c-high-quality-4nodes/checkpoint-XXXXX
```

---

## Monitoring

### Check job status
```bash
ssh clariden "squeue -u anvar"
```

### Check training logs
```bash
ssh clariden "tail -f /users/anvar/meditron/experiments/logs/exp5c-hq-4n-JOBID.out"
```

### Check for errors
```bash
ssh clariden "tail -f /users/anvar/meditron/experiments/logs/exp5c-hq-4n-JOBID.err"
```

---

## Success Criteria

### Technical Success
- ✅ Training completes 1 full epoch
- ✅ No OOM errors
- ✅ No multi-node failures
- ✅ Loss decreases steadily

### Performance Success
- ✅ GMAI > 44% (beat exp1's 44.33%)
- ✅ PathVQA > 30% (beat baseline's 29.63%)
- ✅ SLAKE > 18% (beat exp1's 18.85%)
- ✅ AI2D > 0% (prove anti-forgetting works)

---

## Files Created

1. **exp5c_high_quality_4nodes.yaml** - Main configuration
2. **deepspeed_zero2_16gpu.json** - DeepSpeed ZeRO-2 config
3. **submit_exp5c_high_quality.sh** - SBATCH submission script
4. **EXP5C_DOCUMENTATION.md** - This file

All files uploaded to: `/users/anvar/meditron/experiments/`

---

## Questions?

- **Why 1 epoch?** Clear, simple, everyone understands it
- **Why not 2 epochs?** Risk of overfitting (LFM2 showed overfitting at 4+ epochs)
- **Why 50% MedTrinity?** More data than exp4's 20%, but not overwhelming
- **Why 4 nodes?** Sweet spot between efficiency and speed
- **Why larger batch?** More stable training, better gradients

---

**Ready to submit? Just run:**
```bash
ssh clariden "cd /users/anvar/meditron/experiments && sbatch submit_exp5c_high_quality.sh"
```

Good luck! 🚀
