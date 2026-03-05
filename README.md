# Meditron VLM Training Scripts

Master's thesis project: Fine-tuning multimodal Vision-Language Models for medical imaging.

## 📋 Project Overview

This repository contains training and evaluation scripts for fine-tuning vision-language models on medical datasets using the CSCS Clariden cluster (Grace-Hopper GPUs).

### Models
- **LLaMA 3.2-11B-Vision-Instruct**: 11B parameter multimodal model
- **LFM2-VL-450M**: Efficient 450M parameter vision-language model
- **Gemma3n**: Experimental Gemma-based vision model (reference)

### Datasets
- **PMC-VQA**: Medical visual question answering
- **MedTrinity-25M**: Large-scale medical multimodal dataset
- **LLaVA-Pretrain**: General vision data for anti-forgetting
- **BUSI**: Breast ultrasound imaging
- **RadImageNet**: Radiology images

### Evaluation Benchmarks
- **GMAI**: General Medical AI benchmark
- **SLAKE**: Semantic learning-based medical VQA
- **PathVQA**: Pathology visual question answering
- **PMC-VQA**: PubMed Central VQA
- **AI2D**: General diagram understanding (catastrophic forgetting test)

## 🏗️ Repository Structure

```
meditron-vlm-training/
├── experiments/
│   ├── llama3.2/              # LLaMA 3.2-11B-Vision experiments
│   │   ├── configs/           # Training configurations (.yaml)
│   │   ├── training_scripts/  # Initial training scripts (.sh)
│   │   └── resume_scripts/    # Checkpoint resume scripts (.sh)
│   ├── lfm2-vl/               # LFM2-VL-450M experiments
│   │   ├── configs/
│   │   └── training_scripts/
│   ├── gemma3n/               # Gemma3n experiments (reference)
│   │   ├── configs/
│   │   └── training_scripts/
│   └── docs/                  # Experiment documentation
│       ├── DATASET_STRATEGY.md
│       └── EXP5C_DOCUMENTATION.md
├── evaluation/
│   ├── scripts/               # Evaluation bash scripts
│   ├── tools/                 # Python evaluation tools
│   └── EVALUATION_GUIDE.md    # How to run evaluations
└── utils/
    ├── deepspeed_configs/     # DeepSpeed ZeRO configurations
    └── monitoring/            # Job monitoring scripts
```

## 🚀 Quick Start

### Prerequisites
- CSCS Clariden cluster access
- Axolotl training framework (via EasyBuild)
- DeepSpeed for distributed training
- lmms-eval for model evaluation

### Running Training

**LLaMA 3.2 (exp3 - Medical-Only)**
```bash
cd experiments/llama3.2/training_scripts
sbatch train_exp3_1node_resume.sh
```

**LLaMA 3.2 (exp4 - Anti-Forgetting with 20% LLaVA)**
```bash
cd experiments/llama3.2/training_scripts
sbatch exp4_16nodes_20pct.sh
```

**LFM2-VL (8-dataset mix)**
```bash
cd experiments/lfm2-vl/training_scripts
sbatch train_lfm2_8datasets_fixed.sh
```

### Running Evaluation

```bash
cd evaluation/scripts
sbatch eval_exp4_anti_forgetting.sh  # Evaluate exp4 model
sbatch eval_lfm2_1ep.sh              # Evaluate LFM2 model
```

## 📊 Key Experiments

### exp1: PMC-VQA Only (Baseline)
- **Model**: LLaMA 3.2-11B-Vision
- **Dataset**: PMC-VQA only (4096 samples)
- **Result**: Catastrophic forgetting on general vision tasks (AI2D: 0%)
- **Key Finding**: Single-dataset training causes complete failure on out-of-domain tasks

### exp2: PMC-VQA + MedTrinity-25M (Failed)
- **Model**: LLaMA 3.2-11B-Vision
- **Dataset**: PMC-VQA + MedTrinity-25M
- **Result**: Multi-node training instability, low GPU efficiency (2.7% on 16 nodes)
- **Key Finding**: 11B models don't scale efficiently to 16 nodes

### exp3: PMC-VQA + MedTrinity-25M (1-Node, Medical-Only)
- **Model**: LLaMA 3.2-11B-Vision
- **Dataset**: PMC-VQA + MedTrinity-25M (medical-only)
- **Status**: ✅ Training (67.4% complete)
- **Purpose**: Establish medical-only baseline without anti-forgetting

### exp4: Anti-Forgetting with 20% LLaVA (1-Node + 16-Node)
- **Model**: LLaMA 3.2-11B-Vision
- **Dataset**: PMC-VQA + MedTrinity-25M + 20% LLaVA-Pretrain
- **Status**: ✅ Training (95.3% complete, finishing soon)
- **Purpose**: Test anti-forgetting hypothesis - preserve general vision while learning medical tasks

### LFM2-VL Experiments
- **Model**: LFM2-VL-450M (efficient small model)
- **Datasets**: 8-dataset medical mix
- **Key Finding**: Optimal training at 1.2-2.2 epochs; >4.8 epochs causes catastrophic degradation
- **GPU Efficiency**: 78% on 4 nodes (vs 2.7% for LLaMA on 16 nodes)

## 🔬 Technical Findings

### Catastrophic Forgetting
- **Problem**: Single-dataset fine-tuning → AI2D accuracy drops to 0%
- **Solution**: Mix 10-20% general vision data (LLaVA) during medical training
- **Status**: exp4 testing this hypothesis

### Multi-Node Efficiency
- **LLaMA 3.2-11B**: 2.7% GPU efficiency on 16 nodes (communication overhead)
- **LFM2-VL-450M**: 78% GPU efficiency on 4 nodes (optimal for small models)
- **Conclusion**: Use 1-node for 11B models, 4-nodes for 450M models

### Optimal Training Duration (LFM2-VL)
- **0.28 epochs**: Undertrained, uneven performance
- **1.0-2.2 epochs**: Optimal performance
- **4.8+ epochs**: Catastrophic degradation (overfitting)

### PyTorch 2.6+ Compatibility
- **Issue**: `torch.load()` requires `weights_only=False` for checkpoint loading
- **Solution**: Wrapper script patching `torch.load` before Axolotl import
- See: `resume_exp3_r*.sh` for implementation

### Gemma3n NaN Gradients
- **Problem**: MobileNet V5 Conv2D overflow during mixed-precision training
- **Solutions**: Freeze vision encoder, use FSDP2, or upcast Conv2D to float32
- **Status**: Gemma3n experiments abandoned (DeepSpeed incompatible)

## 📈 Baseline Results to Beat (Ayman's Zero-Shot)

| Model | GMAI | SLAKE | PathVQA |
|-------|------|-------|---------|
| LLaMA 4 Scout 17B | 52.85% | 14.61% | 36.15% |
| Gemma 3 (MedGemma-4B) | 45.58% | 15.00% | 34.45% |

## 📝 Citation

```bibtex
@mastersthesis{kuziboev2026meditron,
  author = {Anvarbek Kuziboev},
  title = {Fine-Tuning Vision-Language Models for Medical Imaging},
  school = {EPFL},
  year = {2026},
  type = {Master's Thesis}
}
```

## 🛠️ Infrastructure

### CSCS Clariden Cluster
- **GPUs**: NVIDIA Grace-Hopper (94.5 GiB memory)
- **Account**: a127
- **Partition**: normal
- **Job Time Limit**: 12 hours
- **Environment**: `/users/anvar/.edf/axolotl_latest.toml`

### Training Framework
- **Axolotl**: Fine-tuning framework
- **DeepSpeed ZeRO-2/ZeRO-3**: Distributed training
- **PyTorch 2.6+**: Deep learning framework
- **lmms-eval**: Multimodal model evaluation

## 📧 Contact

For questions about the code or research:
- GitHub: [@anvarbek11](https://github.com/anvarbek11)

## 📄 License

This project is part of academic research at EPFL. Scripts and configurations are provided for reproducibility purposes.

---

**Last Updated**: March 2026
