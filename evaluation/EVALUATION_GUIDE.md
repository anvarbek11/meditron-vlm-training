# Evaluation Guide - Fixed Setup

## ✅ Fixed Issues
- ❌ Removed dependency on non-existent miniconda environment
- ✅ Now uses container environment (`/users/anvar/.edf/axolotl_latest.toml`)
- ✅ Auto-installs decord and other dependencies
- ✅ Uses `accelerate launch` for multi-GPU evaluation
- ✅ Supports any model type via generic `huggingface` loader

## 📝 How to Evaluate Models

### Option 1: Use the Generic Evaluation Script (Recommended)

```bash
# Evaluate any model by specifying its path
cd /users/anvar/meditron/evaluation
sbatch --export=MODEL_PATH=/path/to/model eval_model.sh

# Example: Evaluate Gemma3n QLoRA
sbatch --export=MODEL_PATH=/capstor/store/cscs/swissai/a127/homes/anvar/models/gemma3n-pmcvqa-qlora eval_model.sh

# Example: Evaluate LLaMA exp2
sbatch --export=MODEL_PATH=/capstor/store/cscs/swissai/a127/homes/anvar/models/exp2-1node-v2,MODEL_TYPE=llama_vision eval_model.sh
```

### Option 2: Use Gemma3n-Specific Script

```bash
# Evaluates the default Gemma3n model (frozen vision)
cd /users/anvar/meditron/evaluation
sbatch eval_gemma3n_fixed.sh

# Or set MODEL_PATH to evaluate a different Gemma3n model
sbatch --export=MODEL_PATH=/path/to/other/gemma3n/model eval_gemma3n_fixed.sh
```

## 📊 Evaluation Benchmarks

All evaluations run on 4 benchmarks:
- **gmai** - General Medical AI benchmark
- **path_vqa** - Pathology VQA
- **pmc_vqa** - PubMed Central VQA
- **slake** - Semantic understanding benchmark

## 📁 Output Location

Results are saved to:
```
/users/anvar/meditron/evaluation/results/{model_name}/
```

Each evaluation produces:
- `results_*.json` - Accuracy scores for each benchmark
- Detailed logs in `/users/anvar/meditron/evaluation/logs/`

## 🔍 Checking Results

```bash
# Check if evaluation is running
squeue -u anvar

# View results for a model
cat /users/anvar/meditron/evaluation/results/gemma3n-pmcvqa-qlora/results_*.json

# View logs
tail -100 /users/anvar/meditron/evaluation/logs/eval-model-{JOBID}.out
```

## 🎯 Models Ready to Evaluate

| Model | Path | Status |
|-------|------|--------|
| Gemma3n QLoRA | `/capstor/store/cscs/swissai/a127/homes/anvar/models/gemma3n-pmcvqa-qlora` | ✅ Ready |
| Gemma3n Frozen Vision | `/capstor/store/cscs/swissai/a127/homes/anvar/models/gemma3n-pmcvqa-full-4nodes` | ✅ Ready |
| exp1 (PMC-VQA only) | `/capstor/store/cscs/swissai/a127/homes/anvar/models/exp1-pmcvqa-only-4096` | ✅ Ready |
| exp2 (in progress) | `/capstor/store/cscs/swissai/a127/homes/anvar/models/exp2-1node-v2` | ⏳ Training |
| exp3 (in progress) | `/capstor/store/cscs/swissai/a127/homes/anvar/models/exp3-fresh-1node-fixed` | ⏳ Training |

## ⚠️ Important Notes

- **DO NOT** use the old `eval_gemma3n_with_decord.sh` - it tries to use miniconda which doesn't exist
- **Model Type Detection**: Most models work with `MODEL_TYPE=huggingface` (default)
- For LLaMA models, explicitly set `MODEL_TYPE=llama_vision`
- Evaluation takes ~1-2 hours per model (4 benchmarks × 4 GPUs)
- Jobs are limited to 4 hours max runtime
