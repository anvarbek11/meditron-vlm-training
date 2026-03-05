#!/bin/bash
#SBATCH --job-name=lfm2-full-stream
#SBATCH --output=/users/anvar/meditron/experiments/logs/lfm2-full-stream-%j.out
#SBATCH --error=/users/anvar/meditron/experiments/logs/lfm2-full-stream-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --account=a127
#SBATCH --partition=normal

echo "==========================================="
echo "LFM2-VL Full Multimodal Training (STREAMING)"
echo "Datasets: 11 datasets (~11.4M samples)"
echo "  Medical: PMC-VQA (61K), MedTrinity-1 (5M), MedTrinity-2 (5M)"
echo "           BUSI, CT2, IU-XRay, COVID-US, DDTI"
echo "  General: LLaVA-Instruct (624K), LLaVA-Pretrain (558K), Pixmo (101K)"
echo "Configuration: 4 nodes x 4 GPUs = 16 GPUs"
echo "Approach: Iterable datasets with interleaving (memory efficient)"
echo "Start time: $(date)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_NODELIST: $SLURM_NODELIST"
echo "==========================================="

export HF_HOME=/capstor/store/cscs/swissai/a127/homes/anvar/hf
export NCCL_DEBUG=WARN

MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
MASTER_PORT=29500

echo "Master node: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"

SRUN_ARGS="--environment /users/anvar/.edf/axolotl_latest.toml"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    export MASTER_ADDR=$MASTER_ADDR
    export MASTER_PORT=$MASTER_PORT
    export PYTHONPATH=\$HOME/.local/lib/python3.12/site-packages:\$PYTHONPATH
    
    cd /users/anvar/meditron/experiments
    
    # All 11 datasets (comma-separated)
    DATASETS=\"/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/PMC_VQA,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/medtrinity_conversations_1_formatted,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/medtrinity_conversations_2_formatted,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/BUSI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/ct2,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/iu_xray,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/COVID_US,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/DDTI,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_instruct,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/llava_pretrain_cleaned,/capstor/store/cscs/swissai/a127/meditron/multimediset/axolotl_dataset/pixmo_anything\"
    
    torchrun \\
        --nnodes=4 \\
        --nproc_per_node=4 \\
        --node_rank=\$SLURM_NODEID \\
        --master_addr=$MASTER_ADDR \\
        --master_port=$MASTER_PORT \\
        train_lfm2_full_multimodal_streaming.py \\
        --datasets \"\$DATASETS\" \\
        --output_dir /capstor/store/cscs/swissai/a127/homes/anvar/models/lfm2-full-stream \\
        --max_steps 50000 \\
        --batch_size 2 \\
        --grad_accum 1 \\
        --lr 2e-5 \\
        --save_steps 500
"

echo "==========================================="
echo "Training complete: $(date)"
echo "==========================================="
