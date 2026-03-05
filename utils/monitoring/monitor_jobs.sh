#!/bin/bash
# ============================================================
# JOB MONITORING SCRIPT
# ============================================================

echo "========================================"
echo "MEDITRON EXPERIMENT STATUS"
echo "Timestamp: $(date)"
echo "========================================"

echo ""
echo "=== RUNNING JOBS ==="
squeue -u anvar --format="%.10i %.30j %.8T %.10M %.6D %R" | head -20

echo ""
echo "=== RECENT COMPLETED JOBS ==="
sacct -u anvar --starttime=$(date -d '7 days ago' +%Y-%m-%d) \
    --format=JobID,JobName%30,State,Elapsed,ExitCode | head -20

echo ""
echo "=== LOG FILES (last 10) ==="
ls -lt /users/anvar/meditron/experiments/logs/*.out 2>/dev/null | head -10

echo ""
echo "=== CHECKPOINTS ==="
for dir in /capstor/store/cscs/swissai/a127/homes/anvar/models/exp*; do
    if [ -d "$dir" ]; then
        ckpts=$(ls -d $dir/checkpoint-* 2>/dev/null | wc -l)
        latest=$(ls -d $dir/checkpoint-* 2>/dev/null | tail -1)
        echo "$(basename $dir): $ckpts checkpoints, latest: $(basename $latest 2>/dev/null)"
    fi
done

echo ""
echo "=== GPU USAGE (if available) ==="
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total \
    --format=csv,noheader,nounits 2>/dev/null || echo "No GPU info available"
