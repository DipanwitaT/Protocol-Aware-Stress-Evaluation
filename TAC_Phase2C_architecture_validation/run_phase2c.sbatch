#!/bin/bash
#SBATCH --job-name=stress_2c
#SBATCH --array=0-5
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=phase2c_%A_%a.out
#SBATCH --error=phase2c_%A_%a.err
set -e
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
models=(lr rf xgb cnn lstm tscl)
python -u run.py --models "${models[$SLURM_ARRAY_TASK_ID]}" --seeds 20 --epochs 20 --out results_full
