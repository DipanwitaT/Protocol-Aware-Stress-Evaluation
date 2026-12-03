#!/bin/bash
#SBATCH --job-name=stress_2d
#SBATCH --array=0-3
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=phase2d_%A_%a.out
#SBATCH --error=phase2d_%A_%a.err
set -e
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
models=(lr cnn lstm tscl)
python -u run.py --models "${models[$SLURM_ARRAY_TASK_ID]}" --out results_full
