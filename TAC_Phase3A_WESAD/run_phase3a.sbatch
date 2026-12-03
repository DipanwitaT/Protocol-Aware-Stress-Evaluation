#!/bin/bash
#SBATCH --job-name=phase3a
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=phase3a_%j.out
#SBATCH --error=phase3a_%j.err
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u run.py "$@"
