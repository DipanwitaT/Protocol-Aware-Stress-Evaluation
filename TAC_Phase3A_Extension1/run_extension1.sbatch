#!/bin/bash
#SBATCH --job-name=phase3a_ext1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=ext1_%j.out
#SBATCH --error=ext1_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u run.py "$@"
