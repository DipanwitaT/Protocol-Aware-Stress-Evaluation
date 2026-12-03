#!/bin/bash
#SBATCH --job-name=phase3a_ext2
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=08:00:00
#SBATCH --output=ext2_%j.out
#SBATCH --error=ext2_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u run.py "$@"
