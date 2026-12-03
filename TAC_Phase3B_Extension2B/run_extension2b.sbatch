#!/bin/bash
#SBATCH --job-name=swell_ext2b
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=swell_ext2b_%j.out
#SBATCH --error=swell_ext2b_%j.err
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u run.py "$@"
