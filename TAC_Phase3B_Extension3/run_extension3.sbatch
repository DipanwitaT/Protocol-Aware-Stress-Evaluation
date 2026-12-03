#!/bin/bash
#SBATCH --job-name=swell_ext3
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=swell_ext3_%j.out
#SBATCH --error=swell_ext3_%j.err
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u run.py "$@"
