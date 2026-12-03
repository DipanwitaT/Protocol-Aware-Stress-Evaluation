#!/bin/bash
#SBATCH --job-name=swell_ext1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=swell_ext1_%j.out
#SBATCH --error=swell_ext1_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u run.py "$@"
