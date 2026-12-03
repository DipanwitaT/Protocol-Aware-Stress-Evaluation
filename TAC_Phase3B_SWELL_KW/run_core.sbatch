#!/bin/bash
#SBATCH --job-name=swell_core
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=swell_%j.out
#SBATCH --error=swell_%j.err
set -euo pipefail
python -u run.py "$@"
