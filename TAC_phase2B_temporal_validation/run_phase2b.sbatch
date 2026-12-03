#!/bin/bash

#SBATCH --job-name=stress_phase2b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=phase2b_%j.out
#SBATCH --error=phase2b_%j.err

set -e


cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

echo "========================================"
echo "Phase 2B: Extended Temporal Validation"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Python: $(which python)"
echo "Working directory: $(pwd)"
echo "========================================"

python -u run.py \
    --seeds 20 \
    --out results_full

echo "========================================"
echo "Experiment completed successfully"
echo "End time: $(date)"
echo "========================================"

