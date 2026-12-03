# TAC_Phase3A_WESAD

Run from this directory after installing the root requirements. Original source code is preserved; SLURM wrappers are portable templates. Archived outputs are not overwritten.

## Inputs
- `reference_ledger.csv`

Raw WESAD participant pickle files are required for raw feature extraction. Replace the example path.

## Smoke test
```bash
python run.py --reference-only --smoke --out reproduced_smoke
```

## Full run
```bash
python run.py --reference-only --out reproduced
# Alternative: python run.py --wesad-root /absolute/path/WESAD --out reproduced_raw
```

## Archived outputs
Compare reproduced outputs with the supplied `results_full*` directories. Floating-point differences may occur.

See `README.original.md` if present for historical context; its pilot settings may be outdated.
