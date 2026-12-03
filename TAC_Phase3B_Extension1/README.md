# TAC_Phase3B_Extension1

Run from this directory after installing the root requirements. Original source code is preserved; SLURM wrappers are portable templates. Archived outputs are not overwritten.

## Inputs
- `cohort.csv`
- `hashes.csv`
- `core_predictions.csv`

## Smoke test
```bash
python run.py --smoke --out reproduced_smoke
```

## Full run
```bash
python run.py --out reproduced
```

## Archived outputs
Compare reproduced outputs with the supplied `results_full*` directories. Floating-point differences may occur.

See `README.original.md` if present for historical context; its pilot settings may be outdated.
