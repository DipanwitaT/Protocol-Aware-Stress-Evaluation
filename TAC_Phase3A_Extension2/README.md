# TAC_Phase3A_Extension2

Run from this directory after installing the root requirements. Original source code is preserved; SLURM wrappers are portable templates. Archived outputs are not overwritten.

## Inputs
- `timeline.csv`

## Smoke test
```bash
python run.py --timeline timeline.csv --smoke --out reproduced_smoke
```

## Full run
```bash
python run.py --timeline timeline.csv --out reproduced
```

## Archived outputs
Compare reproduced outputs with the supplied `results_full*` directories. Floating-point differences may occur.

See `README.original.md` if present for historical context; its pilot settings may be outdated.
