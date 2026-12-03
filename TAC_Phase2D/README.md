# TAC_Phase2D

Run from this directory after installing the root requirements. Original source code is preserved; SLURM wrappers are portable templates. Archived outputs are not overwritten.

## Inputs
No external tabular inputs.

## Smoke test
```bash
python run.py --seeds 1 --limit-configs 1 --epochs 1 --out reproduced_smoke
python aggregate.py reproduced_smoke --expected 4
```

## Full run
```bash
python run.py --seeds 20 --epochs 20 --out reproduced
python aggregate.py reproduced --expected 640
```

## Archived outputs
Full Phase 2D results were not supplied; benchmark is not the full experiment.

See `README.original.md` if present for historical context; its pilot settings may be outdated.
