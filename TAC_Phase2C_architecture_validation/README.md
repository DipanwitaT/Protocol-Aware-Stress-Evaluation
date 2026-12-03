# TAC_Phase2C_architecture_validation

Run from this directory after installing the root requirements. Original source code is preserved; SLURM wrappers are portable templates. Archived outputs are not overwritten.

## Inputs
No external tabular inputs.

## Smoke test
```bash
python run.py --seeds 1 --limit-configs 1 --epochs 1 --out reproduced_smoke
python aggregate.py reproduced_smoke --expected 6
```

## Full run
```bash
python run.py --seeds 20 --epochs 20 --device cpu --out reproduced
python aggregate.py reproduced --expected 1440
```

## Archived outputs
Compare reproduced outputs with the supplied `results_full*` directories. Floating-point differences may occur.

See `README.original.md` if present for historical context; its pilot settings may be outdated.
