# TAC_Phase3B_SWELL_KW

Run from this directory after installing the root requirements. Original source code is preserved; SLURM wrappers are portable templates. Archived outputs are not overwritten.

## Inputs
- `swell_scl_temporal_T_I_complete.csv`
- `swell_rest_to_task_transitions.csv`
- `swell_scl_temporal_T_I.csv`

## Smoke test
```bash
python run.py --root . --smoke --out reproduced_smoke
```

## Full run
```bash
python run.py --root . --out reproduced
```

## Archived outputs
Compare reproduced outputs with the supplied `results_full*` directories. Floating-point differences may occur.

See `README.original.md` if present for historical context; its pilot settings may be outdated.
