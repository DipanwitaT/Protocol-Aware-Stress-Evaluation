# TAC_Phase3B_Extension3

Run from this directory after installing the root requirements. Original source code is preserved; SLURM wrappers are portable templates. Archived outputs are not overwritten.

## Inputs
- `swell_rest_to_task_transitions.csv`
- `temporal_support_summary.csv`
- `2 - Minute data/D - Physiology - minute data/Physiology - All available data per minute (MatLabTable - SCL complete).txt`
- `3 - Feature dataset/per sensor/D - Physiology features (HR_HRV_SCL - timestamp-corrected).csv`
- `3 - Feature dataset/per sensor/D - Physiology features (HR_HRV_SCL - final).csv`

## Smoke test
```bash
python run.py --scenario lag1 --smoke --out reproduced_smoke
```

## Full run
```bash
python run.py --scenario audit --out reproduced_audit
python run.py --scenario lag1 --out reproduced_lag1
python run.py --scenario lag2 --out reproduced_lag2
```

## Archived outputs
Compare reproduced outputs with the supplied `results_full*` directories. Floating-point differences may occur.

See `README.original.md` if present for historical context; its pilot settings may be outdated.
