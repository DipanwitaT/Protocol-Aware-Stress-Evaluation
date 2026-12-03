# Protocol-aware evaluation of anticipatory physiological stress inference

Reviewer reproducibility package for the IEEE TAC manuscript. Scheduled transitions are not verified physiological stress onset.

## 1. Install
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
Windows: use `.venv\Scripts\activate` instead. Python 3.11 recommended. The requirements are compatible-version ranges, not a verified historical lock; original HPC freeze is in Phase 3B Extension 3.

## 2. Data access
The separate controlled-data ZIP contains supplied WESAD/SWELL-KW derived inputs and results. Do not publish it without authorization. Extract its contents over this repository root (same module names). Obtain raw WESAD separately from the dataset provider for raw extraction. No raw WESAD pickles are bundled.

## 3. Experiments
Run each module from its own directory. Follow its README. Use fresh output directories to avoid cached results.

1. [TAC_phase2B_temporal_validation](TAC_phase2B_temporal_validation/README.md)
2. [TAC_Phase2C_architecture_validation](TAC_Phase2C_architecture_validation/README.md)
3. [TAC_Phase2D](TAC_Phase2D/README.md)
4. [TAC_Phase3A_WESAD](TAC_Phase3A_WESAD/README.md)
5. [TAC_Phase3A_Extension1](TAC_Phase3A_Extension1/README.md)
6. [TAC_Phase3A_Extension2](TAC_Phase3A_Extension2/README.md)
7. [TAC_Phase3A_Extension3](TAC_Phase3A_Extension3/README.md)
8. [TAC_Phase3B_SWELL_KW](TAC_Phase3B_SWELL_KW/README.md)
9. [TAC_Phase3B_Extension1](TAC_Phase3B_Extension1/README.md)
10. [TAC_Phase3B_Extension2](TAC_Phase3B_Extension2/README.md)
11. [TAC_Phase3B_Extension2B](TAC_Phase3B_Extension2B/README.md)
12. [TAC_Phase3B_Extension3](TAC_Phase3B_Extension3/README.md)

## 4. Figures and tables
```bash
python scripts/generate_figures.py
```
Generates diagnostic plots and selected manuscript-style panels from actual archived CSVs, not fabricated data. Exact final manuscript figure selection and audit transformations have not been verified. See docs/limitations.md.

## 5. Historical sources
`reference_sources/` contains earlier preprocessing and audit code, not required for the synthetic experiments. Some historical dependencies and inputs remain missing. `historical_diagnostics/` is optional.

## 6. Verify
```bash
python scripts/verify_archive.py
```
Checks original archived file hashes (including portable SLURM modifications). Missing controlled files are reported separately.

## 7. Release
Create a private GitHub repository first. Review dataset terms and author licensing before publication. No license is assumed. Do not commit the controlled archive.
