# Validation performed during packaging

- Python syntax compilation succeeded for included source files.
- All 12 primary run.py entry points returned exit code 0 for --help in the packaging environment.
- 1,623 manifest entries verified with the controlled data overlay present; zero hash errors.
- All eight diagnostic plotting functions executed successfully with the supplied data overlay.
- Full model training and statistical replication were not performed. CLI checks are not experiment smoke tests.
- The diagnostic SWELL replay statistics use a newly selected bootstrap seed and Holm family; do not assume they equal the manuscript audit values.
