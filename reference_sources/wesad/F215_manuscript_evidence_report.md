# F2.15 — Final evidence and reproducibility audit

Participants: **15**; pre-onset decisions: **90**.

Integrity checks passed: **True**.

## Primary descriptive analysis (90-second exclusion)

| Feature | Positive subjects | Mean paired difference | 95% subject bootstrap CI | Sign p | Holm p (4 final features) |
|---|---:|---:|---|---:|---:|
| eda_level_change | 8/15 | 0.0239666 | [-0.0198104, 0.0784913] | 1 | 1 |
| eda_slope_30s | 13/15 | 0.00311424 | [0.0015214, 0.00489879] | 0.0073853 | 0.029541 |
| eda_slope_change | 12/15 | 0.00307045 | [0.00105027, 0.00544552] | 0.035156 | 0.070312 |
| eda_cusum | 13/15 | 0.189565 | [0.0882295, 0.320969] | 0.0073853 | 0.029541 |

## Nested LOSO alarm diagnostics

| Feature | Detected | Control alarms | Exposure (h) | Control alarms/h |
|---|---:|---:|---:|---:|
| eda_cusum | 0/15 | 1 | 1.974 | 0.507 |
| eda_level_change | 0/15 | 3 | 1.974 | 1.520 |
| eda_slope_30s | 0/15 | 1 | 1.974 | 0.507 |
| eda_slope_change | 0/15 | 1 | 1.974 | 0.507 |
| transition_elapsed_s | 0/15 | 2 | 1.974 | 1.013 |

## Interpretation

**Protocol-adjusted stress-specific anticipation: NOT IDENTIFIABLE.**

### Limitations
- All feature and lead-horizon hypotheses were developed exploratorily on these participants; Holm across four final features does not correct the full research path.
- Transition label 0 does not certify absence of psychological stress or task anticipation.
- Within-subject clock-time matches and cross-subject clock-time matches do not establish comparable task context.
- Elapsed transition time perfectly separates many earlier pseudo-controls from later target windows; protocol-adjusted stress-specific effect remains unidentified.
- Alarm rates use sampled eligible transition-control exposure and are not deployment false-alarm rates.
- One scheduled stress onset per participant; overlapping windows are dependent. Participants, not windows, are the statistical unit.
- No new model fitting, new outcome selection, or prospective validation is performed in F2.15.

## Audit artifacts

All input SHA-256 checksums are recorded in `F215_input_manifest_sha256.csv`. This is a consolidation of prior experiments, not an independent replication.
