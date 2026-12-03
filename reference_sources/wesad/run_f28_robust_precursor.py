#!/usr/bin/env python3
"""F2.8 robust WESAD pre-onset trajectory and exploratory lead-time validation.

Uses F27_window_features.csv and F27_subject_event_coverage_audit.csv.
Does NOT require original raw WESAD data or the F2.3 model.
Unit of inference: participant (one event per subject expected).
No pseudo-onset controls are available: outputs are NOT deployable false-alarm rates.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

BINS=[(180,240),(120,180),(90,120),(60,90),(30,60),(0,30)]
HORIZONS=[120,90,60,30]
SEED=28042

def ci(values, rng, n_boot=10000):
    a=np.asarray(values,float)
    a=a[np.isfinite(a)]
    if len(a)<2:return (np.nan,np.nan)
    sims=rng.choice(a,(n_boot,len(a)),replace=True).mean(axis=1)
    return tuple(np.quantile(sims,[.025,.975]).astype(float))

def safe_mad(a):
    return 1.4826*np.median(np.abs(a-np.median(a)))

def summarize(d, feature, method, rng):
    vals=d["delta"].to_numpy(float)
    lo,hi=ci(vals,rng)
    return dict(feature=feature,normalization=method,n_subjects=len(vals),
                mean_delta=float(vals.mean()),median_delta=float(np.median(vals)),
                n_increase=int((vals>0).sum()),n_decrease=int((vals<0).sum()),
                ci95_mean_low=lo,ci95_mean_high=hi,
                sign_p=float(binomtest(int((vals>0).sum()),int((vals!=0).sum()),.5).pvalue) if (vals!=0).any() else np.nan,
                wilcoxon_p=float(wilcoxon(vals).pvalue) if np.any(vals!=0) else np.nan)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default="results/tscl/F2_7_onset_trajectories/F27_window_features.csv")
    ap.add_argument("--audit",default="results/tscl/F2_7_onset_trajectories/F27_subject_event_coverage_audit.csv")
    ap.add_argument("--output",default="results/tscl/F2_8_robust_precursor")
    ap.add_argument("--feature",default="ch5_mean")
    ap.add_argument("--reference-low",type=float,default=120)
    ap.add_argument("--reference-high",type=float,default=240)
    ap.add_argument("--minimum-gap",type=float,default=10,
                    help="Window end must be at least this many seconds before onset.")
    ap.add_argument("--threshold-quantile",type=float,default=.95)
    ap.add_argument("--n-bootstrap",type=int,default=10000)
    args=ap.parse_args()
    rng=np.random.default_rng(SEED)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.input)
    audit=pd.read_csv(args.audit)
    needed=["subject","event_id","time_to_onset_s",args.feature]
    missing=[c for c in needed if c not in df]
    if missing:raise ValueError(f"Missing columns: {missing}")
    if not (0<args.threshold_quantile<1):raise ValueError("threshold quantile must be in (0,1)")
    if args.reference_low>=args.reference_high:raise ValueError("Invalid baseline interval")
    if args.minimum_gap<0:raise ValueError("Minimum gap must be nonnegative")
    if df.duplicated(["subject","event_id","time_to_onset_s"]).any():
        raise ValueError("Duplicate subject-event-time records")
    if audit.duplicated(["subject","event_id"]).any():
        raise ValueError("Duplicate event audit")
    counts=df.groupby("subject").event_id.nunique()
    if (counts>1).any():
        raise ValueError("Multiple events per subject; analysis requires explicit hierarchical redesign")
    if not set(df.subject)==set(audit.subject):
        raise ValueError("F27 audit subjects differ from F27 feature subjects")
    # Baseline robust normalization computed from reference windows only, no near-onset fitting.
    rows=[]
    for (subject,event),g in df.groupby(["subject","event_id"],sort=True):
        g=g.sort_values("time_to_onset_s",ascending=False)
        t=g.time_to_onset_s.to_numpy(float)
        x=g[args.feature].to_numpy(float)
        baseline=(t>=args.reference_low)&(t<args.reference_high)&np.isfinite(x)
        if baseline.sum()<6:raise ValueError(f"Insufficient baseline: {subject}/{event}")
        b=x[baseline]
        med=float(np.median(b))
        mad=float(safe_mad(b))
        std=float(np.std(b,ddof=1))
        # The raw centered feature is primary. MAD and SD values are secondary;
        # no artificial tiny epsilon that could amplify nearly constant signals.
        for i in range(len(g)):
            rows.append(dict(subject=subject,event_id=event,
                time_to_onset_s=t[i],raw=x[i],baseline_median=med,
                baseline_mad=mad,baseline_sd=std,
                centered=x[i]-med,
                robust_z=(x[i]-med)/mad if mad>1e-9 else np.nan,
                standard_z=(x[i]-np.mean(b))/std if std>1e-9 else np.nan,
                is_baseline=bool(baseline[i])))
    z=pd.DataFrame(rows)
    z.to_csv(out/"F28_window_normalizations.csv",index=False)
    # Participant-level trajectory summaries, no window-level inferential tests.
    traj=[]
    for (subject,event),g in z.groupby(["subject","event_id"]):
        for lo,hi in BINS:
            v=g.loc[(g.time_to_onset_s>=lo)&(g.time_to_onset_s<hi)]
            if v.empty:continue
            for measure in ["centered","robust_z","standard_z"]:
                vals=v[measure].dropna().to_numpy(float)
                if not len(vals):continue
                traj.append(dict(subject=subject,event_id=event,bin_lo=lo,bin_hi=hi,
                                 normalization=measure,n_windows=len(vals),
                                 mean=float(vals.mean()),median=float(np.median(vals))))
    traj=pd.DataFrame(traj)
    traj.to_csv(out/"F28_subject_bin_trajectories.csv",index=False)
    group=[]
    for (lo,hi,method),g in traj.groupby(["bin_lo","bin_hi","normalization"]):
        for estimator in ["mean","median"]:
            vals=g[estimator].to_numpy(float)
            ci_low,ci_high=ci(vals,rng,args.n_bootstrap)
            group.append(dict(bin_lo=lo,bin_hi=hi,normalization=method,
                              subject_estimator=estimator,n_subjects=len(vals),
                              mean_subject_value=float(np.mean(vals)),
                              median_subject_value=float(np.median(vals)),
                              ci95_mean_low=ci_low,ci95_mean_high=ci_high))
    pd.DataFrame(group).to_csv(out/"F28_group_robust_trajectories.csv",index=False)
    # Reference vs each lead-time bin. The 30-60 bin supports a >=30-second
    # window-end lead, NOT a 60-second lead.
    comps=[]
    for (subject,event),g in z.groupby(["subject","event_id"]):
        for lo,hi in BINS:
            if hi>args.reference_low:continue
            if lo<args.minimum_gap and lo!=0:continue # 0-30 descriptive only, never early-warning evidence
            q=g[(g.time_to_onset_s>=lo)&(g.time_to_onset_s<hi)]
            if q.empty:continue
            for measure in ["centered","robust_z","standard_z"]:
                v=q[measure].dropna()
                if len(v)==0:continue
                comps.append(dict(subject=subject,event_id=event,bin_lo=lo,bin_hi=hi,
                                  normalization=measure,delta=float(v.median()),
                                  n_windows=len(v)))
    comp=pd.DataFrame(comps)
    comp.to_csv(out/"F28_subject_bin_deltas.csv",index=False)
    tests=[]
    for (lo,hi,method),g in comp.groupby(["bin_lo","bin_hi","normalization"]):
        vals=g.delta.to_numpy(float)
        low,high=ci(vals,rng,args.n_bootstrap)
        tests.append(dict(bin_lo=lo,bin_hi=hi,normalization=method,n_subjects=len(vals),
                          mean_delta=float(np.mean(vals)),median_delta=float(np.median(vals)),
                          n_increase=int((vals>0).sum()),n_decrease=int((vals<0).sum()),
                          ci95_low=low,ci95_high=high,
                          sign_p_exploratory=float(binomtest(int((vals>0).sum()),
                              int((vals!=0).sum()),.5).pvalue) if (vals!=0).any() else np.nan))
    pd.DataFrame(tests).to_csv(out/"F28_bin_consistency.csv",index=False)
    # Leave-one-participant-out influence for the original raw difference,
    # 0-30 vs 120-240, and an early-only 30-60 bin.
    influence=[]
    for lo,hi in [(0,30),(30,60),(60,90),(90,120)]:
        g=comp[(comp.bin_lo==lo)&(comp.bin_hi==hi)&(comp.normalization=="centered")]
        if g.empty:continue
        for removed in g.subject.unique():
            vals=g.loc[g.subject!=removed,"delta"].to_numpy(float)
            influence.append(dict(bin_lo=lo,bin_hi=hi,excluded_subject=removed,
                                  n_subjects=len(vals),mean_delta=float(vals.mean()),
                                  median_delta=float(np.median(vals)),
                                  fraction_positive=float((vals>0).mean())))
    pd.DataFrame(influence).to_csv(out/"F28_leave_one_subject_out_influence.csv",index=False)
    # Cross-subject threshold training, no use of test subject in threshold fitting.
    # This is a descriptive sensitivity diagnostic: reference windows are NOT
    # verified non-stress control events, and overlapping windows are dependent.
    detection=[]
    subjects=sorted(z.subject.unique())
    for held in subjects:
        train=z[(z.subject!=held)&z.is_baseline&np.isfinite(z.centered)]
        test=z[(z.subject==held)&np.isfinite(z.centered)]
        threshold=float(np.quantile(train.centered,args.threshold_quantile))
        for horizon in HORIZONS:
            # Enforce full 30s lead-time bin, excluding near-onset observations.
            eligible=test[(test.time_to_onset_s>=horizon)&
                          (test.time_to_onset_s<horizon+30)]
            if len(eligible)==0:continue
            detection.append(dict(subject=held,lead_min_s=horizon,
                                  lead_max_s=horizon+30,
                                  threshold=threshold,
                                  n_windows=len(eligible),
                                  any_exceedance=int((eligible.centered>threshold).any()),
                                  exceedance_fraction=float((eligible.centered>threshold).mean()),
                                  median_centered=float(eligible.centered.median())))
    pd.DataFrame(detection).to_csv(out/"F28_loso_threshold_diagnostic.csv",index=False)
    mapping_status="UNVERIFIED: ch5_mean is a channel index, not a confirmed sensor identity."
    config=dict(seed=SEED,feature=args.feature,channel_mapping_status=mapping_status,
        reference_seconds=[args.reference_low,args.reference_high],
        minimum_gap_seconds=args.minimum_gap,
        threshold_quantile=args.threshold_quantile,
        n_subjects=int(df.subject.nunique()),
        n_windows=int(len(df)),
        horizon_semantics="lead_min_s is the minimum time-to-onset of the 30-second bin; window END lead, not guaranteed warning lead",
        limitations=[
            "Exploratory reuse of feature selected from F2.7: no independent confirmation.",
            "No pseudo-onset non-stress controls: cannot estimate deployable false-alarm rate.",
            "Reference interval itself may reflect scheduled protocol anticipation.",
            "Window endpoints at 0 seconds may coincide with onset; minimum-gap excludes these from early-lead analysis.",
            "A 10-second input window ending 30 seconds before onset contains data from 40-30 seconds before onset.",
            "Overlapping windows are dependent; inference is by subject only.",
            "LOSO threshold diagnostic is NOT a calibrated prospective early-warning classifier.",
            "The 120-150 second detection bin overlaps the 120-240 second reference interval; interpret as a baseline sanity check, not independent evidence.",
            "No multiple-testing-corrected confirmatory claims or earliest significant lead-time claim.",
            "Channel index to physical sensor mapping must be checked against original preprocessing."])
    (out/"F28_configuration_and_limitations.json").write_text(json.dumps(config,indent=2))
    print("F2.8 complete:",out.resolve())
    print("Subjects:",config["n_subjects"],"Windows:",config["n_windows"])
    print(pd.read_csv(out/"F28_bin_consistency.csv").query("normalization == 'centered'").to_string(index=False))
    print("WARNING:",mapping_status)
    print("WARNING: No validated pseudo-onset controls; do not report false alarm rates.")

if __name__=="__main__":main()
