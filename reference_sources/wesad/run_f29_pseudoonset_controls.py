#!/usr/bin/env python3
"""F2.9 WESAD raw-signal mapping audit and baseline pseudo-onset controls.

REQUIRES original WESAD subject pickle files (e.g. WESAD/S2/S2.pkl),
and F27_window_features.csv. NO assumptions about channel 5 identity.
All candidate signals are compared against ch5_mean at matched raw-time
window ends. If mapping is not convincing, inferential output is BLOCKED.

Raw WESAD: wrist ACC 32 Hz, BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz;
chest ECG, EDA, EMG, Resp, Temp, ACC at 700 Hz.
Labels 1=baseline, 2=stress, 3=amusement, 0=undefined/transition.
Raw time coordinates must align with F27 input_end_s; check audit.
"""
import argparse, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.stats import spearmanr, binomtest

FS={"wrist_EDA":4,"wrist_TEMP":4,"wrist_BVP":64,
    "wrist_ACC_x":32,"wrist_ACC_y":32,"wrist_ACC_z":32,
    "chest_EDA":700,"chest_Temp":700,"chest_ECG":700,
    "chest_EMG":700,"chest_Resp":700,
    "chest_ACC_x":700,"chest_ACC_y":700,"chest_ACC_z":700}
SEED=29042

def load_subject(root,subject):
    file=Path(root)/subject/(subject+".pkl")
    if not file.exists():raise FileNotFoundError(f"Missing original WESAD recording: {file}")
    with open(file,"rb") as f: raw=pickle.load(f,encoding="latin1")
    labels=np.asarray(raw["label"]).ravel().astype(int)
    out={}
    for prefix in ["wrist","chest"]:
        signals=raw["signal"][prefix]
        for k in (["EDA","TEMP","BVP","ACC"] if prefix=="wrist"
                  else ["EDA","Temp","ECG","EMG","Resp","ACC"]):
            if k not in signals:continue
            arr=np.asarray(signals[k],dtype=float)
            if k=="ACC":
                for j,axis in enumerate("xyz"):
                    out[f"{prefix}_ACC_{axis}"]=arr[:,j]
            else:out[f"{prefix}_{k}"]=arr.ravel()
    return labels,out

def means_in_10s(raw,fs,ends,window=10):
    # Exact raw-time interpretation: sample 0 corresponds to time 0.
    a=np.asarray(raw,float)
    sums=np.r_[0,np.cumsum(np.where(np.isfinite(a),a,0))]
    counts=np.r_[0,np.cumsum(np.isfinite(a).astype(int))]
    start=np.rint((np.asarray(ends)-window)*fs).astype(int)
    end=np.rint(np.asarray(ends)*fs).astype(int)
    valid=(start>=0)&(end<=len(a))&(end>start)
    result=np.full(len(end),np.nan)
    idx=np.flatnonzero(valid)
    n=counts[end[idx]]-counts[start[idx]]
    ok=n>0
    result[idx[ok]]=(sums[end[idx[ok]]]-sums[start[idx[ok]]])/n[ok]
    return result

def baseline_pseudos(labels,step=30,ref=(120,240),near=(30,60),buffer=60):
    """Pseudo onset must be inside a contiguous baseline-only block,
    with both baseline reference and near windows baseline-labeled,
    and >=buffer seconds away from either block edge.
    """
    # Label stream is 700Hz. Use seconds on exact raw time axis.
    sec_n=len(labels)//700
    sec=labels[:sec_n*700].reshape(sec_n,700)
    baseline=np.all(sec==1,axis=1)
    starts=np.flatnonzero(baseline & ~np.r_[False,baseline[:-1]])
    ends=np.flatnonzero(baseline & ~np.r_[baseline[1:],False])+1
    candidates=[]
    for a,b in zip(starts,ends):
        lo=a+ref[1]+buffer
        hi=b-buffer
        if hi<=lo:continue
        candidates.extend(range(int(lo),int(hi),int(step)))
    return candidates

def bin_median(signal,fs,t,low,high):
    # Windows of length 10s, stride 5s, ends at t-low,... t-high
    ends=t-np.arange(low,high,5,dtype=float)
    v=means_in_10s(signal,fs,ends)
    return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan

def delta(signal,fs,onset,ref=(120,240),target=(30,60)):
    baseline=bin_median(signal,fs,onset,*ref)
    near=bin_median(signal,fs,onset,*target)
    return near-baseline

def bootstrap_mean(x,rng,n=10000):
    a=np.asarray(x,float);a=a[np.isfinite(a)]
    if len(a)<2:return [None,None]
    sim=rng.choice(a,(n,len(a)),replace=True).mean(axis=1)
    return np.quantile(sim,[.025,.975]).tolist()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--wesad-root",required=True,help="Folder containing S2/S2.pkl etc.")
    ap.add_argument("--f27",default="results/tscl/F2_7_onset_trajectories/F27_window_features.csv")
    ap.add_argument("--output",default="results/tscl/F2_9_pseudoonset_controls")
    ap.add_argument("--signal",default=None,
                    help="Verified raw signal name e.g. wrist_EDA. REQUIRED for control analysis.")
    ap.add_argument("--min-correlation",type=float,default=.95)
    ap.add_argument("--min-mapping-subjects",type=int,default=10)
    ap.add_argument("--pseudo-step-seconds",type=int,default=30)
    ap.add_argument("--max-pseudos-per-subject",type=int,default=30)
    ap.add_argument("--seed",type=int,default=SEED)
    args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    f27=pd.read_csv(args.f27)
    needed={"subject","input_end_s","ch5_mean","time_to_onset_s"}
    if not needed.issubset(f27):raise ValueError(f"F27 missing columns {needed-set(f27)}")
    subjects=sorted(f27.subject.unique())
    rawdata={}
    audits=[]
    for subject in subjects:
        labels,signals=load_subject(args.wesad_root,subject)
        rawdata[subject]=(labels,signals)
        d=f27[f27.subject==subject]
        ends=d.input_end_s.to_numpy(float)
        target=d.ch5_mean.to_numpy(float)
        for name,arr in signals.items():
            v=means_in_10s(arr,FS[name],ends)
            good=np.isfinite(v)&np.isfinite(target)
            if good.sum()<20:continue
            rho=spearmanr(v[good],target[good]).statistic
            mae=float(np.mean(np.abs(v[good]-target[good])))
            # Compare scale and offset as well as rank: correlation alone
            # cannot establish physical channel identity.
            denom=float(np.std(v[good]))
            slope=float(np.cov(v[good],target[good],ddof=0)[0,1]/denom**2) if denom>1e-12 else np.nan
            intercept=float(np.mean(target[good])-slope*np.mean(v[good])) if np.isfinite(slope) else np.nan
            audits.append(dict(subject=subject,signal=name,n_matched=int(good.sum()),
                               spearman_rho=float(rho),mae_raw=mae,
                               linear_slope=slope,linear_intercept=intercept))
    audit=pd.DataFrame(audits)
    audit.to_csv(out/"F29_signal_mapping_audit.csv",index=False)
    summary=audit.groupby("signal").agg(n_subjects=("subject","nunique"),
          median_rho=("spearman_rho","median"),median_raw_mae=("mae_raw","median"),
          median_slope=("linear_slope","median"),median_intercept=("linear_intercept","median")).reset_index()
    summary=summary.sort_values("median_rho",ascending=False)
    summary.to_csv(out/"F29_signal_mapping_summary.csv",index=False)
    print("Candidate mapping (NOT verified):")
    print(summary.head(10).to_string(index=False))
    if args.signal is None:
        print("\nSTOP: inspect mapping and upstream preprocessing, then rerun with --signal NAME.")
        print("No pseudo-onset analysis was performed.")
        return
    if args.signal not in FS:raise ValueError(f"Unknown signal: {args.signal}")
    matches=audit[(audit.signal==args.signal)&(audit.spearman_rho>=args.min_correlation)]
    if matches.subject.nunique()<args.min_mapping_subjects:
        raise ValueError("Mapping not sufficiently supported by raw-window correlations. "
                         "Check timestamp offsets, preprocessing/scaling, and channel order.")
    # Require the actual stress onset to match a label 2 segment transition.
    real=[]
    controls=[]
    subject_audit=[]
    for subject in subjects:
        labels,signals=rawdata[subject]
        d=f27[f27.subject==subject]
        onset=float(np.median(d.input_end_s+d.time_to_onset_s))
        if np.max(np.abs(d.input_end_s+d.time_to_onset_s-onset))>1:
            raise ValueError(f"Nonconstant annotated onset for {subject}")
        idx=int(round(onset*700))
        # WESAD label 2 must start near this annotated onset.
        starts=np.flatnonzero((labels==2)&(np.r_[True,labels[:-1]!=2]))
        nearest=float(np.min(np.abs(starts/700-onset))) if len(starts) else np.inf
        if nearest>10:
            raise ValueError(f"F27 onset misaligned with raw stress label for {subject}: {nearest:.1f}s")
        sig=signals[args.signal];fs=FS[args.signal]
        actual=delta(sig,fs,onset)
        real.append(dict(subject=subject,actual_delta=actual,annotated_onset_s=onset,
                         raw_label_onset_offset_s=nearest))
        candidates=baseline_pseudos(labels,step=args.pseudo_step_seconds)
        # select up to K pseudo-onsets per subject reproducibly, avoid
        # treating multiple pseudo-onsets as independent subjects.
        if len(candidates)>args.max_pseudos_per_subject:
            candidates=sorted(rng.choice(candidates,args.max_pseudos_per_subject,replace=False))
        for pseudo in candidates:
            controls.append(dict(subject=subject,pseudo_onset_s=pseudo,
                                 pseudo_delta=delta(sig,fs,pseudo)))
        subject_audit.append(dict(subject=subject,n_pseudos=len(candidates),
                                  n_stress_onsets=len(starts),nearest_label_onset_s=nearest))
    real=pd.DataFrame(real);ctrl=pd.DataFrame(controls)
    real.to_csv(out/"F29_real_onset_deltas.csv",index=False)
    ctrl.to_csv(out/"F29_pseudo_onset_deltas.csv",index=False)
    pd.DataFrame(subject_audit).to_csv(out/"F29_control_coverage_audit.csv",index=False)
    # Participant-level control reference (median of pseudo events).
    pseudo=ctrl.groupby("subject").pseudo_delta.agg(["median","count"]).reset_index()
    comparison=real.merge(pseudo,on="subject",how="left")
    comparison["difference"]=comparison.actual_delta-comparison["median"]
    comparison.to_csv(out/"F29_subject_paired_comparison.csv",index=False)
    usable=comparison.dropna(subset=["difference"])
    vals=usable.difference.to_numpy(float)
    results=dict(signal=args.signal,n_subjects=int(len(subjects)),
                 n_subjects_with_controls=int(len(usable)),
                 n_pseudo_events=int(len(ctrl)),n_real_events=int(len(real)),
                 mean_paired_difference=float(np.mean(vals)) if len(vals) else None,
                 median_paired_difference=float(np.median(vals)) if len(vals) else None,
                 n_positive=int((vals>0).sum()),
                 ci95_subject_bootstrap=bootstrap_mean(vals,rng),
                 sign_test_p_exploratory=float(binomtest(int((vals>0).sum()),
                     int((vals!=0).sum()),.5).pvalue) if (vals!=0).any() else None,
                 control_design="Within-subject baseline-only pseudo onsets; per-subject pseudo median",
                 caveats=["Channel identity requires independent upstream mapping confirmation.",
                   "Baseline pseudo-onsets may differ from stress pre-onset in activity, circadian and protocol context.",
                   "Control events within a subject overlap and are not independent.",
                   "WESAD scheduled onset remains a potential confounder.",
                   "No prospective alarm specificity or false-alarm rate is established.",
                   "Exploratory reuse of F2.7-selected channel and horizon; not confirmatory.",
                   "No subject-independent classifier is trained in this experiment."])
    (out/"F29_results_and_limitations.json").write_text(json.dumps(results,indent=2))
    print("\nPaired participant-level result:\n",json.dumps(results,indent=2))
    print("Outputs:",out.resolve())

if __name__=="__main__":main()
