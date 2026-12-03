#!/usr/bin/env python3
"""F2.7: within-participant onset-aligned physiology trajectories and control feasibility.

Run from project root: python run_f27_onset_trajectories.py
No retraining, no modification of prior results. Uses only curated pre-onset windows.
This dataset alone cannot support true pseudo-onset controls outside the curated interval.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

FEATURE_CHANNELS = [3,4,5,6,7]  # Anonymous channel indices; verify mapping in preprocessing
BINS = [(180,240),(120,180),(90,120),(60,90),(30,60),(0,30)]  # seconds to onset

def ci_cluster(v, rng, n=10000):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    if len(v)<2:return (np.nan,np.nan)
    means=rng.choice(v,size=(n,len(v)),replace=True).mean(axis=1)
    return tuple(np.quantile(means,[.025,.975]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/wesad_anticipatory/horizon_30s')
    p.add_argument('--output',default='results/tscl/F2_7_onset_trajectories')
    p.add_argument('--baseline-min',type=float,default=120.)
    p.add_argument('--baseline-max',type=float,default=240.)
    p.add_argument('--near-min',type=float,default=0.)
    p.add_argument('--near-max',type=float,default=30.)
    p.add_argument('--min-windows',type=int,default=3)
    args=p.parse_args()
    root=Path(args.data);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    X=np.load(root/'X.npy'); y=np.load(root/'y.npy').astype(int);meta=pd.read_csv(root/'metadata.csv')
    if not(len(X)==len(y)==len(meta)):raise ValueError('X/y/metadata length mismatch')
    if X.ndim!=3 or X.shape[2]<=max(FEATURE_CHANNELS):raise ValueError('Unexpected channel layout')
    onset_gap=meta.time_to_onset_s.to_numpy(float)
    if not np.allclose(meta.stress_onset_s-meta.input_end_s,onset_gap):raise ValueError('Onset metadata inconsistency')
    expected=((onset_gap>0)&(onset_gap<=30)).astype(int)
    if not np.array_equal(y,expected):raise ValueError('Target mismatch')
    if not np.all(onset_gap>=0):raise ValueError('Contains post-onset input windows')
    if not np.all(meta.input_label.to_numpy()==0):raise ValueError('Non-baseline input windows found')
    rng=np.random.default_rng(20261113)
    rows=[]
    for i in range(len(X)):
        x=X[i]
        rec=dict(index=i,subject=str(meta.iloc[i].subject),event_id=str(meta.iloc[i].event_id),
                 time_to_onset_s=float(onset_gap[i]),input_end_s=float(meta.iloc[i].input_end_s),
                 y=int(y[i]))
        for ch in FEATURE_CHANNELS:
            a=np.asarray(x[:,ch],float)
            rec[f'ch{ch}_mean']=float(np.mean(a))
            rec[f'ch{ch}_std']=float(np.std(a))
            rec[f'ch{ch}_slope_per_s']=float(np.polyfit(np.arange(len(a))/4.,a,1)[0])
        rows.append(rec)
    d=pd.DataFrame(rows)
    d.to_csv(out/'F27_window_features.csv',index=False)
    subjects=sorted(d.subject.unique())
    features=[c for c in d if c.startswith('ch')]
    # Standardization uses earlier baseline only within subject and event.
    normalized=[];audit=[]
    for (sub,event),g in d.groupby(['subject','event_id'],sort=True):
        baseline=g[(g.time_to_onset_s>args.baseline_min)&(g.time_to_onset_s<=args.baseline_max)]
        near=g[(g.time_to_onset_s>args.near_min)&(g.time_to_onset_s<=args.near_max)]
        audit.append(dict(subject=sub,event_id=event,n_windows=len(g),n_baseline=len(baseline),
            n_near=len(near),min_time_to_onset=float(g.time_to_onset_s.min()),
            max_time_to_onset=float(g.time_to_onset_s.max()),
            eligible=int(len(baseline)>=args.min_windows and len(near)>=args.min_windows)))
        if len(baseline)<args.min_windows:continue
        z=g[['subject','event_id','time_to_onset_s','index','y']].copy()
        for f in features:
            mu=baseline[f].mean();sd=baseline[f].std(ddof=1)
            z[f+'_baseline_centered']=g[f].to_numpy()-mu
            # Use baseline-only z scaling; undefined for zero variance.
            z[f+'_z']=((g[f]-mu)/sd).to_numpy() if np.isfinite(sd) and sd>1e-10 else np.nan
        normalized.append(z)
    audit=pd.DataFrame(audit)
    audit.to_csv(out/'F27_subject_event_coverage_audit.csv',index=False)
    if not normalized:
        (out/'F27_feasibility.json').write_text(json.dumps({'status':'No eligible baseline segments','audit_only':True},indent=2))
        print('No eligible baselines; audit saved.');return
    z=pd.concat(normalized,ignore_index=True)
    z.to_csv(out/'F27_baseline_normalized_windows.csv',index=False)
    trajectories=[]
    for (sub,event),g in z.groupby(['subject','event_id']):
        for lo,hi in BINS:
            q=g[(g.time_to_onset_s>lo)&(g.time_to_onset_s<=hi)]
            for f in features:
                vals=q[f+'_z'].to_numpy(float)
                trajectories.append(dict(subject=sub,event_id=event,feature=f,bin_lo=lo,bin_hi=hi,
                   n_windows=len(q),mean_z=float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan))
    tr=pd.DataFrame(trajectories)
    tr.to_csv(out/'F27_subject_trajectories.csv',index=False)
    group=[]
    for (f,lo,hi),g in tr.groupby(['feature','bin_lo','bin_hi']):
        vals=g.mean_z.dropna().to_numpy()
        a,b=ci_cluster(vals,rng)
        group.append(dict(feature=f,bin_lo=lo,bin_hi=hi,n_subject_events=len(vals),
            mean_z=float(vals.mean()) if len(vals) else np.nan,ci95_low=a,ci95_high=b))
    pd.DataFrame(group).to_csv(out/'F27_group_trajectories.csv',index=False)
    comparisons=[]
    for (sub,event),g in d.groupby(['subject','event_id']):
        base=g[(g.time_to_onset_s>args.baseline_min)&(g.time_to_onset_s<=args.baseline_max)]
        near=g[(g.time_to_onset_s>args.near_min)&(g.time_to_onset_s<=args.near_max)]
        if min(len(base),len(near))<args.min_windows:continue
        for f in features:
            comparisons.append(dict(subject=sub,event_id=event,feature=f,
                delta_near_minus_baseline=float(near[f].mean()-base[f].mean()),
                n_near=len(near),n_baseline=len(base)))
    cmp=pd.DataFrame(comparisons)
    cmp.to_csv(out/'F27_subject_baseline_comparisons.csv',index=False)
    tests=[]
    for f,g in cmp.groupby('feature'):
        vals=g.delta_near_minus_baseline.to_numpy(float)
        if len(vals)<3 or np.allclose(vals,0):pv=np.nan
        else:pv=float(wilcoxon(vals,alternative='two-sided').pvalue)
        a,b=ci_cluster(vals,rng)
        npos=int((vals>0).sum());nneg=int((vals<0).sum());nt= npos+nneg
        tests.append(dict(feature=f,n_subject_events=len(vals),mean_delta=float(vals.mean()),
           median_delta=float(np.median(vals)),n_increase=npos,n_decrease=nneg,
           ci95_low=a,ci95_high=b,wilcoxon_p_exploratory=pv,
           sign_test_p_exploratory=float(binomtest(npos,nt,.5).pvalue) if nt else np.nan))
    tests=pd.DataFrame(tests)
    # Holm across features for each test family; descriptive exploratory inference.
    for src,dst in [('wilcoxon_p_exploratory','wilcoxon_p_holm'),('sign_test_p_exploratory','sign_test_p_holm')]:
        vals=tests[src].to_numpy(float);adj=np.full(len(vals),np.nan)
        order=np.flatnonzero(np.isfinite(vals));order=order[np.argsort(vals[order])]
        current=0
        for j,idx in enumerate(order):
            current=max(current,min(1.,(len(order)-j)*vals[idx]));adj[idx]=current
        tests[dst]=adj
    tests.to_csv(out/'F27_subject_level_tests.csv',index=False)
    report=dict(n_windows=len(d),n_subjects=len(subjects),n_subject_events=len(audit),
        eligible_subject_events=int(audit.eligible.sum()),
        baseline_seconds=[args.baseline_min,args.baseline_max],near_seconds=[args.near_min,args.near_max],
        control_feasibility='Not established: curated pre-onset windows alone cannot validate non-stress pseudo-onset controls.',
        important_limitations=[
          'Time-to-onset is defined relative to scheduled laboratory stress onset.',
          'Pre-onset trajectories may reflect task preparation, motion, or protocol transitions.',
          'Windows overlap; inferential units are subject-events, not windows.',
          'Each subject may have only one event; no within-subject independent control event.',
          'Baseline and near-onset ranges must both be present; see coverage audit.',
          'Feature channels are indexed, not physiological sensor names; verify upstream channel mapping.',
          'This is a descriptive exploratory analysis, not causal onset anticipation.',
          'Pseudo-onset negative controls require separate raw non-stress intervals and event annotations.'])
    (out/'F27_feasibility.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2));print('\nTests:\n',tests.to_string(index=False))
    print('\nOutputs:',out.resolve())
if __name__=='__main__':main()
