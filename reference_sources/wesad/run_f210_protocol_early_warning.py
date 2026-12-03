#!/usr/bin/env python3
"""F2.10: WESAD chronological EDA early-warning, LOSO and protocol controls.

Uses ORIGINAL WESAD/Sx/Sx.pkl. No onset information is used in feature
computation, threshold calibration, or held-out prediction. Onsets/labels
are used ONLY for retrospective scoring and selecting training examples.

Warning: only baseline-labelled periods are eligible for negative scoring;
this is not an estimate of false alarms in free-living everyday activity.
"""
import argparse, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, average_precision_score

SEED=21042

def read_subject(root, s):
    path=Path(root)/s/(s+'.pkl')
    with path.open('rb') as f: data=pickle.load(f,encoding='latin1')
    eda=np.asarray(data['signal']['chest']['EDA'],dtype=float).ravel()
    labels=np.asarray(data['label'],dtype=int).ravel()
    n=min(len(eda),len(labels))//700
    # EDA is low-frequency; 1 Hz bin means are sufficient for the temporal statistic.
    e=eda[:n*700].reshape(n,700).mean(axis=1)
    l=labels[:n*700].reshape(n,700)
    stable=np.where(np.all(l==l[:,0,None],axis=1),l[:,0],-1)
    return e,stable

def runs(mask):
    a=np.asarray(mask,dtype=bool)
    return list(zip(np.flatnonzero(a&~np.r_[False,a[:-1]]),
                    np.flatnonzero(a&~np.r_[a[1:],False])+1))

def make_features(eda,labels,step=5):
    """Causal 30s median - median from [t-180,t-60); end t exclusive.
    No held-out participant fitted baseline statistics; each local history
    is used only up to the current timestamp.
    """
    rows=[]
    base_runs=runs(labels==1)
    if not base_runs: return pd.DataFrame(),None,None
    # Use first substantial baseline run as protocol anchor; no onset alignment.
    eligible=[(a,b) for a,b in base_runs if b-a>=240]
    if not eligible:return pd.DataFrame(),None,None
    anchor=eligible[0][0]
    starts=np.flatnonzero((labels==2)&np.r_[True,labels[:-1]!=2])
    onset=int(starts[0]) if len(starts) else None
    for t in range(180,len(eda)+1,step):
        # Feature computed only from samples before t.
        recent=eda[t-30:t]
        reference=eda[t-180:t-60]
        if not np.all(np.isfinite(recent)) or not np.all(np.isfinite(reference)):continue
        score=float(np.median(recent)-np.median(reference))
        # Baseline controls must have ALL history in continuous baseline.
        control=bool(np.all(labels[t-180:t]==1))
        # Pre-onset label may include transition (label 0): keep as audit.
        near=bool(onset is not None and onset-60<=t<=onset-30)
        if not control and not near:continue
        rows.append(dict(t=t,elapsed_s=t-anchor,eda_change=score,
                         is_control=int(control),is_pre_onset=int(near),
                         history_baseline_fraction=float(np.mean(labels[t-180:t]==1)),
                         recent_baseline_fraction=float(np.mean(labels[t-30:t]==1))))
    return pd.DataFrame(rows),onset,anchor

def model_fit(df,which):
    cols={'time':['elapsed_s'],'eda':['eda_change'],'combined':['elapsed_s','eda_change']}[which]
    # No splines on EDA. Time spline allows nonlinear laboratory protocol effect.
    transforms=[]
    if 'elapsed_s' in cols:
        transforms.append(('time',make_pipeline(SplineTransformer(n_knots=4,degree=3,include_bias=False),StandardScaler()),['elapsed_s']))
    if 'eda_change' in cols:
        transforms.append(('eda',StandardScaler(),['eda_change']))
    prep=ColumnTransformer(transforms)
    m=make_pipeline(prep,LogisticRegression(C=1,max_iter=3000,random_state=SEED))
    m.fit(df[cols],df['y'].astype(int))
    return m,cols

def alarms(t,score,threshold,refractory=60):
    """Causal alarm times with refractory, time in seconds."""
    out=[];last=-10**9
    for ti,si in zip(t,score):
        if si>=threshold and ti-last>=refractory:
            out.append(int(ti));last=int(ti)
    return out

def bootstrap_subject(df,col,n=5000,seed=SEED):
    rng=np.random.default_rng(seed)
    v=df[col].dropna().to_numpy(float)
    if not len(v):return [None,None]
    x=rng.choice(v,size=(n,len(v)),replace=True).mean(axis=1)
    return [float(q) for q in np.quantile(x,[.025,.975])]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wesad-root',required=True)
    p.add_argument('--f27',default='results/tscl/F2_7_onset_trajectories/F27_window_features.csv')
    p.add_argument('--output',default='results/tscl/F2_10_protocol_early_warning')
    p.add_argument('--target-false-alarms-per-hour',type=float,default=1.)
    p.add_argument('--refractory-seconds',type=int,default=60)
    p.add_argument('--stride-seconds',type=int,default=5)
    args=p.parse_args()
    if args.target_false_alarms_per_hour<=0:raise ValueError('Target false alarms/hour must be positive')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    f27=pd.read_csv(args.f27)
    subjects=sorted(f27.subject.unique())
    per={};audit=[]
    for s in subjects:
        e,l=read_subject(args.wesad_root,s)
        d,onset,anchor=make_features(e,l,args.stride_seconds)
        if d.empty or onset is None:raise ValueError(f'No usable features or stress onset for {s}')
        # Verify annotated onset independently. No leakage into predictor.
        meta=f27[f27.subject==s]
        annotated=float(np.median(meta.input_end_s+meta.time_to_onset_s))
        if abs(annotated-onset)>10:raise ValueError(f'Onset mismatch {s}: {annotated} vs {onset}')
        d['subject']=s;d['onset_s']=onset
        # Remove any overlap from negative training examples.
        d['y']=np.where(d.is_pre_onset==1,1,0)
        d=d[(d.is_pre_onset==1)|(d.is_control==1)].copy()
        per[s]=d
        audit.append(dict(subject=s,onset_s=onset,annotated_onset_s=annotated,
                          protocol_anchor_s=anchor,baseline_control_windows=int(((d.y==0)&(d.is_control==1)).sum()),
                          pre_onset_windows=int((d.y==1).sum()),
                          min_pre_onset_history_baseline_fraction=float(d.loc[d.y==1,'history_baseline_fraction'].min()) if (d.y==1).any() else None,
                          pre_onset_elapsed_min=float(d.loc[d.y==1,'elapsed_s'].min()) if (d.y==1).any() else None,
                          pre_onset_elapsed_max=float(d.loc[d.y==1,'elapsed_s'].max()) if (d.y==1).any() else None,
                          baseline_elapsed_min=float(d.loc[d.y==0,'elapsed_s'].min()) if (d.y==0).any() else None,
                          baseline_elapsed_max=float(d.loc[d.y==0,'elapsed_s'].max()) if (d.y==0).any() else None))
    audit=pd.DataFrame(audit)
    audit.to_csv(out/'F210_coverage_and_protocol_overlap.csv',index=False)
    predictions=[];subject_results=[];alarm_rows=[]
    for held in subjects:
        train=pd.concat([v for s,v in per.items() if s!=held],ignore_index=True)
        test=per[held].copy()
        if train.y.nunique()<2:raise ValueError('Training requires both classes')
        for which in ['time','eda','combined']:
            m,cols=model_fit(train,which)
            train_score=m.predict_proba(train[cols])[:,1]
            test_score=m.predict_proba(test[cols])[:,1]
            test['score']=test_score
            test['model']=which
            predictions.append(test[['subject','t','onset_s','elapsed_s','eda_change','is_control','is_pre_onset','history_baseline_fraction','y','score','model']].copy())
            # Calibration: training BASELINE controls only. Quantile is a heuristic
            # window-wise candidate; actual FAR depends on refractory + dependence.
            control_train=train.y.to_numpy()==0
            baseline_duration_hours=control_train.sum()*args.stride_seconds/3600
            # Select threshold using training participant pooled chronological
            # baseline alarm counts, not the held-out participant.
            candidates=np.unique(np.r_[0.,np.quantile(train_score[control_train],np.linspace(0,1,301)),1.0000001])
            chosen=1.0000001
            for threshold in candidates:
                false_count=0
                for s in subjects:
                    if s==held:continue
                    dd=per[s]
                    sc=m.predict_proba(dd[cols])[:,1]
                    neg=dd.y.to_numpy()==0
                    false_count+=len(alarms(dd.loc[neg,'t'].to_numpy(),sc[neg],threshold,args.refractory_seconds))
                if false_count/max(baseline_duration_hours,1e-9)<=args.target_false_alarms_per_hour:
                    chosen=float(threshold);break
            # Test only contiguous baseline controls for false alarm counting.
            neg=test[test.y==0].sort_values('t')
            pos=test[test.y==1].sort_values('t')
            fa=alarms(neg.t.to_numpy(),neg.score.to_numpy(),chosen,args.refractory_seconds)
            # Detection: score exceeds threshold at least once in 30-60s band.
            hits=alarms(pos.t.to_numpy(),pos.score.to_numpy(),chosen,args.refractory_seconds)
            hours=len(neg)*args.stride_seconds/3600
            for t in fa:alarm_rows.append(dict(subject=held,model=which,t=t,type='baseline_false_alarm',threshold=chosen))
            for t in hits:alarm_rows.append(dict(subject=held,model=which,t=t,type='pre_onset_alarm',threshold=chosen))
            # LOSO AUROC on held subject is highly protocol-dependent; report only if both classes.
            auc=float(roc_auc_score(test.y,test.score)) if test.y.nunique()==2 else np.nan
            ap=float(average_precision_score(test.y,test.score)) if test.y.nunique()==2 else np.nan
            subject_results.append(dict(subject=held,model=which,threshold=chosen,
                  detected_30_60=int(len(hits)>0),first_alarm_lead_s=int(test.onset_s.iloc[0]-min(hits)) if hits else np.nan,
                  baseline_false_alarms=len(fa),baseline_hours=hours,
                  false_alarms_per_baseline_hour=len(fa)/hours if hours>0 else np.nan,
                  auc_within_subject=auc,auprc_within_subject=ap,
                  n_pre_onset=len(pos),n_baseline=len(neg)))
    preds=pd.concat(predictions,ignore_index=True)
    preds.to_csv(out/'F210_loso_window_predictions.csv',index=False)
    pd.DataFrame(alarm_rows,columns=['subject','model','t','type','threshold']).to_csv(out/'F210_alarm_events.csv',index=False)
    res=pd.DataFrame(subject_results)
    res.to_csv(out/'F210_loso_subject_results.csv',index=False)
    aggregate=[]
    for name,g in res.groupby('model'):
        total_hours=g.baseline_hours.sum()
        aggregate.append(dict(model=name,n_subjects=len(g),detected=int(g.detected_30_60.sum()),
           detection_fraction=float(g.detected_30_60.mean()),
           detection_ci95_subject_bootstrap=bootstrap_subject(g,'detected_30_60'),
           total_baseline_hours=float(total_hours),total_false_alarms=int(g.baseline_false_alarms.sum()),
           pooled_false_alarms_per_hour=float(g.baseline_false_alarms.sum()/total_hours) if total_hours else None,
           mean_subject_auc=float(g.auc_within_subject.mean()),
           mean_subject_auprc=float(g.auprc_within_subject.mean())))
    (out/'F210_aggregate_results.json').write_text(json.dumps(aggregate,indent=2))
    limitations={'feature':'causal median(chest EDA t-30:t) - median(chest EDA t-180:t-60)',
       'time_covariate':'elapsed seconds since first long baseline run; proxy for laboratory protocol timing',
       'positives':'prediction endpoints 30-60 seconds before first raw stress-label onset',
       'negative_controls':'only fully baseline-labelled history, not all non-stress time',
       'alarm_refractory_seconds':args.refractory_seconds,
       'threshold_selection':'LOSO training-subject baseline alarm-rate budget; no held-out threshold fitting',
       'critical_limitations':[
        'Time-to-onset used only for retrospective target labeling and evaluation, not features.',
        'Causal local EDA baseline uses past-only data; no subject-specific future data.',
        'A model trained on a single scheduled stress onset per subject can learn protocol schedule.',
        'Baseline-only negative intervals may not overlap the positive elapsed-time range; inspect coverage audit.',
        'AUC is susceptible to time confounding and label construction.',
        'Reported false alarms per hour are BASELINE-only, not free-living or transition periods.',
        'A 30-60 second alarm band does not establish 60 second warning lead.',
        'Training threshold calibration uses repeated overlapping windows; alarm refractory partially mitigates.',
        'LOSO fold-level baseline durations may be short, yielding imprecise false-alarm estimates.',
        'Only one stress event per subject; estimates are exploratory and not independent prospective validation.']}
    (out/'F210_protocol_and_limitations.json').write_text(json.dumps(limitations,indent=2))
    print('F2.10 complete:',out.resolve())
    print(pd.DataFrame(aggregate).to_string(index=False))
    print('IMPORTANT: inspect F210_coverage_and_protocol_overlap.csv before interpreting model comparisons.')

if __name__=='__main__':main()
