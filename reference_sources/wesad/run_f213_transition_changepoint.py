#!/usr/bin/env python3
"""F2.13: transition-conditional EDA threshold sensitivity and causal change-point diagnostics.

Retrospective WESAD lab protocol study. Strict label-0 feature histories; LOSO
held-out participants; training-only threshold and operating point selection.
No claims of protocol-independent or field prospective prediction.
"""
import argparse, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

FS=700
SUBJECTS=['S2','S3','S4','S5','S6','S7','S8','S9','S10','S11','S13','S14','S15','S16','S17']
FEATURES=['eda_level_change','eda_slope_30s','eda_slope_change','eda_cusum','transition_elapsed_s']

def runs(x, label):
    m=x==label
    return list(zip(np.flatnonzero(m & ~np.r_[False,m[:-1]]),
                    np.flatnonzero(m & ~np.r_[m[1:],False])+1))

def slope(a):
    z=np.arange(len(a),dtype=float); z-=z.mean()
    return float(np.dot(z,a-a.mean())/np.dot(z,z))

def load_subject(root,s):
    with (Path(root)/s/(s+'.pkl')).open('rb') as f:
        obj=pickle.load(f,encoding='latin1')
    e=np.asarray(obj['signal']['chest']['EDA']).reshape(-1)
    l=np.asarray(obj['label']).reshape(-1)
    n=min(len(e),len(l))//FS
    eda=np.nanmean(e[:n*FS].reshape(n,FS),axis=1)
    ll=l[:n*FS].reshape(n,FS)
    labels=np.where((ll==ll[:,:1]).all(axis=1),ll[:,0],-1).astype(int)
    return eda,labels

def make_ledger(root,subject,a):
    e,l=load_subject(root,subject)
    stress=runs(l,2)
    if not stress: raise ValueError(f'No stress onset for {subject}')
    onset=int(stress[0][0]); hist=a.recent_s+a.guard_s+a.reference_s
    trans_runs=runs(l,0)
    rows=[]
    for start,end in trans_runs:
        # The entire history must lie in one homogeneous transition run.
        for t in range(start+hist,end+1,a.step_s):
            recent=e[t-a.recent_s:t]
            ref=e[t-a.recent_s-a.guard_s-a.reference_s:t-a.recent_s-a.guard_s]
            if not np.isfinite(recent).all() or not np.isfinite(ref).all():continue
            # One-sided CUSUM of recent increments: reset when drift is negative.
            # Thresholds calibrated on TRAINING subjects, not this subject.
            inc=np.diff(recent)
            cs=0.; peak=0.
            for v in inc:
                cs=max(0.,cs+float(v))
                peak=max(peak,cs)
            lead=onset-t
            target=(a.lead_min_s<=lead<a.lead_max_s)
            control=(lead>=a.pseudo_exclusion_s)
            rows.append(dict(subject=subject,decision_s=int(t),stress_onset_s=onset,
                transition_run_start_s=int(start),transition_elapsed_s=int(t-start),
                seconds_to_onset=int(lead),target=bool(target),control=bool(control),
                history_label_0_seconds=int(hist),history_label_2_seconds=0,
                eda_level_change=float(np.median(recent)-np.median(ref)),
                eda_slope_30s=slope(recent),
                eda_slope_change=slope(recent)-slope(ref),
                eda_cusum=float(peak)))
    return pd.DataFrame(rows),dict(subject=subject,stress_onset_s=onset,
        transition_runs=len(trans_runs),n_targets=sum(x['target'] for x in rows),
        n_controls=sum(x['control'] for x in rows),
        control_exposure_h=sum(x['control'] for x in rows)*a.step_s/3600)

def events(df,feat,threshold,refractory):
    # Replay all eligible transition-only decision times chronologically.
    # Runs are separated by label boundaries; refractory is reset per run.
    if df.empty:return []
    out=[]
    for _,g in df.sort_values('decision_s').groupby('transition_run_start_s',sort=True):
        last=-np.inf
        for r in g.itertuples(index=False):
            t=r.decision_s
            if getattr(r,feat)>threshold and t-last>=refractory:
                out.append((int(t),int(r.seconds_to_onset),int(r.transition_run_start_s)))
                last=t
    return out

def metrics(df,feat,threshold,a):
    ev=events(df[df.seconds_to_onset>0],feat,threshold,a.refractory_s)
    # Target alarm can be suppressed by an earlier control alarm (refractory).
    detect=int(any(a.lead_min_s<=lead<a.lead_max_s for _,lead,_ in ev))
    false=sum(lead>=a.pseudo_exclusion_s for _,lead,_ in ev)
    hours=df.control.sum()*a.step_s/3600
    return detect,int(false),float(hours),ev

def auc_rank(pos,neg):
    if not len(pos) or not len(neg):return None
    vals=np.r_[pos,neg];r=rankdata(vals)
    return float((r[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wesad-root',required=True)
    p.add_argument('--output',default='results/tscl/F2_13_transition_changepoint')
    p.add_argument('--subjects',nargs='+',default=SUBJECTS)
    p.add_argument('--step-s',type=int,default=5)
    p.add_argument('--recent-s',type=int,default=30)
    p.add_argument('--reference-s',type=int,default=120)
    p.add_argument('--guard-s',type=int,default=10)
    p.add_argument('--lead-min-s',type=int,default=30)
    p.add_argument('--lead-max-s',type=int,default=60)
    p.add_argument('--pseudo-exclusion-s',type=int,default=90)
    p.add_argument('--refractory-s',type=int,default=60)
    p.add_argument('--quantiles',nargs='+',type=float,default=[0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.975,0.99,0.995,0.999])
    p.add_argument('--target-control-alarms-per-hour',type=float,default=1.0)
    a=p.parse_args()
    if not (0<a.step_s and 0<a.recent_s and 0<a.reference_s and 0<=a.guard_s and 0<a.refractory_s):p.error('invalid time parameters')
    if not (0<=a.lead_min_s<a.lead_max_s<=a.pseudo_exclusion_s):p.error('invalid onset/control interval')
    if not all(0<q<1 for q in a.quantiles):p.error('quantiles must be in (0,1)')
    if a.target_control_alarms_per_hour<0:p.error('alarm budget must be nonnegative')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    ledgers=[];audits=[]
    for s in a.subjects:
        d,audit=make_ledger(a.wesad_root,s,a)
        if d.empty:raise ValueError(f'No eligible transition windows for {s}')
        ledgers.append(d);audits.append(audit)
        print(f"{s}: target={audit['n_targets']}, control={audit['n_controls']}",flush=True)
    ledger=pd.concat(ledgers,ignore_index=True)
    pd.DataFrame(audits).to_csv(out/'F213_transition_coverage_audit.csv',index=False)
    ledger.to_csv(out/'F213_causal_score_ledger.csv',index=False)
    score_rows=[];sweep=[];selected=[];alarms=[];training_grid=[]
    for held in a.subjects:
        test=ledger[ledger.subject==held].copy()
        train=ledger[ledger.subject!=held]
        tc=train[train.control]
        for feat in FEATURES:
            x=test.loc[test.target,feat].to_numpy(float)
            y=test.loc[test.control,feat].to_numpy(float)
            score_rows.append(dict(subject=held,feature=feat,n_target=len(x),n_control=len(y),
                target_median=float(np.median(x)) if len(x) else np.nan,
                control_median=float(np.median(y)) if len(y) else np.nan,
                median_difference=float(np.median(x)-np.median(y)) if len(x) and len(y) else np.nan,
                within_subject_auc=auc_rank(x,y),
                control_p95=float(np.quantile(y,.95)) if len(y) else np.nan,
                target_max=float(np.max(x)) if len(x) else np.nan))
            if tc.empty:continue
            # Training-only quantile thresholds, evaluated across training subjects.
            candidates=[]
            for q in sorted(set(a.quantiles)):
                threshold=float(tc[feat].quantile(q))
                tr=[]
                for s,g in train.groupby('subject'):
                    de,fa,h,_=metrics(g,feat,threshold,a)
                    tr.append((de,fa,h))
                det=sum(z[0] for z in tr)
                fa=sum(z[1] for z in tr)
                h=sum(z[2] for z in tr)
                rate=fa/h if h>0 else np.inf
                candidates.append(dict(q=q,threshold=threshold,train_detected=det,
                    train_n_subjects=len(tr),train_false_alarms=fa,train_exposure_h=h,
                    train_control_alarms_per_hour=rate))
                training_grid.append(dict(held_out=held,feature=feat,**candidates[-1]))
                de_test,fa_test,h_test,ev=metrics(test,feat,threshold,a)
                sweep.append(dict(subject=held,feature=feat,quantile=q,threshold=threshold,
                    detected=de_test,control_alarms=fa_test,control_exposure_h=h_test,
                    control_alarms_per_hour=fa_test/h_test if h_test>0 else np.nan,
                    train_detected=det,train_control_alarms_per_hour=rate))
            # Predefined operating point: maximize training subject detections
            # under training pooled control alarm budget. Ties choose lower FAR,
            # then higher quantile. If infeasible, report NOT_FEASIBLE and use
            # conservative q=highest as diagnostic, not as a feasible solution.
            feasible=[z for z in candidates if z['train_control_alarms_per_hour']<=a.target_control_alarms_per_hour]
            if feasible:
                best=sorted(feasible,key=lambda z:(-z['train_detected'],z['train_control_alarms_per_hour'],-z['q']))[0]
                status='TRAINING_BUDGET_FEASIBLE'
            else:
                best=max(candidates,key=lambda z:z['q']);status='NO_TRAINING_BUDGET_FEASIBLE'
            de,fa,h,ev=metrics(test,feat,best['threshold'],a)
            selected.append(dict(subject=held,feature=feat,status=status,
                selected_quantile=best['q'],selected_threshold=best['threshold'],
                training_detected=best['train_detected'],training_control_alarms_per_hour=best['train_control_alarms_per_hour'],
                held_out_detected=de,held_out_control_alarms=fa,held_out_control_exposure_h=h,
                held_out_control_alarms_per_hour=fa/h if h>0 else np.nan))
            for t,lead,run_start in ev:
                alarms.append(dict(subject=held,feature=feat,alarm_s=t,seconds_to_onset=lead,
                    transition_run_start_s=run_start,
                    is_target=bool(a.lead_min_s<=lead<a.lead_max_s),
                    is_control=bool(lead>=a.pseudo_exclusion_s),
                    threshold=best['threshold'],selected_quantile=best['q']))
    scores=pd.DataFrame(score_rows);scores.to_csv(out/'F213_subject_score_separation.csv',index=False)
    pd.DataFrame(training_grid).to_csv(out/'F213_training_threshold_grid.csv',index=False)
    pd.DataFrame(sweep).to_csv(out/'F213_loso_threshold_sweep.csv',index=False)
    pd.DataFrame(selected).to_csv(out/'F213_nested_selected_operating_points.csv',index=False)
    pd.DataFrame(alarms,columns=['subject','feature','alarm_s','seconds_to_onset','transition_run_start_s','is_target','is_control','threshold','selected_quantile']).to_csv(out/'F213_selected_alarm_events.csv',index=False)
    results=[]
    for feat,g in pd.DataFrame(selected).groupby('feature'):
        h=float(g.held_out_control_exposure_h.sum());fa=int(g.held_out_control_alarms.sum())
        sg=scores[scores.feature==feat]
        results.append(dict(feature=feat,n_subjects=len(g),detected=int(g.held_out_detected.sum()),
            detection_fraction=float(g.held_out_detected.mean()),false_alarms=fa,
            control_exposure_h=h,control_alarms_per_hour=fa/h if h>0 else None,
            n_training_budget_feasible=int((g.status=='TRAINING_BUDGET_FEASIBLE').sum()),
            median_within_subject_auc=float(sg.within_subject_auc.median()),
            n_positive_median_difference=int((sg.median_difference>0).sum())))
    summary=dict(experiment='F2.13',n_subjects=len(a.subjects),
        target_decisions=int(ledger.target.sum()),control_decisions=int(ledger.control.sum()),
        threshold_quantiles=sorted(set(a.quantiles)),
        target_control_alarms_per_hour=a.target_control_alarms_per_hour,
        results=results,
        interpretation_constraints=[
            'Strict label-0 history prevents observed stress-label leakage but label 0 is not independently verified stress-free.',
            'Change-point statistic is a one-sided cumulative sum of 1-Hz EDA increments, not a calibrated physiological change-point probability.',
            'Transition elapsed time is a protocol-only negative-control comparator; high performance would imply protocol-phase confounding.',
            'Controls occur earlier than targets within the transition; there is no guaranteed elapsed-time common support.',
            'Quantile sweep is exploratory; selected threshold uses only other subjects and their target labels.',
            'Selection optimizes pooled training control-alarm budget; held-out budget may be violated.',
            'Alarm replay uses eligible homogeneous transition-history decisions only, not complete continuous real-world monitoring.',
            'Control alarm exposure is sampled decision-time coverage, not continuous field observation.',
            'One annotated stress onset per participant; overlapping decision windows are dependent.',
            'The study is retrospective and cannot establish protocol-independent prospective stress forecasting.'
        ])
    (out/'F213_summary_and_limitations.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2));print('Saved to',out.resolve())

if __name__=='__main__':main()
