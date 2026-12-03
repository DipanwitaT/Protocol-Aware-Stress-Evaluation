#!/usr/bin/env python3
"""F2.11: label-level leakage audit, protocol support and cautious EDA alarm evaluation.

Input: original WESAD pickle recordings, optionally F27 feature metadata.
Output: reproducible coverage audit, causal window ledger, common-support audit,
        and LOSO EDA-only exploratory alarm evaluation on baseline-labelled exposure.

IMPORTANT: No protocol-matched AUROC is computed if elapsed-time common support
is absent. Pre-onset label-0 windows are explicitly reported, not called baseline.
"""
import argparse, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd

SEED=21142

def runs(mask):
    a=np.asarray(mask,bool)
    return list(zip(np.flatnonzero(a & ~np.r_[False,a[:-1]]),
                    np.flatnonzero(a & ~np.r_[a[1:],False])+1))

def read_subject(root, subject):
    p=Path(root)/subject/(subject+'.pkl')
    with p.open('rb') as f: data=pickle.load(f,encoding='latin1')
    eda=np.asarray(data['signal']['chest']['EDA'],float).ravel()
    labels=np.asarray(data['label'],int).ravel()
    n=min(len(eda),len(labels))//700
    eda=eda[:n*700].reshape(n,700).mean(axis=1)
    lab=labels[:n*700].reshape(n,700)
    stable=np.where(np.all(lab==lab[:,[0]],axis=1),lab[:,0],-1)
    return eda,stable

def count_alarms(times,scores,threshold,refractory,allowed=None):
    # No implicit bridging across excluded periods; candidate timestamps are
    # explicitly sorted and refractory only suppresses later alarms.
    last=-np.inf; alarms=[]
    for t,score in zip(times,scores):
        if np.isfinite(score) and score>=threshold and t-last>=refractory:
            alarms.append(float(t));last=float(t)
    return alarms

def subject_windows(eda,labels,subject,stride,lead_low,lead_high,history,anchor_min):
    base_runs=[(a,b) for a,b in runs(labels==1) if b-a>=anchor_min]
    if not base_runs:raise ValueError(f'{subject}: no substantial baseline run')
    anchor=base_runs[0][0]
    stress_starts=np.flatnonzero((labels==2)&np.r_[True,labels[:-1]!=2])
    if len(stress_starts)==0:raise ValueError(f'{subject}: no stress onset')
    onset=int(stress_starts[0])
    rows=[]
    # Samples [t-history,t) are strictly in the past of decision t.
    for t in range(history,len(eda)+1,stride):
        seg=labels[t-history:t]
        if len(seg)!=history:continue
        recent=eda[t-30:t]
        ref=eda[t-180:t-60]
        if not (np.isfinite(recent).all() and np.isfinite(ref).all()):continue
        is_positive=(onset-lead_high<=t<=onset-lead_low)
        is_control=bool(np.all(seg==1)) and t<onset
        if not (is_positive or is_control):continue
        if is_positive and is_control: # cannot be both in clean comparison
            raise ValueError(f'{subject}: positive/control overlap at t={t}')
        counts={str(k):int(np.sum(seg==k)) for k in [-1,0,1,2,3,4]}
        rows.append(dict(subject=subject,t=int(t),onset_s=onset,anchor_s=anchor,
            elapsed_s=t-anchor,lead_s=onset-t,positive=int(is_positive),
            control=int(is_control),eda_change=float(np.median(recent)-np.median(ref)),
            history_baseline_fraction=float(np.mean(seg==1)),
            history_stress_seconds=counts['2'],history_transition_seconds=counts['0'],
            history_other_seconds=int(np.sum(~np.isin(seg,[0,1,2]))),
            history_mixed_seconds=counts['-1'],
            recent_stress_seconds=int(np.sum(labels[t-30:t]==2)),
            recent_transition_seconds=int(np.sum(labels[t-30:t]==0)),
            recent_baseline_seconds=int(np.sum(labels[t-30:t]==1)),
            label_at_decision=int(labels[t-1]),
            history_all_baseline=int(np.all(seg==1))))
    return pd.DataFrame(rows),onset,anchor,base_runs

def alarm_count_on_controls(df,threshold,refractory,stride):
    """Reset refractory at gaps in eligible baseline exposure."""
    df=df.sort_values('t');count=0;last=-np.inf;prev=None;times=[]
    for r in df.itertuples():
        if prev is None or r.t-prev>stride:
            last=-np.inf
        if r.eda_change>=threshold and r.t-last>=refractory:
            count+=1;times.append(int(r.t));last=r.t
        prev=r.t
    return count,times

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wesad-root',required=True)
    p.add_argument('--f27',default='results/tscl/F2_7_onset_trajectories/F27_window_features.csv')
    p.add_argument('--output',default='results/tscl/F2_11_leakage_protocol_audit')
    p.add_argument('--stride-seconds',type=int,default=5)
    p.add_argument('--lead-min-seconds',type=int,default=30)
    p.add_argument('--lead-max-seconds',type=int,default=60)
    p.add_argument('--history-seconds',type=int,default=180)
    p.add_argument('--protocol-bin-seconds',type=int,default=60)
    p.add_argument('--refractory-seconds',type=int,default=60)
    p.add_argument('--target-false-alarms-per-hour',type=float,default=1.)
    args=p.parse_args()
    if not (0<args.lead_min_seconds<args.lead_max_seconds):raise ValueError('Invalid lead interval')
    if args.history_seconds!=180:raise ValueError('Current feature uses exactly 180 seconds of history')
    if args.stride_seconds<1 or args.protocol_bin_seconds<1:raise ValueError('Invalid stride/bin')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    f27=pd.read_csv(args.f27)
    subjects=sorted(f27.subject.unique())
    allrows=[]; audits=[];label_runs=[]
    for s in subjects:
        eda,lab=read_subject(args.wesad_root,s)
        d,onset,anchor,baseline_runs=subject_windows(eda,lab,s,args.stride_seconds,
            args.lead_min_seconds,args.lead_max_seconds,args.history_seconds,240)
        if d.empty:raise ValueError(f'{s}: no eligible windows')
        annotated=np.median((f27.loc[f27.subject==s,'input_end_s']+
                             f27.loc[f27.subject==s,'time_to_onset_s']).to_numpy(float))
        if abs(annotated-onset)>10:raise ValueError(f'{s}: onset alignment mismatch')
        pos=d[d.positive==1];neg=d[d.control==1]
        if pos.empty or neg.empty:raise ValueError(f'{s}: missing positive or negative windows')
        pos_min,pos_max=pos.elapsed_s.min(),pos.elapsed_s.max()
        neg_min,neg_max=neg.elapsed_s.min(),neg.elapsed_s.max()
        overlap=max(0,min(pos_max,neg_max)-max(pos_min,neg_min))
        audits.append(dict(subject=s,onset_s=onset,annotated_onset_s=annotated,
          protocol_anchor_s=anchor,n_positive=len(pos),n_control=len(neg),
          positive_history_all_baseline=int(pos.history_all_baseline.sum()),
          positive_history_with_stress=int((pos.history_stress_seconds>0).sum()),
          positive_history_with_transition=int((pos.history_transition_seconds>0).sum()),
          positive_history_with_other=int((pos.history_other_seconds>0).sum()),
          positive_history_with_mixed=int((pos.history_mixed_seconds>0).sum()),
          positive_recent_with_stress=int((pos.recent_stress_seconds>0).sum()),
          positive_recent_with_transition=int((pos.recent_transition_seconds>0).sum()),
          positive_elapsed_min=int(pos_min),positive_elapsed_max=int(pos_max),
          control_elapsed_min=int(neg_min),control_elapsed_max=int(neg_max),
          within_subject_elapsed_overlap_seconds=int(overlap),
          baseline_exposure_hours=len(neg)*args.stride_seconds/3600))
        for label in sorted(set(lab)):
            for a,b in runs(lab==label):
                label_runs.append(dict(subject=s,label=int(label),start_s=int(a),end_s=int(b),duration_s=int(b-a),
                                       relative_to_onset_start_s=int(a-onset),relative_to_onset_end_s=int(b-onset)))
        allrows.append(d)
    df=pd.concat(allrows,ignore_index=True)
    audit=pd.DataFrame(audits)
    audit.to_csv(out/'F211_subject_label_and_overlap_audit.csv',index=False)
    pd.DataFrame(label_runs).to_csv(out/'F211_raw_label_runs.csv',index=False)
    df.to_csv(out/'F211_causal_window_ledger.csv',index=False)
    # Common support by absolute protocol time, per held-out subject and
    # within-subject. A negative example in a different subject is not
    # automatically an adequate protocol-matched control.
    support=[]
    for held in subjects:
        test=df[df.subject==held];train=df[df.subject!=held]
        trpos=train[train.positive==1];trneg=train[train.control==1]
        tp=test[test.positive==1];tn=test[test.control==1]
        binwidth=args.protocol_bin_seconds
        pbins=set((tp.elapsed_s//binwidth).astype(int))
        within_bins=set((tn.elapsed_s//binwidth).astype(int))
        training_neg_bins=set((trneg.elapsed_s//binwidth).astype(int))
        training_pos_bins=set((trpos.elapsed_s//binwidth).astype(int))
        support.append(dict(subject=held,n_positive=len(tp),n_control=len(tn),
            n_positive_bins=len(pbins),n_within_subject_shared_bins=len(pbins&within_bins),
            n_training_negative_shared_bins=len(pbins&training_neg_bins),
            n_training_positive_shared_bins=len(pbins&training_pos_bins),
            within_subject_matchable=int(bool(pbins&within_bins)),
            training_protocol_matchable=int(bool(pbins&training_neg_bins)),
            positive_bin_ids=';'.join(map(str,sorted(pbins))),
            train_control_bin_ids=';'.join(map(str,sorted(training_neg_bins)))))
    support=pd.DataFrame(support)
    support.to_csv(out/'F211_protocol_common_support.csv',index=False)
    # Additional strict check: no positive has any training control within
    # +/- one protocol bin of its elapsed time.
    strict=[]
    for held in subjects:
        pos=df[(df.subject==held)&(df.positive==1)]
        neg=df[(df.subject!=held)&(df.control==1)]
        nt=neg.elapsed_s.to_numpy(float)
        for r in pos.itertuples():
            closest=float(np.min(np.abs(nt-r.elapsed_s))) if len(nt) else np.nan
            strict.append(dict(subject=held,t=r.t,lead_s=r.lead_s,elapsed_s=r.elapsed_s,
                 nearest_training_control_time_distance_s=closest,
                 training_control_within_bin=int(closest<=args.protocol_bin_seconds)))
    strict=pd.DataFrame(strict)
    strict.to_csv(out/'F211_nearest_control_time_distances.csv',index=False)
    # If strict common support is absent, refuse to report protocol-matched
    # classification metrics; generate a diagnostic only.
    any_support=bool(strict.training_control_within_bin.any())
    # Exploratory EDA-only fixed causal score: train-only threshold calibration
    # on continuous baseline episodes, never on held-out onset outcomes.
    alarms=[];rows=[]
    for held in subjects:
        train=df[(df.subject!=held)&(df.control==1)]
        test=df[df.subject==held]
        # Candidate thresholds include +inf, ensuring an attainable FAR budget.
        candidates=np.unique(np.r_[np.quantile(train.eda_change,np.linspace(0,1,301)),
                                    np.nextafter(train.eda_change.max(),np.inf)])
        threshold=float(candidates[-1])
        for th in candidates:
            n=0
            for s,g in train.groupby('subject'):
                cnt,_=alarm_count_on_controls(g,th,args.refractory_seconds,args.stride_seconds)
                n+=cnt
            exposure=len(train)*args.stride_seconds/3600
            if n/exposure<=args.target_false_alarms_per_hour:
                threshold=float(th);break
        control=test[test.control==1].sort_values('t')
        pos=test[test.positive==1].sort_values('t')
        nf,fa=alarm_count_on_controls(control,threshold,args.refractory_seconds,args.stride_seconds)
        # Candidate alarm decisions strictly in [onset-60,onset-30],
        # no data from t or later enter the causal score.
        hits=count_alarms(pos.t.to_numpy(),pos.eda_change.to_numpy(),threshold,args.refractory_seconds)
        for t in fa:alarms.append(dict(subject=held,t=t,type='baseline_false_alarm',threshold=threshold))
        for t in hits:alarms.append(dict(subject=held,t=t,type='pre_onset_alarm',threshold=threshold))
        rows.append(dict(subject=held,threshold=threshold,detected_30_60=int(bool(hits)),
            first_alarm_lead_s=float(pos.onset_s.iloc[0]-hits[0]) if hits else np.nan,
            baseline_false_alarms=nf,baseline_hours=len(control)*args.stride_seconds/3600,
            baseline_false_alarms_per_hour=nf/(len(control)*args.stride_seconds/3600),
            n_pre_onset=len(pos),n_baseline=len(control),
            positive_history_stress_contaminated=int((pos.history_stress_seconds>0).any()),
            positive_history_transition_contaminated=int((pos.history_transition_seconds>0).any()),
            protocol_matched_comparison_identifiable=int(bool(support.loc[support.subject==held,'training_protocol_matchable'].iloc[0]))))
    res=pd.DataFrame(rows)
    res.to_csv(out/'F211_loso_eda_alarm_diagnostic.csv',index=False)
    pd.DataFrame(alarms,columns=['subject','t','type','threshold']).to_csv(out/'F211_alarm_events.csv',index=False)
    # Do not conflate a within-subject baseline comparison with protocol matched
    # performance. Alarm diagnostic is unadjusted and explicitly labeled.
    total_hours=float(res.baseline_hours.sum())
    summary=dict(n_subjects=len(subjects),n_positive_windows=int(df.positive.sum()),
        n_control_windows=int(df.control.sum()),
        subjects_with_training_protocol_bin_support=int(support.training_protocol_matchable.sum()),
        positive_windows_with_training_control_within_bin=int(strict.training_control_within_bin.sum()),
        positive_windows_with_stress_in_history=int((df.loc[df.positive==1,'history_stress_seconds']>0).sum()),
        positive_windows_with_transition_in_history=int((df.loc[df.positive==1,'history_transition_seconds']>0).sum()),
        positive_windows_with_stress_in_recent_30s=int((df.loc[df.positive==1,'recent_stress_seconds']>0).sum()),
        positive_windows_with_transition_in_recent_30s=int((df.loc[df.positive==1,'recent_transition_seconds']>0).sum()),
        protocol_matched_auc='NOT_IDENTIFIABLE' if not any_support else 'NOT_ESTIMATED_REQUIRES_EXPLICIT_MATCHED_DESIGN',
        eda_only_unadjusted_detected=int(res.detected_30_60.sum()),
        eda_only_unadjusted_detection_fraction=float(res.detected_30_60.mean()),
        eligible_baseline_hours=total_hours,
        eda_only_baseline_false_alarms=int(res.baseline_false_alarms.sum()),
        eda_only_baseline_false_alarms_per_hour=float(res.baseline_false_alarms.sum()/total_hours),
        limitations=[
            'Original WESAD labels are experimental task annotations; label 0 may include preparation and is not verified stress-free.',
            'Strictly past-only features prevent post-decision leakage but not psychological anticipatory confounding.',
            'Chronological replay on scheduled laboratory data is retrospective, not prospective field validation.',
            'No protocol-matched AUROC should be reported without common support.',
            'Unadjusted EDA alarm diagnostics compare late pre-onset versus earlier baseline protocol phases.',
            'Baseline-only false alarm rate excludes transition, amusement, and daily living.',
            'Each participant has only one annotated stress onset; alarms are not independent events.',
            'Training calibration uses correlated overlapping windows; exposure is defined by decision-time sampling, not independent samples.',
            'A positive 30-60s alarm does not establish a 60s warning guarantee.',
            'Threshold and EDA feature are exploratory, motivated by F2.7-F2.10.'])
    (out/'F211_summary_and_limitations.json').write_text(json.dumps(summary,indent=2))
    print('F2.11 complete:',out.resolve())
    print(json.dumps({k:v for k,v in summary.items() if k!='limitations'},indent=2))
    print('IMPORTANT: do not interpret unadjusted alarm diagnostics as protocol-adjusted validation.')

if __name__=='__main__':main()
