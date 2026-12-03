#!/usr/bin/env python3
"""F2.14: protocol-adjusted EDA identifiability and negative controls.

Retrospective WESAD transition-label-0 analysis. Does NOT estimate a
protocol-adjusted effect when there is no common elapsed-time support.
No onset labels are used in causal feature calculations; onset is used
only for retrospective classification of candidate decision times.
"""
import argparse, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, binomtest

FS=700
SUBJECTS=['S2','S3','S4','S5','S6','S7','S8','S9','S10','S11','S13','S14','S15','S16','S17']
FEATURES=['eda_level_change','eda_slope_30s','eda_slope_change','eda_cusum']

def runs(x,label):
    m=x==label
    return list(zip(np.flatnonzero(m & ~np.r_[False,m[:-1]]),
                    np.flatnonzero(m & ~np.r_[m[1:],False])+1))

def slope(a):
    z=np.arange(len(a),dtype=float);z-=z.mean()
    return float(np.dot(z,a-a.mean())/np.dot(z,z))

def load(root,subject):
    with (Path(root)/subject/(subject+'.pkl')).open('rb') as f:
        obj=pickle.load(f,encoding='latin1')
    e=np.asarray(obj['signal']['chest']['EDA']).reshape(-1)
    l=np.asarray(obj['label']).reshape(-1)
    n=min(len(e),len(l))//FS
    e=np.mean(e[:n*FS].reshape(n,FS),axis=1)
    block=l[:n*FS].reshape(n,FS)
    lab=np.where((block==block[:,:1]).all(axis=1),block[:,0],-1)
    return e,lab

def ledger(root,subject,a):
    e,l=load(root,subject)
    onsets=runs(l,2)
    if not onsets:raise ValueError(f'No stress onset: {subject}')
    onset=onsets[0][0]
    hist=a.recent_s+a.guard_s+a.reference_s
    out=[]
    for start,end in runs(l,0):
        for t in range(start+hist,end+1,a.step_s):
            recent=e[t-a.recent_s:t]
            ref=e[t-hist:t-a.recent_s-a.guard_s]
            if not np.isfinite(recent).all() or not np.isfinite(ref).all():continue
            inc=np.diff(recent);cs=peak=0.
            for v in inc:
                cs=max(0.,cs+float(v));peak=max(peak,cs)
            lead=int(onset-t)
            out.append(dict(subject=subject,decision_s=int(t),onset_s=int(onset),
                transition_start_s=int(start),transition_end_s=int(end),
                elapsed_transition_s=int(t-start),lead_s=lead,
                target=bool(a.lead_min_s<=lead<a.lead_max_s),
                history_label0_s=hist,history_stress_s=0,
                eda_level_change=float(np.median(recent)-np.median(ref)),
                eda_slope_30s=slope(recent),
                eda_slope_change=slope(recent)-slope(ref),eda_cusum=float(peak)))
    return pd.DataFrame(out)

def auc(pos,neg):
    if len(pos)==0 or len(neg)==0:return None
    r=rankdata(np.r_[pos,neg]);n=len(pos);m=len(neg)
    return float((r[:n].sum()-n*(n+1)/2)/(n*m))

def boot_ci(v,seed=214,n=10000):
    v=np.asarray(v,dtype=float)
    if len(v)<2:return [None,None]
    rng=np.random.default_rng(seed)
    means=np.mean(v[rng.integers(0,len(v),size=(n,len(v)))],axis=1)
    return [float(x) for x in np.quantile(means,[.025,.975])]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wesad-root',required=True)
    p.add_argument('--output',default='results/tscl/F2_14_protocol_identifiability')
    p.add_argument('--subjects',nargs='+',default=SUBJECTS)
    p.add_argument('--step-s',type=int,default=5)
    p.add_argument('--recent-s',type=int,default=30)
    p.add_argument('--reference-s',type=int,default=120)
    p.add_argument('--guard-s',type=int,default=10)
    p.add_argument('--lead-min-s',type=int,default=30)
    p.add_argument('--lead-max-s',type=int,default=60)
    p.add_argument('--pseudo-exclusions-s',nargs='+',type=int,default=[90,120,180,240])
    p.add_argument('--matching-tolerances-s',nargs='+',type=int,default=[15,30,60,120])
    p.add_argument('--bootstrap',type=int,default=10000)
    a=p.parse_args()
    if min(a.step_s,a.recent_s,a.reference_s,a.lead_max_s,a.bootstrap)<=0 or a.guard_s<0:p.error('invalid arguments')
    if not 0<=a.lead_min_s<a.lead_max_s:p.error('invalid lead range')
    if any(v<a.lead_max_s for v in a.pseudo_exclusions_s):p.error('pseudo exclusions must be >= lead-max')
    if any(v<0 for v in a.matching_tolerances_s):p.error('matching tolerances must be nonnegative')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    parts=[]
    for s in a.subjects:
        df=ledger(a.wesad_root,s,a)
        if df.empty:raise ValueError(f'No eligible transition decisions: {s}')
        parts.append(df)
        print(f'{s}: {int(df.target.sum())} targets, {len(df)} total eligible decisions',flush=True)
    data=pd.concat(parts,ignore_index=True)
    data.to_csv(out/'F214_causal_transition_ledger.csv',index=False)
    support=[];pairs=[];dist=[];controls_all=[]
    for excl in sorted(set(a.pseudo_exclusions_s)):
        controls=data[(data.lead_s>=excl)&(~data.target)].copy()
        targets=data[data.target].copy()
        for s in a.subjects:
            tg=targets[targets.subject==s]
            own=controls[controls.subject==s]
            train=controls[controls.subject!=s]
            for tol in sorted(set(a.matching_tolerances_s)):
                for scope, pool in [('within_subject',own),('training_subjects',train)]:
                    matches=0
                    for r in tg.itertuples(index=False):
                        cand=pool[np.abs(pool.elapsed_transition_s-r.elapsed_transition_s)<=tol]
                        if len(cand):matches+=1
                    support.append(dict(subject=s,pseudo_exclusion_s=excl,
                        tolerance_s=tol,scope=scope,n_targets=len(tg),
                        n_matched_targets=matches,n_controls=len(pool),
                        overlap_fraction=matches/len(tg) if len(tg) else None,
                        min_control_elapsed_s=int(pool.elapsed_transition_s.min()) if len(pool) else None,
                        max_control_elapsed_s=int(pool.elapsed_transition_s.max()) if len(pool) else None,
                        min_target_elapsed_s=int(tg.elapsed_transition_s.min()) if len(tg) else None,
                        max_target_elapsed_s=int(tg.elapsed_transition_s.max()) if len(tg) else None))
            for r in tg.itertuples(index=False):
                for scope,pool in [('within_subject',own),('training_subjects',train)]:
                    if len(pool):
                        d=np.abs(pool.elapsed_transition_s.to_numpy()-r.elapsed_transition_s)
                        ix=int(np.argmin(d));nearest=pool.iloc[ix]
                        dist.append(dict(subject=s,pseudo_exclusion_s=excl,scope=scope,
                            target_decision_s=int(r.decision_s),target_elapsed_s=int(r.elapsed_transition_s),
                            nearest_distance_s=int(d[ix]),nearest_control_subject=nearest.subject,
                            nearest_control_elapsed_s=int(nearest.elapsed_transition_s)))
                    else:
                        dist.append(dict(subject=s,pseudo_exclusion_s=excl,scope=scope,
                            target_decision_s=int(r.decision_s),target_elapsed_s=int(r.elapsed_transition_s),
                            nearest_distance_s=None,nearest_control_subject=None,nearest_control_elapsed_s=None))
            if not len(tg) or not len(own):continue
            for feat in FEATURES+['elapsed_transition_s']:
                tv=tg[feat].to_numpy(dtype=float);cv=own[feat].to_numpy(dtype=float)
                pairs.append(dict(subject=s,pseudo_exclusion_s=excl,feature=feat,
                    target_median=float(np.median(tv)),pseudo_median=float(np.median(cv)),
                    paired_difference=float(np.median(tv)-np.median(cv)),
                    within_subject_auc=auc(tv,cv),n_target=len(tv),n_control=len(cv)))
        controls_all.append(dict(pseudo_exclusion_s=excl,n_controls=len(controls),
                                 n_subjects=int(controls.subject.nunique())))
    pd.DataFrame(support).to_csv(out/'F214_protocol_common_support.csv',index=False)
    pd.DataFrame(dist).to_csv(out/'F214_nearest_control_distances.csv',index=False)
    paired=pd.DataFrame(pairs)
    paired.to_csv(out/'F214_subject_negative_control_comparisons.csv',index=False)
    agg=[]
    for (excl,feat),g in paired.groupby(['pseudo_exclusion_s','feature']):
        v=g.paired_difference.to_numpy(dtype=float)
        ci=boot_ci(v,n=a.bootstrap)
        agg.append(dict(pseudo_exclusion_s=int(excl),feature=feat,n_subjects=len(v),
            n_positive=int(np.sum(v>0)),mean_paired_difference=float(v.mean()),
            median_paired_difference=float(np.median(v)),bootstrap_ci_low=ci[0],bootstrap_ci_high=ci[1],
            exploratory_two_sided_sign_p=float(binomtest(int(np.sum(v>0)),len(v),.5).pvalue),
            median_within_subject_auc=float(g.within_subject_auc.median())))
    pd.DataFrame(agg).to_csv(out/'F214_pseudo_exclusion_sensitivity.csv',index=False)
    supp=pd.DataFrame(support)
    summary={
        'experiment':'F2.14','n_subjects':len(a.subjects),
        'n_target_decisions':int(data.target.sum()),
        'n_all_eligible_transition_decisions':len(data),
        'n_target_with_stress_history':int((data.loc[data.target,'history_stress_s']>0).sum()),
        'pseudo_exclusion_sensitivity':agg,
        'protocol_support_by_exclusion_tolerance_scope':[
            dict(pseudo_exclusion_s=int(k[0]),tolerance_s=int(k[1]),scope=k[2],
                 subjects_with_any_match=int((g.n_matched_targets>0).sum()),
                 matched_targets=int(g.n_matched_targets.sum()),total_targets=int(g.n_targets.sum()))
            for k,g in supp.groupby(['pseudo_exclusion_s','tolerance_s','scope'])],
        'protocol_adjusted_effect':'NOT_IDENTIFIABLE without genuine matched controls; see support table',
        'limitations':[
            'WESAD label 0 is an experimental transition label, not verified psychological non-stress.',
            'Pseudo-controls are earlier transition decisions; temporal drift and task preparation can confound comparisons.',
            'Elapsed transition time is a protocol-only negative control, not a physiological predictor.',
            'Matching is diagnostic only; no effect is estimated from unsupported or sparsely matched strata.',
            'Pseudo-onset exclusion distances are sensitivity analyses, not independent replications.',
            'Feature definitions and 30-60s horizon were selected during earlier exploratory analyses.',
            'One scheduled stress onset per subject; correlated windows are not independent inference units.',
            'No protocol-adjusted stress-specific effect or prospective alarm accuracy is claimed.',
            'No extrapolative detrending is presented as valid protocol adjustment.',
            'Participant bootstrap confidence intervals are descriptive and uncorrected for multiple feature comparisons.'
        ]}
    with (out/'F214_summary_and_limitations.json').open('w') as f:json.dump(summary,f,indent=2)
    print('Saved F2.14 outputs to',out.resolve())
    print('Targets:',summary['n_target_decisions'])
    print('Support:')
    for x in summary['protocol_support_by_exclusion_tolerance_scope']:
        print(x)

if __name__=='__main__':main()
