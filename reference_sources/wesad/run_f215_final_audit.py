#!/usr/bin/env python3
"""F2.15 final, descriptive statistical and reproducibility audit for WESAD F2.7–F2.14.
Requires existing outputs; never retrains or invents protocol-adjusted effects.
"""
import argparse, json, hashlib, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

REQUIRED = ['F211_summary_and_limitations.json','F212_summary_and_limitations.json',
 'F213_summary_and_limitations.json','F214_summary_and_limitations.json',
 'F214_causal_transition_ledger.csv','F214_subject_negative_control_comparisons.csv',
 'F214_protocol_common_support.csv','F213_nested_selected_operating_points.csv']
OPTIONAL = ['F210_aggregate_results.json','F211_subject_label_and_overlap_audit.csv',
 'F212_subject_pseudo_comparisons.csv','F213_subject_score_separation.csv',
 'F214_pseudo_exclusion_sensitivity.csv','F214_nearest_control_distances.csv',
 'F29_subject_paired_comparison.csv','F28_subject_bin_deltas.csv']
FEATURES = ['eda_level_change','eda_slope_30s','eda_slope_change','eda_cusum']

def find_file(root, name):
    direct=root/name
    if direct.exists(): return direct
    matches=list(root.rglob(name))
    if not matches: return None
    if len(matches)>1: raise RuntimeError(f'Ambiguous {name}: {matches}; supply a clean --input-root')
    return matches[0]

def clean_float(x):
    return float(x) if np.isfinite(x) else None

def bootstrap_mean_ci(x, seed=215, nboot=20000):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if not len(x): return [None,None]
    rng=np.random.default_rng(seed)
    samples=rng.choice(x,size=(nboot,len(x)),replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(samples,[.025,.975])]

def holm(pvals):
    order=np.argsort(pvals); out=np.empty(len(pvals)); mx=0.
    for rank,i in enumerate(order):
        mx=max(mx,min(1.,(len(pvals)-rank)*pvals[i]));out[i]=mx
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-root',type=Path,default=Path('results/tscl'))
    ap.add_argument('--output-dir',type=Path,default=Path('results/tscl/F2_15_final_audit'))
    ap.add_argument('--bootstrap-replicates',type=int,default=20000)
    ap.add_argument('--seed',type=int,default=215)
    args=ap.parse_args(); root=args.input_root; out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    files={n:find_file(root,n) for n in REQUIRED+OPTIONAL}
    missing=[n for n in REQUIRED if files[n] is None]
    if missing: raise FileNotFoundError('Required previous-stage outputs missing: '+', '.join(missing))
    csv=lambda name:pd.read_csv(files[name]) if files[name] else None
    js=lambda name:json.loads(files[name].read_text()) if files[name] else None
    j11,j12,j13,j14=[js(f'F2{k}_summary_and_limitations.json') for k in (11,12,13,14)]
    ledger=csv('F214_causal_transition_ledger.csv');paired=csv('F214_subject_negative_control_comparisons.csv')
    support=csv('F214_protocol_common_support.csv'); selected=csv('F213_nested_selected_operating_points.csv')
    subjects=sorted(ledger.subject.astype(str).unique()); n=len(subjects)
    integrity=[]
    integrity.append(dict(check='participant_count_15',passed=n==15,observed=n))
    integrity.append(dict(check='ledger_no_stress_labeled_target_history',passed=int(ledger.loc[ledger.target.astype(bool),'history_stress_s'].sum())==0,observed=int(ledger.loc[ledger.target.astype(bool),'history_stress_s'].sum())))
    integrity.append(dict(check='ledger_target_count_matches_summary',passed=int(ledger.target.sum())==j14['n_target_decisions'],observed=int(ledger.target.sum())))
    integrity.append(dict(check='all_targets_have_positive_transition_history',passed=bool((ledger.loc[ledger.target.astype(bool),'history_label0_s']>0).all()),observed=int((ledger.loc[ledger.target.astype(bool),'history_label0_s']>0).sum())))
    integrity.append(dict(check='unique_decision_keys',passed=not ledger.duplicated(['subject','decision_s']).any(),observed=int(ledger.duplicated(['subject','decision_s']).sum())))
    integrity.append(dict(check='no_target_decisions_at_or_after_onset',passed=bool((ledger.loc[ledger.target.astype(bool),'decision_s']<ledger.loc[ledger.target.astype(bool),'onset_s']).all()),observed=int((ledger.loc[ledger.target.astype(bool),'decision_s']>=ledger.loc[ledger.target.astype(bool),'onset_s']).sum())))
    integrity.append(dict(check='all_target_leads_in_30_to_60_seconds',passed=bool(ledger.loc[ledger.target.astype(bool),'lead_s'].between(30,60).all()),observed=int((~ledger.loc[ledger.target.astype(bool),'lead_s'].between(30,60)).sum())))
    # Primary descriptive comparison: 90-second exclusion, all 4 EDA features; Holm across these 4 only.
    primary=paired[(paired.pseudo_exclusion_s==90)&paired.feature.isin(FEATURES)]
    rows=[]
    for feature in FEATURES:
        g=primary[primary.feature==feature].sort_values('subject')
        if len(g)!=n or g.subject.nunique()!=n: raise ValueError(f'Incomplete subject pairs for {feature}: {len(g)}')
        x=g.paired_difference.to_numpy(float)
        k=int((x>0).sum()); nz=x[x!=0]; p=float(binomtest(int((nz>0).sum()),len(nz),.5).pvalue) if len(nz) else 1.
        ci=bootstrap_mean_ci(x,args.seed,args.bootstrap_replicates)
        loo=[float(np.delete(x,i).mean()) for i in range(len(x))]
        rows.append(dict(feature=feature,n_subjects=n,n_positive=k,mean_difference=float(x.mean()),median_difference=float(np.median(x)),bootstrap_ci_low=ci[0],bootstrap_ci_high=ci[1],two_sided_sign_p=p,median_subject_auc=float(g.within_subject_auc.median()),loo_mean_min=min(loo),loo_mean_max=max(loo)))
    adjusted=holm([r['two_sided_sign_p'] for r in rows])
    for r,p in zip(rows,adjusted):r['holm_p_4_features_only']=float(p)
    pd.DataFrame(rows).to_csv(out/'F215_primary_subject_statistics.csv',index=False)
    sensitivity=[]
    for (feature,excl),g in paired.groupby(['feature','pseudo_exclusion_s']):
        if g.subject.nunique()!=n: continue
        x=g.paired_difference.to_numpy(float)
        sensitivity.append(dict(feature=feature,pseudo_exclusion_s=int(excl),n_positive=int((x>0).sum()),mean_difference=float(x.mean()),median_difference=float(np.median(x)),min_loo_mean=min(np.delete(x,i).mean() for i in range(n)),max_loo_mean=max(np.delete(x,i).mean() for i in range(n))))
    pd.DataFrame(sensitivity).to_csv(out/'F215_exclusion_and_influence_sensitivity.csv',index=False)
    # Distinguish cross-subject elapsed-clock matches from within-subject matches and causal comparability.
    match_summary=support.groupby(['pseudo_exclusion_s','tolerance_s','scope'],as_index=False).agg(matched_targets=('n_matched_targets','sum'),total_targets=('n_targets','sum'),subjects_with_any_match=('n_matched_targets',lambda v:int((v>0).sum())))
    match_summary['fraction_matched']=match_summary.matched_targets/match_summary.total_targets
    match_summary.to_csv(out/'F215_protocol_match_diagnostics.csv',index=False)
    alarms=[]
    for feature,g in selected.groupby('feature'):
        g=g.copy(); exposure=float(g.held_out_control_exposure_h.sum()); events=int(g.held_out_control_alarms.sum())
        alarms.append(dict(feature=feature,n_subjects=int(g.subject.nunique()),detected=int(g.held_out_detected.sum()),false_alarms=events,control_exposure_h=exposure,control_alarms_per_hour=(events/exposure if exposure>0 else None),n_training_budget_feasible=int((g.status.astype(str).eq('TRAINING_BUDGET_FEASIBLE')).sum()),median_selected_quantile=clean_float(g.selected_quantile.median())))
    pd.DataFrame(alarms).to_csv(out/'F215_loso_alarm_reconciliation.csv',index=False)
    checks=pd.DataFrame(integrity);checks.to_csv(out/'F215_temporal_integrity_checks.csv',index=False)
    manifest=[]
    for name,p in files.items():
        if p is not None:
            manifest.append(dict(file=name,path=str(p.resolve()),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    pd.DataFrame(manifest).to_csv(out/'F215_input_manifest_sha256.csv',index=False)
    cautions=[
      'All feature and lead-horizon hypotheses were developed exploratorily on these participants; Holm across four final features does not correct the full research path.',
      'Transition label 0 does not certify absence of psychological stress or task anticipation.',
      'Within-subject clock-time matches and cross-subject clock-time matches do not establish comparable task context.',
      'Elapsed transition time perfectly separates many earlier pseudo-controls from later target windows; protocol-adjusted stress-specific effect remains unidentified.',
      'Alarm rates use sampled eligible transition-control exposure and are not deployment false-alarm rates.',
      'One scheduled stress onset per participant; overlapping windows are dependent. Participants, not windows, are the statistical unit.',
      'No new model fitting, new outcome selection, or prospective validation is performed in F2.15.'
    ]
    summary=dict(experiment='F2.15',participants=n,targets=int(ledger.target.sum()),all_transition_decisions=len(ledger),integrity_checks_passed=bool(checks.passed.all()),integrity_checks=integrity,primary_exclusion_seconds=90,primary_results=rows,alarm_results=alarms,protocol_adjusted_effect='NOT_IDENTIFIABLE',cautions=cautions,missing_optional_files=[k for k in OPTIONAL if files[k] is None])
    (out/'F215_final_evidence_summary.json').write_text(json.dumps(summary,indent=2))
    lines=['# F2.15 — Final evidence and reproducibility audit','',f'Participants: **{n}**; pre-onset decisions: **{int(ledger.target.sum())}**.','',f'Integrity checks passed: **{bool(checks.passed.all())}**.','', '## Primary descriptive analysis (90-second exclusion)', '', '| Feature | Positive subjects | Mean paired difference | 95% subject bootstrap CI | Sign p | Holm p (4 final features) |','|---|---:|---:|---|---:|---:|']
    for r in rows:lines.append(f"| {r['feature']} | {r['n_positive']}/{n} | {r['mean_difference']:.6g} | [{r['bootstrap_ci_low']:.6g}, {r['bootstrap_ci_high']:.6g}] | {r['two_sided_sign_p']:.5g} | {r['holm_p_4_features_only']:.5g} |")
    lines+=['','## Nested LOSO alarm diagnostics','','| Feature | Detected | Control alarms | Exposure (h) | Control alarms/h |','|---|---:|---:|---:|---:|']
    for a in alarms:lines.append(f"| {a['feature']} | {a['detected']}/{a['n_subjects']} | {a['false_alarms']} | {a['control_exposure_h']:.3f} | {a['control_alarms_per_hour']:.3f} |")
    lines+=['','## Interpretation','', '**Protocol-adjusted stress-specific anticipation: NOT IDENTIFIABLE.**', '', '### Limitations']
    lines += [f'- {v}' for v in cautions]
    lines+=['','## Audit artifacts','','All input SHA-256 checksums are recorded in `F215_input_manifest_sha256.csv`. This is a consolidation of prior experiments, not an independent replication.']
    (out/'F215_manuscript_evidence_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'output_dir':str(out.resolve()),'integrity_checks_passed':bool(checks.passed.all()),'participants':n,'primary_features':len(rows),'alarm_models':len(alarms)},indent=2))
    if not checks.passed.all(): raise SystemExit('WARNING: one or more integrity checks FAILED; inspect F215_temporal_integrity_checks.csv')
if __name__=='__main__': main()
