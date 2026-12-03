#!/usr/bin/env python3
"""F2.12: leakage-audited transition-phase EDA dynamics and pseudo-onset controls.

Original WESAD pickle files required. Retrospective onset timestamps are used ONLY
for cohort construction/evaluation, never as detector inputs. This experiment does
NOT establish protocol-independent stress forecasting or prospective specificity.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

FS = 700
FEATURES = ['eda_level_change', 'eda_slope_30s', 'eda_slope_change']


def read_raw(root, subject):
    path = Path(root) / subject / (subject + '.pkl')
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('rb') as f:
        obj = pickle.load(f, encoding='latin1')
    labels = np.asarray(obj['label']).ravel().astype(int)
    eda = np.asarray(obj['signal']['chest']['EDA']).ravel().astype(float)
    n = min(len(labels), len(eda)) // FS
    # 1 Hz means and strict label homogeneity; boundary seconds excluded.
    e = eda[:n * FS].reshape(n, FS)
    l = labels[:n * FS].reshape(n, FS)
    values = np.nanmean(e, axis=1)
    label_sec = np.where(np.all(l == l[:, :1], axis=1), l[:, 0], -1)
    return values, label_sec


def runs(label_sec, label):
    mask = label_sec == label
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
    return list(zip(starts.tolist(), ends.tolist()))


def slopes(x):
    t = np.arange(len(x), dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        return np.nan
    return float(np.dot(t - t.mean(), x - x.mean()) / np.sum((t - t.mean()) ** 2))


def build_ledger(values, labels, step, recent, reference, guard):
    # Feature at decision t only uses [t-recent-reference-guard, t).
    # reference=[t-recent-guard-reference, t-recent-guard)
    rows = []
    hist = recent + guard + reference
    for t in range(hist, len(values) + 1, step):
        r = values[t-recent:t]
        b = values[t-recent-guard-reference:t-recent-guard]
        hlabels = labels[t-hist:t]
        if not (np.isfinite(r).all() and np.isfinite(b).all()):
            continue
        rows.append(dict(decision_s=t, history_start_s=t-hist,
            history_end_s=t, recent_start_s=t-recent,
            recent_end_s=t, reference_start_s=t-recent-guard-reference,
            reference_end_s=t-recent-guard,
            n_history_baseline=int((hlabels==1).sum()),
            n_history_transition=int((hlabels==0).sum()),
            n_history_stress=int((hlabels==2).sum()),
            n_history_other=int((~np.isin(hlabels, [0,1,2])).sum()),
            eda_level_change=float(np.median(r)-np.median(b)),
            eda_slope_30s=slopes(r),
            eda_slope_change=slopes(r)-slopes(b)))
    return pd.DataFrame(rows)


def alarm_times(times, scores, threshold, refractory):
    selected = []
    last = -np.inf
    for t, s in zip(times, scores):
        if np.isfinite(s) and s > threshold and t-last >= refractory:
            selected.append(float(t)); last = t
    return selected


def bootstrap_ci(a, rng, repeats=10000):
    a = np.asarray(a, float)
    if len(a) < 2:
        return [None, None]
    means = rng.choice(a, (repeats, len(a)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--wesad-root', required=True)
    p.add_argument('--output', default='results/tscl/F2_12_transition_eda')
    p.add_argument('--subjects', nargs='+', default=['S2','S3','S4','S5','S6','S7','S8','S9','S10','S11','S13','S14','S15','S16','S17'])
    p.add_argument('--decision-step-s', type=int, default=5)
    p.add_argument('--recent-s', type=int, default=30)
    p.add_argument('--reference-s', type=int, default=120)
    p.add_argument('--guard-s', type=int, default=10)
    p.add_argument('--lead-min-s', type=int, default=30)
    p.add_argument('--lead-max-s', type=int, default=60)
    p.add_argument('--pseudo-exclusion-s', type=int, default=90,
                   help='Keep pseudo decisions at least this far before stress onset')
    p.add_argument('--refractory-s', type=int, default=60)
    p.add_argument('--threshold-quantile', type=float, default=0.99)
    p.add_argument('--min-training-control-subjects', type=int, default=5)
    p.add_argument('--seed', type=int, default=21242)
    args = p.parse_args()
    if not (0 < args.threshold_quantile < 1):
        p.error('threshold-quantile must be between 0 and 1')
    if args.lead_max_s <= args.lead_min_s or args.lead_min_s < 0:
        p.error('invalid lead interval')
    if min(args.recent_s, args.reference_s, args.decision_step_s, args.refractory_s) <= 0:
        p.error('window lengths, step, refractory must be positive')
    if args.pseudo_exclusion_s < args.lead_max_s:
        p.error('pseudo exclusion must be >= maximum target lead')
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    all_ledger = []; audit = []; runs_rows = []
    for subject in args.subjects:
        values, labels = read_raw(args.wesad_root, subject)
        stress_runs = runs(labels, 2)
        if not stress_runs:
            raise ValueError(f'No stress run: {subject}')
        onset = stress_runs[0][0]
        for lab in [0,1,2,3,-1]:
            for a,b in runs(labels,lab):
                runs_rows.append(dict(subject=subject,label=lab,start_s=a,end_s=b,duration_s=b-a))
        d = build_ledger(values,labels,args.decision_step_s,args.recent_s,args.reference_s,args.guard_s)
        if d.empty:
            raise ValueError(f'No features: {subject}')
        d.insert(0,'subject',subject)
        # Strict transition-only history is deliberately conservative. The
        # stress onset is used to annotate evaluation and to censor controls,
        # not in any physiological feature or decision rule.
        d['pure_transition_history'] = ((d.n_history_transition == args.recent_s+args.reference_s+args.guard_s)
                                        & (d.n_history_stress == 0) & (d.n_history_other == 0))
        d['seconds_to_onset'] = onset - d.decision_s
        d['target'] = (d.pure_transition_history &
                       (d.seconds_to_onset >= args.lead_min_s) &
                       (d.seconds_to_onset < args.lead_max_s))
        d['control'] = (d.pure_transition_history &
                        (d.seconds_to_onset >= args.pseudo_exclusion_s) &
                        (d.decision_s < onset))
        # Explicitly audit candidate target windows with mixed histories.
        near = (d.seconds_to_onset >= args.lead_min_s)&(d.seconds_to_onset < args.lead_max_s)
        audit.append(dict(subject=subject,stress_onset_s=onset,
            n_raw_seconds=len(labels),n_stress_runs=len(stress_runs),
            n_near_decisions=int(near.sum()),
            n_pure_transition_target=int(d.target.sum()),
            n_near_with_stress_history=int((near & (d.n_history_stress>0)).sum()),
            n_near_with_mixed_history=int((near & ~d.pure_transition_history).sum()),
            n_pure_transition_controls=int(d.control.sum()),
            control_exposure_h=float(d.control.sum()*args.decision_step_s/3600),
            transition_runs=json.dumps(runs(labels,0))))
        all_ledger.append(d)
        print(f'{subject}: onset={onset}s, target={int(d.target.sum())}, '
              f'controls={int(d.control.sum())}',flush=True)
    ledger = pd.concat(all_ledger,ignore_index=True)
    audit_df = pd.DataFrame(audit)
    pd.DataFrame(runs_rows).to_csv(out/'F212_raw_label_runs.csv',index=False)
    audit_df.to_csv(out/'F212_transition_coverage_audit.csv',index=False)
    ledger.to_csv(out/'F212_causal_feature_ledger.csv',index=False)
    # Within-subject pseudo-onset test: compare the median of target decisions
    # to the distribution of matched-length CONTROL blocks, with same label=0
    # and same causal feature extraction. Pseudo blocks must be contiguous
    # decision times; report insufficient controls instead of extrapolating.
    pseudo_rows = []; subject_effects = []
    for subject, d in ledger.groupby('subject'):
        t = d[d.target].sort_values('decision_s')
        c = d[d.control].sort_values('decision_s')
        n = len(t)
        for feat in FEATURES:
            real = float(t[feat].median()) if n else np.nan
            candidates = []
            if n:
                ct = c.decision_s.to_numpy(int)
                cv = c[feat].to_numpy(float)
                for i in range(len(c)-n+1):
                    if np.all(np.diff(ct[i:i+n])==args.decision_step_s):
                        candidates.append((int(ct[i+n-1]),float(np.median(cv[i:i+n]))))
            for pseudo_end, val in candidates:
                pseudo_rows.append(dict(subject=subject,feature=feat,
                    pseudo_end_s=pseudo_end,pseudo_median=val,
                    n_decisions=n))
            ref = float(np.median([v for _,v in candidates])) if candidates else np.nan
            subject_effects.append(dict(subject=subject,feature=feat,
                real_median=real,n_target_decisions=n,
                n_pseudo_blocks=len(candidates),pseudo_median=ref,
                difference=real-ref if np.isfinite(real) and np.isfinite(ref) else np.nan))
    pseudo_df=pd.DataFrame(pseudo_rows,columns=['subject','feature','pseudo_end_s','pseudo_median','n_decisions'])
    pseudo_df.to_csv(out/'F212_transition_pseudo_blocks.csv',index=False)
    effects=pd.DataFrame(subject_effects)
    effects.to_csv(out/'F212_subject_pseudo_comparisons.csv',index=False)
    summary=[]
    for feat in FEATURES:
        g=effects[(effects.feature==feat)&effects.difference.notna()]
        a=g.difference.to_numpy(float)
        npos=int((a>0).sum()); nnonzero=int((a!=0).sum())
        summary.append(dict(feature=feat,n_evaluable_subjects=len(a),
            n_positive=npos,mean_difference=float(a.mean()) if len(a) else None,
            median_difference=float(np.median(a)) if len(a) else None,
            ci95_subject_bootstrap=bootstrap_ci(a,rng),
            exploratory_sign_p=float(binomtest(npos,nnonzero,0.5).pvalue) if nnonzero else None))
    # LOSO: thresholds from TRAINING subjects' transition controls only;
    # no baseline phase in calibration, and no test-subject threshold fitting.
    alarms=[]; diagnostic=[]
    for held in args.subjects:
        test=ledger[ledger.subject==held].sort_values('decision_s')
        train=ledger[(ledger.subject!=held)&ledger.control]
        n_train=train.subject.nunique()
        for feat in FEATURES:
            if n_train<args.min_training_control_subjects or len(train)<20:
                diagnostic.append(dict(subject=held,feature=feat,status='NOT_ESTIMABLE',
                    reason='Insufficient transition-only controls among training subjects',
                    n_training_control_subjects=n_train))
                continue
            threshold=float(train[feat].quantile(args.threshold_quantile))
            # Apply threshold to all pure transition decisions, without
            # peeking at onset in the alarm rule. Censor at stress onset.
            eligible=test[(test.pure_transition_history)&(test.seconds_to_onset>0)]
            times=alarm_times(eligible.decision_s.to_numpy(),
                eligible[feat].to_numpy(),threshold,args.refractory_s)
            onset=float(audit_df.loc[audit_df.subject==held,'stress_onset_s'].iloc[0])
            target=[t for t in times if args.lead_min_s<=onset-t<args.lead_max_s]
            control=[t for t in times if onset-t>=args.pseudo_exclusion_s]
            # Exposure in the control region; do not claim prospective FAPH.
            exposure=float(test.control.sum()*args.decision_step_s/3600)
            for t in times:
                alarms.append(dict(subject=held,feature=feat,alarm_s=t,
                    seconds_to_onset=onset-t,threshold=threshold,
                    is_target=bool(t in target),is_control=bool(t in control)))
            diagnostic.append(dict(subject=held,feature=feat,status='EXPLORATORY',
                reason='Within-transition LOSO diagnostic; time-phase confounding remains',
                n_training_control_subjects=n_train,threshold=threshold,
                n_target_decisions=int(test.target.sum()),
                detected_target=int(len(target)>0),n_control_alarms=len(control),
                control_exposure_h=exposure,
                control_alarms_per_hour=len(control)/exposure if exposure>0 else np.nan,
                first_target_lead_s=max([onset-t for t in target]) if target else np.nan))
    pd.DataFrame(alarms,columns=['subject','feature','alarm_s','seconds_to_onset','threshold','is_target','is_control']).to_csv(out/'F212_alarm_events.csv',index=False)
    diag=pd.DataFrame(diagnostic)
    diag.to_csv(out/'F212_loso_transition_alarm_diagnostic.csv',index=False)
    results=dict(n_subjects=len(args.subjects),
        n_subjects_with_target=int((audit_df.n_pure_transition_target>0).sum()),
        n_subjects_with_controls=int((audit_df.n_pure_transition_controls>0).sum()),
        total_target_decisions=int(audit_df.n_pure_transition_target.sum()),
        total_control_decisions=int(audit_df.n_pure_transition_controls.sum()),
        total_control_exposure_h=float(audit_df.control_exposure_h.sum()),
        pseudo_comparisons=summary,
        alarm_summary=[],
        caveats=[
          'Transition label 0 is not confirmed stress-free.',
          'Actual onset used for retrospective cohort selection/censoring, never detector features.',
          'Transition controls at earlier times are not protocol-time matched to onset-adjacent targets.',
          'One stress onset per subject; no prospective independent validation.',
          'Feature and 30-60 second horizon selected exploratorily from prior experiments.',
          'Pseudo blocks overlap; subject is the inference unit.',
          'Alarm rates are only over eligible transition-control decisions, not deployment false alarms.',
          'Control exposure counts sampled decision-time coverage, not necessarily continuous monitoring.',
          'A zero-control result means not identifiable, not zero false alarms.',
          'Three features evaluated without confirmatory multiple-testing correction.'])
    for feat in FEATURES:
        g=diag[(diag.feature==feat)&(diag.status=='EXPLORATORY')]
        exposure=float(g.control_exposure_h.sum()) if len(g) else 0
        results['alarm_summary'].append(dict(feature=feat,n_evaluable_subjects=len(g),
            n_detected=int(g.detected_target.sum()) if len(g) else None,
            n_control_alarms=int(g.n_control_alarms.sum()) if len(g) else None,
            control_exposure_h=exposure,
            control_alarms_per_hour=float(g.n_control_alarms.sum()/exposure) if exposure>0 else None))
    (out/'F212_summary_and_limitations.json').write_text(json.dumps(results,indent=2))
    print('\nF2.12 completed. Summary:')
    print(json.dumps(results,indent=2))
    print('Saved:',out.resolve())

if __name__=='__main__':
    main()
