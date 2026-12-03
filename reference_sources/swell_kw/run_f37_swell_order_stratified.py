#!/usr/bin/env python3
"""F3.7: fixed-feature SWELL-KW LOSO order-stratified audit.
Order is constructed from BOTH task labels: diagnostic only, NEVER a prospective feature.
Dependencies: numpy pandas scikit-learn. No tabulate required.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
FEATURES=['SCL_mean','SCL_std','SCL_slope','SCL_half_difference']

def auc(y,p):
    return float(roc_auc_score(y,p)) if len(np.unique(y))==2 else np.nan

def predict_loso(df, ycol='y', within_order=False):
    probs=np.full(len(df),np.nan)
    for pp in df.PP.unique():
        te=np.flatnonzero(df.PP.to_numpy()==pp)
        mask=df.PP.to_numpy()!=pp
        if within_order:
            mask &= df.order_group.to_numpy()==df.order_group.iloc[te[0]]
        tr=np.flatnonzero(mask)
        if len(np.unique(df.iloc[tr][ycol]))!=2:
            raise ValueError(f'Fold {pp}: training labels single-class')
        pipe=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(max_iter=1000,random_state=37))
        pipe.fit(df.iloc[tr][FEATURES],df.iloc[tr][ycol])
        probs[te]=pipe.predict_proba(df.iloc[te][FEATURES])[:,1]
    return probs

def metric(g):
    return dict(n=len(g),participants=g.PP.nunique(),positive=int(g.y.sum()),balanced_accuracy=float(balanced_accuracy_score(g.y,g.prob_T>=.5)),auroc=auc(g.y,g.prob_T))

def bootstrap(g, reps, seed):
    rng=np.random.default_rng(seed)
    groups={pp:g[g.PP==pp] for pp in g.PP.unique()}; pps=np.array(list(groups))
    vals=[]
    for _ in range(reps):
        sampled=pd.concat([groups[pp] for pp in rng.choice(pps,len(pps),replace=True)],ignore_index=True)
        a=auc(sampled.y,sampled.prob_T)
        if np.isfinite(a): vals.append(a)
    return {'ci_low':float(np.quantile(vals,.025)) if vals else np.nan,'ci_high':float(np.quantile(vals,.975)) if vals else np.nan,'valid_bootstraps':len(vals)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--bootstrap-replicates',type=int,default=3000)
    p.add_argument('--permutation-replicates',type=int,default=300)
    p.add_argument('--seed',type=int,default=37)
    a=p.parse_args();src=Path(a.input_dir);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    names=['swell_scl_temporal_T_I.csv','swell_rest_to_task_transitions.csv']
    for name in names:
        if not (src/name).is_file(): raise FileNotFoundError(src/name)
    scl=pd.read_csv(src/names[0]); trans=pd.read_csv(src/names[1]);
    ti=trans[trans.next_condition.isin(['T','I'])].copy().rename(columns={'C':'block','next_condition':'target'})
    assert len(ti)==50 and ti.PP.nunique()==25
    order=ti.sort_values(['PP','block']).groupby('PP').target.agg(''.join)
    assert set(order.unique())=={'IT','TI'} and (ti.groupby('PP').target.nunique()==2).all()
    assert not scl.duplicated(['PP','block','target']).any()
    df=scl.merge(ti[['PP','block','target','end','next_start']],on=['PP','block','target'],validate='one_to_one')
    assert len(df)==47 and df.PP.nunique()==24
    assert (pd.to_datetime(df.end)<pd.to_datetime(df.next_start)).all()
    df['order_group']=df.PP.map(order);df['y']=(df.target=='T').astype(int)
    df=df.sort_values(['PP','block']).reset_index(drop=True)
    df['prob_T']=predict_loso(df)
    df['model']='global_LOSO_fixed_SCL'
    global_pred=df[['PP','block','target','order_group','y','prob_T','model']].copy()
    oracle=df.copy();oracle['prob_T']=predict_loso(oracle,within_order=True);oracle['model']='within_order_LOSO_oracle_group'
    pred=pd.concat([global_pred,oracle[global_pred.columns]],ignore_index=True)
    pred.to_csv(out/'F37_loso_predictions.csv',index=False)
    rows=[]
    for (model,group),g in pred.groupby(['model','order_group']):
        rows.append({'model':model,'order_group':group,**metric(g),**bootstrap(g,a.bootstrap_replicates,a.seed)})
    for model,g in pred.groupby('model'):
        rows.append({'model':model,'order_group':'ALL',**metric(g),**bootstrap(g,a.bootstrap_replicates,a.seed+1)})
    results=pd.DataFrame(rows).sort_values(['model','order_group'])
    results.to_csv(out/'F37_order_stratified_metrics.csv',index=False)
    # Paired, fixed-score contrast: descriptive only, not an inferential permutation test
    pair=global_pred.pivot(index='PP',columns='target',values='prob_T').dropna()
    pair['score_T_minus_I']=pair['T']-pair['I'];pair['order_group']=pair.index.map(order)
    pair.reset_index().to_csv(out/'F37_participant_paired_scores.csv',index=False)
    # Randomization sensitivity: swap T/I labels within each participant, retrain the ENTIRE LOSO model.
    # This is an exchangeability assumption, not an experimental randomization test;
    # task conditions are assigned by design and the two periods may differ in time/order.
    # Keep the original feature matrices fixed and do not condition the test on post-label order groups.
    rng=np.random.default_rng(a.seed); observed=auc(df.y,df.prob_T)
    null=[];pp_groups={pp:np.flatnonzero(df.PP.to_numpy()==pp) for pp in df.PP.unique()}
    for r in range(a.permutation_replicates):
        yy=df.y.to_numpy().copy()
        for ix in pp_groups.values():
            if len(ix)==2 and rng.integers(2): yy[ix]=yy[ix[::-1]]
        tmp=df.copy();tmp['permuted_y']=yy
        ppred=predict_loso(tmp,ycol='permuted_y')
        null.append({'replicate':r+1,'auroc':auc(yy,ppred)})
    null_df=pd.DataFrame(null);null_df.to_csv(out/'F37_within_participant_swap_null.csv',index=False)
    p_upper=(1+sum(null_df.auroc>=observed))/(1+len(null_df)) if len(null_df) else np.nan
    summary={'participants_complete':25,'participants_scl':int(df.PP.nunique()),'eligible_transitions':len(df),
             'order_counts_all25':order.value_counts().to_dict(),'order_counts_eligible':df[['PP','order_group']].drop_duplicates().order_group.value_counts().to_dict(),
             'observed_global_loso_auroc':observed,'swap_null_upper_tail_p_exploratory':float(p_upper),
             'permutation_replicates':a.permutation_replicates,'bootstrap_replicates':a.bootstrap_replicates,
             'all_rest_before_task':True,
             'limitations':['T/I are experimental task labels, not observed physiological stress onsets.',
               'Order strata are derived from both target labels; within-order training is an oracle descriptive diagnostic, not deployable.',
               'Within-participant label swaps assume exchangeability of the two task periods; time and order may violate this assumption.',
               'Permutation p-value is exploratory, not a causal or design-based randomization p-value.',
               'SCL eligibility omits 3 of 50 transitions; one participant has no eligible transitions.',
               'Feature selection and multiple earlier analyses make these results exploratory.',
               'Bootstrap intervals describe resampling uncertainty of fixed out-of-fold predictions; they do not repeat training.']}
    (out/'F37_summary.json').write_text(json.dumps(summary,indent=2))
    pd.DataFrame([{'file':n,'sha256':hashlib.sha256((src/n).read_bytes()).hexdigest()} for n in names]).to_csv(out/'F37_input_sha256.csv',index=False)
    report=['# F3.7 SWELL-KW order-stratified physiological validation','',
            f"Participants: {df.PP.nunique()} SCL-eligible; {len(df)} transitions; original cohort: 25 participants / 50 transitions.",
            f"Order groups: {summary['order_counts_all25']}",'','## LOSO model results','',results.to_string(index=False),
            '','## Exploratory within-participant label-swap sensitivity',
            f"Observed global LOSO AUROC: {observed:.4f}; upper-tail refit-permutation p: {p_upper:.5f} ({a.permutation_replicates} swaps).",
            'This is not an exact randomized-experiment p-value.','',
            '## Interpretation','Order strata use future labels and cannot be used as prospective features.',
            'Both order groups are analyzed descriptively; the order-restricted training model is oracle-only.',
            'Results concern upcoming T/I experimental conditions, not stress-onset prediction.','',
            '## Limitations']+['- '+s for s in summary['limitations']]
    (out/'F37_manuscript_evidence_report.md').write_text('\n'.join(report)+'\n')
    print('F3.7 completed:',out.resolve());print(results[['model','order_group','n','auroc','ci_low','ci_high']].to_string(index=False));print('Exploratory swap p:',p_upper)
if __name__=='__main__':main()
