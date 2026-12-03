#!/usr/bin/env python3
"""F3.5 SWELL-KW protocol-aware negative-control audit.
Uses existing participant-block rest features and LOSO predictions. No raw data needed.
"""
import argparse, json, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, accuracy_score

FEATURES = {
 'block_only':['block'],
 'gap_only_oracle':['rest_to_task_gap_min'],
 'block_plus_gap_oracle':['block','rest_to_task_gap_min'],
 'missingness_only':['SCL_count','HR_count','RMSSD_count','rest_observations'],
 'scl_only':['SCL_mean','SCL_std','SCL_change'],
 'scl_plus_block':['SCL_mean','SCL_std','SCL_change','block'],
 'scl_plus_oracle_gap':['SCL_mean','SCL_std','SCL_change','rest_to_task_gap_min'],
 'cardiac_only':['HR_mean','HR_std','HR_change','RMSSD_mean','RMSSD_std','RMSSD_change'],
 'multimodal':['SCL_mean','SCL_std','SCL_change','HR_mean','HR_std','HR_change','RMSSD_mean','RMSSD_std','RMSSD_change']
}

def write(df, path):
 df.to_csv(path,index=False)

def metrics(df):
 y=(df.target=='T').astype(int).to_numpy(); p=df.probability_T.to_numpy(float)
 if len(np.unique(y))<2: return dict(n=len(y),balanced_accuracy=None,auroc=None)
 return dict(n=int(len(y)),participants=int(df.PP.nunique()),balanced_accuracy=float(balanced_accuracy_score(y,p>=.5)),auroc=float(roc_auc_score(y,p)),accuracy=float(accuracy_score(y,p>=.5)))

def loso(data, cols, name):
 out=[]
 for pp in sorted(data.PP.unique()):
  train=data[data.PP!=pp]; test=data[data.PP==pp]
  X=train[cols].copy(); Y=test[cols].copy()
  # all-missing features can vary by training fold: drop them, keep indicators separately
  valid=[c for c in cols if X[c].notna().any()]
  if not valid: continue
  X=X[valid];Y=Y[valid]
  imputer=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
  pipeline=Pipeline([('impute',imputer),('scale',StandardScaler()),('clf',LogisticRegression(C=1.0,max_iter=3000,solver='liblinear'))])
  pipeline.fit(X,(train.target=='T').astype(int))
  probs=pipeline.predict_proba(Y)[:,1]
  for (_,r),prob in zip(test.iterrows(),probs):
   out.append(dict(model=name,PP=r.PP,block=int(r.block),target=r.target,probability_T=float(prob)))
 return pd.DataFrame(out)

def subject_bootstrap(preds, names, repeats, seed):
 rng=np.random.default_rng(seed); subjects=np.array(sorted(preds.PP.unique()))
 out=[]
 for name in names:
  d=preds[preds.model==name]
  if d.empty:continue
  scores=[]
  for _ in range(repeats):
   ss=rng.choice(subjects,len(subjects),replace=True)
   # preserve within-subject repeated rows and multiplicities
   dd=pd.concat([d[d.PP==s] for s in ss],ignore_index=True)
   if dd.target.nunique()==2:
    scores.append((metrics(dd)['balanced_accuracy'],metrics(dd)['auroc']))
  if scores:
   arr=np.array(scores)
   out.append(dict(model=name,ba_ci_low=float(np.quantile(arr[:,0],.025)),ba_ci_high=float(np.quantile(arr[:,0],.975)),auc_ci_low=float(np.quantile(arr[:,1],.025)),auc_ci_high=float(np.quantile(arr[:,1],.975)),bootstrap_replicates=len(arr)))
 return pd.DataFrame(out)

def paired_compare(preds, pairs, repeats, seed):
 rng=np.random.default_rng(seed);rows=[]
 for a,b in pairs:
  x=preds[preds.model==a].drop(columns='model'); y=preds[preds.model==b].drop(columns='model')
  m=x.merge(y,on=['PP','block','target'],suffixes=('_a','_b'),validate='one_to_one')
  if m.empty:continue
  def score(z,kind):
   label=(z.target=='T').astype(int).to_numpy()
   if len(set(label))<2:return np.nan
   return (balanced_accuracy_score(label,z.probability_T_a>=.5)-balanced_accuracy_score(label,z.probability_T_b>=.5)) if kind=='BA' else (roc_auc_score(label,z.probability_T_a)-roc_auc_score(label,z.probability_T_b))
  subjects=np.array(sorted(m.PP.unique())); boot={'BA':[],'AUC':[]}
  for _ in range(repeats):
   sampled=rng.choice(subjects,len(subjects),replace=True)
   z=pd.concat([m[m.PP==s] for s in sampled],ignore_index=True)
   for k in boot:boot[k].append(score(z,k))
  for k in boot:
   vals=np.array(boot[k]);vals=vals[np.isfinite(vals)]
   obs=score(m,k)
   rows.append(dict(model_a=a,model_b=b,metric=k,matched_rows=len(m),matched_participants=len(subjects),observed_difference=obs,ci_low=float(np.quantile(vals,.025)),ci_high=float(np.quantile(vals,.975)),exploratory_bootstrap_two_sided_p=float(min(1,2*min(np.mean(vals<=0),np.mean(vals>=0))))))
 return pd.DataFrame(rows)

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--input-dir',default='.',help='Directory containing the supplied SWELL-KW CSVs')
 ap.add_argument('--output-dir',default='results/tscl/F3_5_swell_protocol_audit')
 ap.add_argument('--bootstrap-replicates',type=int,default=500)
 ap.add_argument('--seed',type=int,default=35)
 args=ap.parse_args();root=Path(args.input_dir);out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
 names=['swell_anticipatory_transitions.csv','swell_rest_to_task_transitions.csv','swell_scl_temporal_T_I_complete.csv','swell_scl_temporal_T_I.csv','anticipatory_ti_loso_predictions.csv','scl_temporal_loso_predictions.csv']
 missing=[n for n in names if not (root/n).exists()]
 if missing:raise FileNotFoundError('Missing input files: '+', '.join(missing))
 sha=[dict(filename=n,sha256=hashlib.sha256((root/n).read_bytes()).hexdigest()) for n in names];write(pd.DataFrame(sha),out/'F35_input_sha256.csv')
 raw=pd.read_csv(root/names[0]);trans=pd.read_csv(root/names[1]);complete=pd.read_csv(root/names[2]);scl=pd.read_csv(root/names[3]);prior=pd.read_csv(root/names[4]);prior_scl=pd.read_csv(root/names[5])
 data=raw[raw.target.isin(['T','I'])].copy();data['block']=data.block.astype(int)
 if data.duplicated(['PP','block']).any():raise ValueError('Duplicate participant-block in anticipatory data')
 audit=[]
 for label,frame in [('all_anticipatory',raw),('T_I_anticipatory',data),('complete_scl',complete),('filtered_scl',scl)]:
  audit.append(dict(check=label+'_unique_PP_block',passed=not frame.duplicated(['PP','block']).any(),observed=int(frame.duplicated(['PP','block']).sum())))
 merge=data.merge(trans,left_on=['PP','block'],right_on=['PP','C'],validate='one_to_one',suffixes=('','_transition'))
 audit.extend([
  dict(check='T_I_all_transition_matches',passed=len(merge)==len(data),observed=len(merge)),
  dict(check='target_matches_next_condition',passed=bool((merge.target==merge.next_condition).all()),observed=int((merge.target!=merge.next_condition).sum())),
  dict(check='gap_matches_inventory',passed=bool(np.allclose(merge.rest_to_task_gap_min,merge.rest_to_task_gap_min_transition,equal_nan=True)),observed=int((~np.isclose(merge.rest_to_task_gap_min,merge.rest_to_task_gap_min_transition,equal_nan=True)).sum()))
 ])
 for col,other in [('rest_start','start'),('rest_end','end')]:
  x=pd.to_datetime(merge[col],errors='coerce');y=pd.to_datetime(merge[other],errors='coerce')
  audit.append(dict(check=col+'_matches_inventory',passed=bool((x==y).all()),observed=int((x!=y).sum())))
 start=pd.to_datetime(merge.rest_end,errors='coerce');future=pd.to_datetime(merge.next_start,errors='coerce')
 audit.append(dict(check='rest_end_before_next_task_start',passed=bool(((future-start).dt.total_seconds()>0).all()),observed=int(((future-start).dt.total_seconds()<=0).sum())))
 comp=data.merge(complete[['PP','block','target','SCL_available_positions','original_SCL_count']],on=['PP','block','target'],validate='one_to_one')
 audit.append(dict(check='all_T_I_in_complete_scl',passed=len(comp)==len(data),observed=len(comp)))
 valid=scl[['PP','block','target']].merge(complete[['PP','block','target','SCL_available_positions']],on=['PP','block','target'],validate='one_to_one')
 audit.append(dict(check='filtered_scl_has_positive_positions',passed=bool((valid.SCL_available_positions>0).all()),observed=int((valid.SCL_available_positions<=0).sum())))
 write(pd.DataFrame(audit),out/'F35_temporal_and_join_integrity.csv')
 # Leakage and temporal limitations: recorded gap is only retrospectively available unless scheduling known.
 gap=data.groupby('target').rest_to_task_gap_min.agg(['count','mean','median','min','max']).reset_index();write(gap,out/'F35_gap_by_condition.csv')
 miss=data[['PP','block','target','rest_to_task_gap_min','SCL_count','HR_count','RMSSD_count']].copy();miss['SCL_missing']=miss.SCL_count.eq(0);miss['cardiac_missing']=miss.HR_count.eq(0)
 write(miss,out/'F35_missingness_and_coverage.csv')
 # Same 47 eligible SCL rows for core comparisons; full 50 for protocol/missingness sensitivity.
 eligible=data.merge(scl[['PP','block','target']],on=['PP','block','target'],validate='one_to_one')
 allpred=[]
 for cohort,df in [('SCL47',eligible),('ALL50',data)]:
  for model,cols in FEATURES.items():
   if cohort=='ALL50' and model not in ['block_only','gap_only_oracle','block_plus_gap_oracle','missingness_only']:continue
   allpred.append(loso(df,cols,cohort+'__'+model))
 pred=pd.concat(allpred,ignore_index=True)
 # Existing predictions retained unchanged; not trained anew
 for model,df in prior.groupby('model'):
  z=df.rename(columns={'true_target':'target'})[['PP','block','target','probability_T']].copy();z['model']='PRIOR50__'+str(model);pred=pd.concat([pred,z],ignore_index=True)
 for model,df in prior_scl.groupby('model'):
  z=df[['PP','block','target','probability_T']].copy();z['model']='PRIOR47__'+str(model);pred=pd.concat([pred,z],ignore_index=True)
 write(pred,out/'F35_loso_predictions_reconciled.csv')
 results=[]
 for name,grp in pred.groupby('model'):
  results.append(dict(model=name,**metrics(grp)))
 results=pd.DataFrame(results).sort_values('model');write(results,out/'F35_loso_model_metrics.csv')
 comparisons=[('SCL47__scl_only','SCL47__block_only'),('SCL47__scl_only','SCL47__gap_only_oracle'),('SCL47__scl_only','SCL47__missingness_only'),('SCL47__scl_plus_block','SCL47__scl_only'),('SCL47__scl_plus_oracle_gap','SCL47__gap_only_oracle'),('SCL47__multimodal','SCL47__scl_only'),('SCL47__scl_only','PRIOR47__M1_Static'),('ALL50__gap_only_oracle','ALL50__block_only')]
 pair=paired_compare(pred,comparisons,args.bootstrap_replicates,args.seed);write(pair,out/'F35_paired_model_differences.csv')
 ci=subject_bootstrap(pred,results.model.tolist(),args.bootstrap_replicates,args.seed+1);write(ci,out/'F35_subject_bootstrap_uncertainty.csv')
 # Audit mismatch between old and new cohorts, and data quality details
 report={'experiment':'F3.5','participants_all':int(raw.PP.nunique()),'participants_T_I':int(data.PP.nunique()),'T_I_transitions':int(len(data)),'SCL_eligible_transitions':int(len(eligible)),'SCL_eligible_participants':int(eligible.PP.nunique()),'complete_missing_SCL':int((comp.SCL_available_positions==0).sum()),'all_integrity_checks_passed':bool(all(x['passed'] for x in audit)),'models':results.to_dict(orient='records'),'gap_by_condition':gap.to_dict(orient='records'),'limitations':['T and I are task-condition labels, not directly observed physiological stress-onset labels.','The observed rest-to-task gap is an oracle retrospective feature unless independently documented as prospectively known.','Participant-independent folds do not remove scheduling or condition-order confounding.','SCL-only eligible cohort (47) differs from complete 50-transition cohort; compare only identical held-out rows.','Missing physiological values are imputed from training participants only; indicator columns may capture data availability.','Bootstrap uncertainty is participant-clustered and exploratory; it is not a confirmatory test of a preregistered hypothesis.','Prior LOSO predictions are reconciled, not regenerated; their feature preprocessing cannot be audited from prediction CSVs alone.','Pre-task SCL features support experimental-condition anticipation, not necessarily spontaneous stress anticipation.']}
 (out/'F35_summary_and_limitations.json').write_text(json.dumps(report,indent=2,allow_nan=False))
 lines=['# F3.5 — SWELL-KW protocol-aware reconciliation','',f"Participants: {report['participants_T_I']}; T/I transitions: {len(data)}; SCL eligible: {len(eligible)}.",f"Integrity checks all passed: {report['all_integrity_checks_passed']}",'','## LOSO comparisons','',results.to_markdown(index=False,floatfmt='.4f'),'','## Condition gaps','',gap.to_markdown(index=False,floatfmt='.2f'),'','## Interpretation','',*['- '+s for s in report['limitations']]]
 (out/'F35_manuscript_evidence_report.md').write_text('\n'.join(lines)+'\n')
 print('F3.5 completed. Output:',out.resolve());print(results.to_string(index=False));print('All integrity checks passed:',report['all_integrity_checks_passed'])

if __name__=='__main__':main()
