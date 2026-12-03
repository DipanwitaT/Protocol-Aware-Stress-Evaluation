#!/usr/bin/env python3
"""F3.6 SWELL-KW order identifiability and protocol baseline audit.
Dependencies: pandas numpy scikit-learn. No tabulate required.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score

def metric(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,float)
    return {'n':len(y),'balanced_accuracy':float(balanced_accuracy_score(y,p>=.5)),'auroc':float(roc_auc_score(y,p)) if len(set(y))==2 else None,'accuracy':float(accuracy_score(y,p>=.5))}

def loso(df, cols, mode='logistic'):
    out=[]
    for pp in sorted(df.PP.unique()):
        tr=df[df.PP!=pp];te=df[df.PP==pp]
        if mode=='block_lookup':
            probs=tr.groupby('block').y.mean(); prior=tr.y.mean()
            p=te.block.map(probs).fillna(prior).to_numpy(float)
        else:
            pipe=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(max_iter=1000,random_state=36))
            pipe.fit(tr[cols],tr.y)
            p=pipe.predict_proba(te[cols])[:,1]
        for (_,r),v in zip(te.iterrows(),p):out.append({'PP':r.PP,'block':int(r.block),'target':r.target,'y':int(r.y),'prob_T':float(v),'model':mode if mode=='block_lookup' else '+'.join(cols)})
    return pd.DataFrame(out)

def boot(df, names, reps, seed):
    rng=np.random.default_rng(seed);pps=np.array(sorted(df.PP.unique()));rows=[]
    for name in names:
        z=df[df.model==name];m=metric(z.y,z.prob_T);vals=[]
        groups={pp:z[z.PP==pp] for pp in pps}
        for _ in range(reps):
            s=pd.concat([groups[pp] for pp in rng.choice(pps,len(pps),replace=True)],ignore_index=True)
            if s.y.nunique()<2:continue
            vals.append(metric(s.y,s.prob_T)['auroc'])
        rows.append({'model':name,**m,'auroc_ci_low':float(np.quantile(vals,.025)) if vals else None,'auroc_ci_high':float(np.quantile(vals,.975)) if vals else None,'valid_replicates':len(vals)})
    return pd.DataFrame(rows)

def main():
    a=argparse.ArgumentParser();a.add_argument('--input-dir',required=True);a.add_argument('--output-dir',required=True);a.add_argument('--bootstrap-replicates',type=int,default=3000);a.add_argument('--seed',type=int,default=36);args=a.parse_args()
    inp=Path(args.input_dir);out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    files=['swell_rest_to_task_transitions.csv','swell_scl_temporal_T_I_complete.csv','swell_scl_temporal_T_I.csv']
    for f in files:
        if not (inp/f).is_file():raise FileNotFoundError(str(inp/f))
    trans=pd.read_csv(inp/files[0]);complete=pd.read_csv(inp/files[1]);scl=pd.read_csv(inp/files[2])
    ti=trans[trans.next_condition.isin(['T','I'])].copy().rename(columns={'C':'block','next_condition':'target'})
    ti['block']=ti.block.astype(int);ti['y']=(ti.target=='T').astype(int)
    assert len(ti)==50 and ti.PP.nunique()==25 and not ti.duplicated(['PP','block']).any()
    assert (ti.groupby('PP').target.nunique()==2).all(), 'Each participant must have both T and I'
    order=ti.sort_values(['PP','block']).groupby('PP').target.agg(lambda s:''.join(s))
    order_counts=order.value_counts().to_dict()
    ti['order_group']=ti.PP.map(order)
    ti['rest_to_task_gap_min']=pd.to_numeric(ti.rest_to_task_gap_min,errors='coerce')
    ti['block3']=(ti.block==3).astype(int)
    ti['gap']=ti.rest_to_task_gap_min
    join=ti.merge(complete,on=['PP','block','target'],how='left',validate='one_to_one',indicator=True)
    join_ok=bool((join._merge=='both').all())
    eligible=ti.merge(scl[['PP','block','target','SCL_mean','SCL_std','SCL_slope','SCL_half_difference']],on=['PP','block','target'],how='inner',validate='one_to_one')
    eligible['block3']=(eligible.block==3).astype(int)
    eligible['gap']=eligible.rest_to_task_gap_min
    # Critically, order_group is computed from BOTH labels and is not a deployable feature.
    # It is an oracle diagnostic only.
    audit=[]
    for pp in sorted(ti.PP.unique()):
        test=ti[ti.PP==pp];train=ti[ti.PP!=pp]
        b2_train=train[train.block==2].y.mean();b2_test=int(test[test.block==2].y.iloc[0])
        audit.append({'PP':pp,'order_group':order[pp],'heldout_block2_T':b2_test,'train_block2_T_rate':b2_train,'train_majority_block2_T':int(b2_train>=.5),'majority_rule_correct_block2':int(int(b2_train>=.5)==b2_test)})
    pd.DataFrame(audit).to_csv(out/'F36_loso_order_inversion.csv',index=False)
    pd.crosstab(ti.block,ti.target).to_csv(out/'F36_block_condition_table.csv')
    ti.groupby(['order_group','target']).gap.agg(['count','mean','median','min','max']).reset_index().to_csv(out/'F36_gap_by_order_and_condition.csv',index=False)
    pred=[]
    for label,d in [('ALL50',ti),('SCL47',eligible)]:
        for cols in [['block3'],['gap'],['block3','gap']]:
            p=loso(d,cols);p['model']=label+'__'+'+'.join(cols);pred.append(p)
        p=loso(d,['block3'],mode='block_lookup');p['model']=label+'__block_lookup';pred.append(p)
        if label=='SCL47':
            for cols in [['SCL_mean','SCL_std','SCL_slope','SCL_half_difference'],['SCL_mean','SCL_std','SCL_slope','SCL_half_difference','block3']]:
                p=loso(d,cols);p['model']=label+'__'+'+'.join(cols);pred.append(p)
    predictions=pd.concat(pred,ignore_index=True);predictions.to_csv(out/'F36_loso_predictions.csv',index=False)
    met=[]
    for name,g in predictions.groupby('model'):met.append({'model':name,'participants':g.PP.nunique(),**metric(g.y,g.prob_T)})
    pd.DataFrame(met).to_csv(out/'F36_model_metrics.csv',index=False)
    bs=[]
    for label in ['ALL50','SCL47']:
        z=predictions[predictions.model.str.startswith(label+'__')]
        bs.append(boot(z,z.model.unique(),args.bootstrap_replicates,args.seed))
    pd.concat(bs,ignore_index=True).to_csv(out/'F36_cluster_bootstrap.csv',index=False)
    # Paired SCL minus block baseline AUROC; participant bootstrap.
    z=predictions[predictions.model.str.startswith('SCL47__')]
    m_scl='SCL47__SCL_mean+SCL_std+SCL_slope+SCL_half_difference';m_block='SCL47__block3'
    aa=z[z.model==m_scl].sort_values(['PP','block']).reset_index(drop=True)
    bb=z[z.model==m_block].sort_values(['PP','block']).reset_index(drop=True)
    assert aa[['PP','block','y']].equals(bb[['PP','block','y']])
    rng=np.random.default_rng(args.seed);groups={pp:np.where(aa.PP==pp)[0] for pp in aa.PP.unique()};pps=list(groups)
    diffs=[]
    for _ in range(args.bootstrap_replicates):
        ix=np.concatenate([groups[p] for p in rng.choice(pps,len(pps),replace=True)])
        if len(set(aa.y.iloc[ix]))<2:continue
        diffs.append(roc_auc_score(aa.y.iloc[ix],aa.prob_T.iloc[ix])-roc_auc_score(bb.y.iloc[ix],bb.prob_T.iloc[ix]))
    delta=float(roc_auc_score(aa.y,aa.prob_T)-roc_auc_score(bb.y,bb.prob_T))
    pd.DataFrame([{'comparison':'SCL47 SCL features minus block3','delta_auroc':delta,'ci_low':float(np.quantile(diffs,.025)),'ci_high':float(np.quantile(diffs,.975)),'bootstrap_replicates_valid':len(diffs)}]).to_csv(out/'F36_paired_auc_difference.csv',index=False)
    checks={'all50_transitions':len(ti)==50,'25_participants':ti.PP.nunique()==25,'one_T_one_I_each':bool((ti.groupby('PP').target.nunique()==2).all()),'join_all50':join_ok,'SCL47_records':len(eligible)==47,'pre_task_rest_end':bool((pd.to_datetime(ti.end)<pd.to_datetime(ti.next_start)).all())}
    pd.DataFrame([{'check':k,'passed':v} for k,v in checks.items()]).to_csv(out/'F36_integrity_checks.csv',index=False)
    manifest=[{'file':f,'sha256':hashlib.sha256((inp/f).read_bytes()).hexdigest()} for f in files]
    pd.DataFrame(manifest).to_csv(out/'F36_input_sha256.csv',index=False)
    result={'participants':25,'transitions':50,'scl_eligible':len(eligible),'condition_order_counts':order_counts,'majority_rule_correct_block2_count':int(sum(x['majority_rule_correct_block2'] for x in audit)),'checks':checks,'limitations':['T/I are experimental conditions, not observed physiological stress onset','Order group uses both target labels and is diagnostic only; it must never enter predictive features','Observed rest-to-task gap is retrospective unless independently prospectively known','SCL47 results cannot be directly compared with ALL50 results','Nested feature selection is not implemented; F3.6 is an audit of fixed representations','Bootstrap confidence intervals are exploratory and cluster participants, not independent transitions']}
    (out/'F36_summary.json').write_text(json.dumps(result,indent=2))
    metrics=pd.read_csv(out/'F36_model_metrics.csv')
    lines=['# F3.6 SWELL-KW condition-order identifiability audit','',f"Participants: 25; transitions: 50; SCL-eligible: {len(eligible)}.",f"Order counts: {order_counts}.",f"LOSO majority block-2 rule correct for {result['majority_rule_correct_block2_count']}/25 participants.",'','## LOSO model metrics','',metrics.to_string(index=False),'','## Interpretation','', 'Block-only inversion can arise from balanced crossover assignment: removing one participant shifts the training-set majority toward the opposite sequence. This is a CV/design artifact, not evidence of a strong reverse physiological predictor.','', 'Do not use full participant condition order as a prospective feature: it is derived from target labels.','', 'Gap-based models are retrospective oracle diagnostics.','', 'T/I condition anticipation is not equivalent to physiological stress-onset prediction.','', '## Limitations','']+['- '+s for s in result['limitations']]
    (out/'F36_manuscript_evidence_report.md').write_text('\n'.join(lines)+'\n')
    print('F3.6 completed. Results:',out.resolve());print('Order counts:',order_counts);print('LOSO block-2 majority correct:',result['majority_rule_correct_block2_count'],'/25');print(metrics[['model','balanced_accuracy','auroc']].to_string(index=False))
if __name__=='__main__':main()
