import argparse, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
from scipy.stats import wilcoxon
from reference_f37 import FEATURES
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
r=Path(a.root);o=Path(a.out);o.mkdir(parents=True,exist_ok=True)
names=['swell_rest_to_task_transitions.csv','swell_scl_temporal_T_I_complete.csv','swell_scl_temporal_T_I.csv'];t,c,s=[pd.read_csv(r/n) for n in names]
k=['PP','block','target'];v=[f'SCL_t{i}' for i in range(1,7)]
t=t[t.next_condition.isin(['T','I'])].rename(columns={'C':'block','next_condition':'target'}).copy();t['block']=t.block.astype(int)
assert len(t)==50 and t.PP.nunique()==25 and not t.duplicated(['PP','block']).any()
assert (t.groupby('PP').target.nunique()==2).all() and (t.groupby('PP').block.agg(lambda x:set(x)=={2,3})).all()
assert (pd.to_datetime(t.end)<pd.to_datetime(t.next_start)).all()
assert len(c)==50 and len(s)==47
for z in [c,s]: assert not z.duplicated(k).any()
d=t.merge(c[k+v],on=k,validate='one_to_one').merge(s[k+FEATURES],on=k,how='left',validate='one_to_one',indicator=True)
assert len(d)==50 and (d._merge=='both').sum()==47
assert ((d._merge=='both')==d[v].notna().any(axis=1)).all()
d=d.sort_values(['PP','block']).reset_index(drop=True);d['y']=(d.target=='T').astype(int);d['order']=d.PP.map(d.groupby('PP').target.agg(''.join));d['previous_T']=d.groupby('PP').y.shift();d['gap']=pd.to_numeric(d.rest_to_task_gap_min);d['oracle_order']=(d.order=='TI').astype(int)
for x in v:d['missing_'+x]=d[x].isna().astype(int)
d.to_csv(o/'cohort.csv',index=False)
pd.DataFrame([{'file':n,'sha256':hashlib.sha256((r/n).read_bytes()).hexdigest()} for n in names]).to_csv(o/'hashes.csv',index=False)
rows=[]
for cohort,g in [('ALL50',d),('SCL47',d[d._merge=='both']),('COMPLETE43',d[d[v].notna().all(axis=1)])]:
    arms={'prevalence':[], 'block':['block'],'missingness':['missing_'+x for x in v],'gap_oracle':['gap'],'history_rule':[], 'order_oracle':[]}
    if cohort!='ALL50':arms.update({'scl':FEATURES,'temporal':v,'block_scl':['block']+FEATURES,'history_scl':FEATURES})
    for pp in g.PP.unique():
        tr=g[g.PP!=pp];te=g[g.PP==pp]
        for arm,cols in arms.items():
            if cols:
                m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(max_iter=1000,random_state=37));m.fit(tr[cols],tr.y);q=m.predict_proba(te[cols])[:,1]
            else:q=np.repeat(tr.y.mean(),len(te))
            if arm in ['history_rule','history_scl']:
                # Conditional on known one-of-each schedule and observed block-2 condition.
                q=np.where(te.block==3,1-te.previous_T,q)
            if arm=='order_oracle':q=te.y.to_numpy() # explicitly label-derived ceiling
            for (_,z),prob in zip(te.iterrows(),q):rows.append(dict(cohort=cohort,arm=arm,PP=z.PP,block=z.block,order=z.order,y=z.y,p=prob))
f=pd.DataFrame(rows);assert not f.duplicated(['cohort','arm','PP','block']).any() and f.p.between(0,1).all();f.to_csv(o/'predictions.csv',index=False)
metrics=[];pairs=[];rng=np.random.default_rng(37);B=200 if a.smoke else 20000
for (cohort,arm),g in f.groupby(['cohort','arm']):
    for subset,h in [('ALL',g),('block2',g[g.block==2]),('block3',g[g.block==3]),('IT',g[g.order=='IT']),('TI',g[g.order=='TI'])]:
        if h.empty:continue
        both=h.y.nunique()==2
        metrics.append(dict(cohort=cohort,arm=arm,subset=subset,n=len(h),participants=h.PP.nunique(),brier=np.mean((h.y-h.p)**2),auc=roc_auc_score(h.y,h.p) if both else np.nan,ap=average_precision_score(h.y,h.p) if both else np.nan,ba=balanced_accuracy_score(h.y,h.p>=.5) if both else np.nan))
for cohort in ['SCL47','COMPLETE43']:
    g=f[f.cohort==cohort].copy();g['loss']=(g.y-g.p)**2
    for subset,h in [('ALL',g),('block2',g[g.block==2]),('block3',g[g.block==3])]:
        w=h.pivot(index=['PP','block'],columns='arm',values='loss')
        for base,aug in [('prevalence','scl'),('block','block_scl'),('history_rule','history_scl')]:
            z=(w[base]-w[aug]).groupby('PP').mean().to_numpy();b=rng.choice(z,(B,len(z)),replace=True).mean(axis=1)
            pairs.append(dict(cohort=cohort,subset=subset,base=base,aug=aug,n=len(z),delta=z.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),p=wilcoxon(z).pvalue if np.any(z!=0) else 1.))
m=pd.DataFrame(pairs);idx=np.argsort(m.p.to_numpy());adj=np.maximum.accumulate(m.p.to_numpy()[idx]*(len(m)-np.arange(len(m))));m['holm']=1.;m.loc[idx,'holm']=np.minimum(adj,1)
m.to_csv(o/'incremental.csv',index=False);pd.DataFrame(metrics).to_csv(o/'metrics.csv',index=False)
print('Cohorts:',d._merge.value_counts().to_dict(), 'complete',d[v].notna().all(axis=1).sum());print('Order:',d.groupby('PP').order.first().value_counts().to_dict());print('CORE COMPLETED')
