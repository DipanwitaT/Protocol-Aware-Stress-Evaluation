import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score
from scipy.stats import wilcoxon
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();o=Path(a.out);o.mkdir(parents=True,exist_ok=True)
r=Path(__file__).parent;d=pd.read_csv(r/'cohort.csv');core=pd.read_csv(r/'core_predictions.csv');v=[f'SCL_t{i}' for i in range(1,7)];f=['SCL_mean','SCL_std','SCL_slope','SCL_half_difference'];m=['missing_'+x for x in v];rng=np.random.default_rng(371);B=200 if a.smoke else 20000;P=19 if a.smoke else 999
assert len(d)==50 and not d.duplicated(['PP','block']).any() and (d.groupby('PP').y.nunique()==2).all()
assert len(core)==1200 and not core.duplicated(['cohort','arm','PP','block']).any()
d['rest_duration_min']=(pd.to_datetime(d.end)-pd.to_datetime(d.start)).dt.total_seconds()/60
assert (pd.to_datetime(d.end)<pd.to_datetime(d.next_start)).all()
d[['PP','block','target','start','end','next_start','gap','rest_duration_min']+v].to_csv(o/'temporal_audit.csv',index=False)
def pred(g,cols,y='y'):
 q=np.empty(len(g));g=g.reset_index(drop=True)
 for pp in g.PP.unique():
  te=g.PP==pp;tr=~te
  if not cols or g.loc[tr,y].nunique()<2:q[te]=g.loc[tr,y].mean();continue
  model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(max_iter=1000,random_state=37));model.fit(g.loc[tr,cols],g.loc[tr,y]);q[te]=model.predict_proba(g.loc[te,cols])[:,1]
 return q
def auc(y,p):return roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan
rows=[];support=[];null=[];inter=[]
for cohort,g in [('ALL50',d),('SCL47',d[d._merge=='both']),('COMPLETE43',d[d[v].notna().all(axis=1)])]:
 for scope,h in [('both',g),('block2',g[g.block==2]),('block3',g[g.block==3])]:
  h=h.reset_index(drop=True).copy();arms={'train_prevalence':[], 'missingness':m,'block':['block']}
  if cohort!='ALL50':arms.update({'scl':f,'temporal':v,'block_scl':['block']+f,'missing_scl':m+f})
  for arm,cols in arms.items():
   q=pred(h,cols);rows.append(h[['PP','block','order','y']].assign(cohort=cohort,scope=scope,arm=arm,p=q))
  for arm,q in [('fixed_half',np.full(len(h),.5)),('history_rule',np.where(h.block==3,1-h.previous_T,.5))]:rows.append(h[['PP','block','order','y']].assign(cohort=cohort,scope=scope,arm=arm,p=q))
  for _,z in h.iterrows():
   tr=h[(h.PP!=z.PP)&(h.block==z.block)]
   if z.block==3:tr=tr[tr.previous_T==z.previous_T]
   support.append(dict(cohort=cohort,scope=scope,PP=z.PP,block=z.block,n0=(tr.y==0).sum(),n1=(tr.y==1).sum()))
 # permutation: exchange block-2 labels across participants, preserve class counts and block-3 complement in original schedule
 if cohort=='SCL47':
  h=g[g.block==2].reset_index(drop=True).copy();obs=np.mean((h.y-.5)**2-(h.y-pred(h,f))**2)
  for j in range(P):
   h['yp']=rng.permutation(h.y);q=pred(h,f,'yp');null.append(dict(rep=j,delta=np.mean((h.yp-.5)**2-(h.yp-q)**2),observed=obs))
  # descriptive order contrast, bootstrap fixed predictions by participant within strata
  h=core[(core.cohort==cohort)&(core.arm=='scl')];groups=[h[h.order==k] for k in ['IT','TI']];diff=auc(groups[1].y,groups[1].p)-auc(groups[0].y,groups[0].p)
  vals=[]
  for j in range(B):
   aa=[]
   for gg in groups:
    ids=gg.PP.unique();ix={k:np.flatnonzero(gg.PP.to_numpy()==k) for k in ids};ii=np.concatenate([ix[k] for k in rng.choice(ids,len(ids))]);aa.append(auc(gg.y.to_numpy()[ii],gg.p.to_numpy()[ii]))
   vals.append(aa[1]-aa[0])
  inter.append(dict(contrast='TI_minus_IT_auc',delta=diff,lo=np.nanquantile(vals,.025),hi=np.nanquantile(vals,.975)))
q=pd.concat(rows,ignore_index=True);q.to_csv(o/'predictions.csv',index=False);pd.DataFrame(support).to_csv(o/'support.csv',index=False);pd.DataFrame(inter).to_csv(o/'order_contrast.csv',index=False);n=pd.DataFrame(null);n.to_csv(o/'permutation.csv',index=False);pd.DataFrame([dict(observed=n.observed.iloc[0],p=(1+(n.delta>=n.observed.iloc[0]).sum())/(1+len(n)),replicates=len(n))]).to_csv(o/'permutation_summary.csv',index=False)
metrics=[];pairs=[];influence=[]
for (c,s,arm),h in q.groupby(['cohort','scope','arm']):
 metrics.append(dict(cohort=c,scope=s,arm=arm,n=len(h),brier=np.mean((h.y-h.p)**2),auc=auc(h.y,h.p),ap=average_precision_score(h.y,h.p),ba=balanced_accuracy_score(h.y,h.p>=.5)))
for (c,s),h in q.groupby(['cohort','scope']):
 h=h.assign(loss=(h.y-h.p)**2);w=h.pivot(index=['PP','block'],columns='arm',values='loss')
 for base,aug in [('fixed_half','scl'),('train_prevalence','scl'),('block','block_scl'),('missingness','missing_scl'),('fixed_half','temporal')]:
  if aug not in w:continue
  z=(w[base]-w[aug]).groupby('PP').mean();b=rng.choice(z.to_numpy(),(B,len(z)),replace=True).mean(axis=1);lo,hi=np.quantile(b,[.025,.975]);pairs.append(dict(cohort=c,scope=s,base=base,aug=aug,n=len(z),delta=z.mean(),lo=lo,hi=hi,p=wilcoxon(z).pvalue if np.any(z!=0) else 1,**{f'margin_{t}': 'above' if lo>t else 'below' if hi<t else 'inconclusive' for t in [.001,.005,.01]}))
  for pp in z.index:influence.append(dict(cohort=c,scope=s,base=base,aug=aug,excluded=pp,delta=z.drop(pp).mean()))
t=pd.DataFrame(pairs);ix=np.argsort(t.p.to_numpy());t['holm']=1.;t.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(t.p.to_numpy()[ix]*(len(t)-np.arange(len(t)))));t.to_csv(o/'incremental.csv',index=False);pd.DataFrame(metrics).to_csv(o/'metrics.csv',index=False);pd.DataFrame(influence).to_csv(o/'influence.csv',index=False);print('EXTENSION 1 COMPLETED',len(q),len(t),flush=True)
