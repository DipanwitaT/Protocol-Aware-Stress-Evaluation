import argparse, pathlib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
P=pathlib.Path(__file__).parent
ap=argparse.ArgumentParser(); ap.add_argument('--out',default='results_full'); ap.add_argument('--smoke',action='store_true'); a=ap.parse_args(); out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
mods=['SCL','HR','RMSSD']; cols=['PP','C','Condition','timestamp']+mods
f=pd.read_csv(next(P.rglob('*timestamp-corrected).csv')),usecols=cols); orig=pd.read_csv(next(P.rglob('*final).csv')),usecols=cols); raw=pd.read_csv(next(P.rglob('*complete).txt')),sep='\t');
assert f.drop(columns='timestamp').equals(orig.drop(columns='timestamp'))
raw=raw[raw.timestamp.ne("timestamp")].copy(); raw[mods]=raw[mods].apply(pd.to_numeric,errors="raise"); raw.C=raw.C.astype(int)
for d in [f,raw]:
 d[mods]=d[mods].replace(999,np.nan); d['time']=pd.to_datetime(d.timestamp,format='%Y%m%dT%H%M%S%f',errors='raise')
# Verify repaired rows against original minute source, including missingness.
audit=[]
for i in np.flatnonzero(f.timestamp.ne(orig.timestamp)):
 r=f.iloc[i]; q=raw[(raw.PP==r.PP)&(raw.C==r.C)&(raw.time==r.time)]; ok=np.isclose(q[mods].to_numpy(float),r[mods].to_numpy(float),equal_nan=True).all(axis=1); audit.append(dict(row=i,PP=r.PP,block=r.C,old=orig.timestamp[i],new=r.timestamp,matches=int(ok.sum())))
pd.DataFrame(audit).to_csv(out/'timestamp_repairs.csv',index=False)
t=pd.read_csv(P/'swell_rest_to_task_transitions.csv'); t=t[t.next_condition.isin(['T','I'])]; assert len(t)==50 and not t.duplicated(['PP','C']).any(); rows=[]; align=[]
for r in t.itertuples():
 start=pd.Timestamp(r.start); end=pd.Timestamp(r.end); nxt=pd.Timestamp(r.next_start); assert end<nxt
 q=f[(f.PP==r.PP)&(f.C==r.C)&(f.Condition=='R')&(f.time>=start)&(f.time<=end)].sort_values('time'); assert not q.time.duplicated().any()
 for k in [3,5,6]:
  times=pd.date_range(start,periods=k,freq='min'); v=q.set_index('time')[mods].reindex(times); assert times[-1]<nxt
  z=dict(PP=r.PP,block=r.C,y=int(r.next_condition=='T'),landmark=k)
  for m in mods:
   x=v[m].to_numpy(); mask=np.isfinite(x); xx=x[mask]; tt=np.arange(k)[mask]; z[m+'_count']=len(xx)
   for j,val in enumerate(x): z[f'{m}_t{j+1}']=val; z[f'{m}_missing{j+1}']=int(not np.isfinite(val))
   z[m+'_mean']=xx.mean() if len(xx) else np.nan; z[m+'_std']=xx.std() if len(xx)>=2 else np.nan; z[m+'_slope']=np.polyfit(tt,xx,1)[0] if len(xx)>=2 else np.nan; z[m+'_change']=xx[-1]-xx[0] if len(xx)>=2 else np.nan
  rows.append(z)
  for tm in times:
   rr=q[q.time==tm]; src=raw[(raw.PP==r.PP)&(raw.C==r.C)&(raw.time==tm)]; match=0 if rr.empty else int(np.isclose(src[mods].to_numpy(float),rr.iloc[0][mods].to_numpy(float),equal_nan=True).all(axis=1).sum()); align.append(dict(PP=r.PP,block=r.C,landmark=k,time=tm,annotated=len(rr),source_matches=match))
d=pd.DataFrame(rows); d.to_csv(out/'features.csv',index=False); pd.DataFrame(align).to_csv(out/'alignment.csv',index=False)
preds=[]
for k in [3,5,6]:
 b=d[d.landmark==k];
 for cohort,mask in [('ALL50',np.ones(len(b),bool)),('SCL',b.SCL_count>=2),('COMMON',np.logical_and.reduce([b[m+'_count']>=2 for m in mods])),('COMPLETE',np.logical_and.reduce([b[m+'_count']==k for m in mods]))]:
  for scope in ['both','block2','block3']:
   c=b[mask]; c=c if scope=='both' else c[c.block==int(scope[-1])];
   if c.PP.nunique()<4 or c.y.value_counts().min()<2 or c.y.nunique()<2: continue
   feat=lambda ms:[m+'_'+s for m in ms for s in ['mean','std','slope','change']]
   missing=[f'{m}_missing{j+1}' for m in mods for j in range(k)]
   arms={'fixed':[], 'prevalence':[], 'block':['block'],'missing':missing,'scl':feat(['SCL']),'hr':feat(['HR']),'rmssd':feat(['RMSSD']),'cardiac':feat(['HR','RMSSD']),'multi':feat(mods),'block_multi':['block']+feat(mods),'missing_multi':missing+feat(mods),'history':[],'history_multi':[]}
   for pp in c.PP.unique():
    tr=c[c.PP!=pp]; te=c[c.PP==pp]; fitted={}
    for arm,fs in arms.items():
     if arm=='fixed': p=np.full(len(te),.5)
     elif arm=='prevalence': p=np.full(len(te),tr.y.mean())
     elif arm.startswith('history'):
      p=np.full(len(te),.5) if arm=='history' else fitted['multi'].copy(); prev=int(b[(b.PP==pp)&(b.block==2)].y.iloc[0]); p[te.block.to_numpy()==3]=1-prev
     else:
      x=tr[fs]; keep=x.columns[x.notna().any()]; x=x[keep]; med=x.median(); xx=x.fillna(med); yy=te[keep].fillna(med)
      if not len(keep) or tr.y.nunique()<2: p=np.full(len(te),tr.y.mean())
      else:
       sc=StandardScaler().fit(xx); model=LogisticRegression(C=1,max_iter=1000).fit(sc.transform(xx),tr.y); p=model.predict_proba(sc.transform(yy))[:,1]
     fitted[arm]=p
     for r,prob in zip(te.itertuples(),p): preds.append(dict(landmark=k,cohort=cohort,scope=scope,arm=arm,PP=pp,block=r.block,y=r.y,p=prob))
p=pd.DataFrame(preds); p.to_csv(out/'predictions.csv',index=False); metrics=[]; inc=[]; rng=np.random.default_rng(372)
for key,g in p.groupby(['landmark','cohort','scope']):
 base=dict(zip(['landmark','cohort','scope'],key))
 for arm,h in g.groupby('arm'):
  metrics.append(dict(**base,arm=arm,n=len(h),participants=h.PP.nunique(),auc=roc_auc_score(h.y,h.p),ap=average_precision_score(h.y,h.p),ba=balanced_accuracy_score(h.y,h.p>=.5),brier=np.mean((h.y-h.p)**2)))
 g=g.assign(loss=(g.y-g.p)**2); w=g.pivot(index=['PP','block'],columns='arm',values='loss').groupby(level=0).mean()
 for aa,bb in [('fixed','scl'),('fixed','cardiac'),('fixed','multi'),('scl','multi'),('block','block_multi'),('missing','missing_multi'),('history','history_multi')]:
  v=(w[aa]-w[bb]).to_numpy(); boot=v[rng.integers(len(v),size=(200 if a.smoke else 20000,len(v)))].mean(axis=1); lo,hi=np.quantile(boot,[.025,.975]); pv=wilcoxon(v).pvalue if np.any(v) else 1.; inc.append(dict(**base,baseline=aa,augmented=bb,n=len(v),delta=v.mean(),lo=lo,hi=hi,pvalue=pv))
pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False); i=pd.DataFrame(inc); i['holm']=multipletests(i.pvalue,method='holm')[1]; i.to_csv(out/'incremental.csv',index=False); print('EXTENSION 2 COMPLETED',len(p),len(i))
