import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,LeaveOneOut
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
ap=argparse.ArgumentParser();ap.add_argument('--out',default='results_full');ap.add_argument('--smoke',action='store_true');a=ap.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
P=Path(__file__).parent; f=pd.read_csv(P/'features.csv'); al=pd.read_csv(P/'alignment.csv'); rng=np.random.default_rng(373)
assert len(f)==150 and len(al)==700
mods=['HR','SCL','RMSSD']; rows=[]
for r in f[f.block==2].itertuples():
 k=r.landmark; q=al[(al.PP==r.PP)&(al.block==2)&(al.landmark==k)].sort_values('time');assert len(q)==k
 for mode in ['annotation','strict']:
  z=dict(PP=r.PP,y=r.y,landmark=k,mode=mode)
  for m in mods:
   x=np.array([getattr(r,f'{m}_t{j+1}') for j in range(k)]);x=x.copy()
   if mode=='strict':x[q.source_matches.to_numpy()!=1]=np.nan
   mask=np.isfinite(x);v=x[mask];t=np.arange(k)[mask];z[m+'_count']=len(v)
   for j in range(k):z[f'{m}_missing{j+1}']=int(not mask[j])
   z[m+'_mean']=v.mean() if len(v) else np.nan
   for s,val in [('std',v.std() if len(v)>=2 else np.nan),('slope',np.polyfit(t,v,1)[0] if len(v)>=2 else np.nan),('change',v[-1]-v[0] if len(v)>=2 else np.nan)]:z[m+'_'+s]=val
  rows.append(z)
d=pd.DataFrame(rows);d.to_csv(out/'features.csv',index=False)
def fit(x,y,xt):
 if x.shape[1]==0:return np.full(len(xt),.5)
 keep=np.isfinite(x).any(axis=0);x=x[:,keep];xt=xt[:,keep]
 if not keep.any() or len(np.unique(y))<2:return np.full(len(xt),y.mean())
 med=np.nanmedian(x,axis=0);x=np.where(np.isfinite(x),x,med);xt=np.where(np.isfinite(xt),xt,med);sc=StandardScaler().fit(x);return LogisticRegression(C=1,max_iter=1000).fit(sc.transform(x),y).predict_proba(sc.transform(xt))[:,1]
def predict(x,y,splits):
 p=np.full(len(y),np.nan)
 for tr,te in splits:p[te]=fit(x[tr],y[tr],x[te])
 assert np.isfinite(p).all();return p
pred=[]; pairs=[]; null=[]; coverage=[]
for (mode,k),b in d.groupby(['mode','landmark']):
 for cohort,mask in [('ALL',np.ones(len(b),bool)),('HR',b.HR_count>=2),('COMMON',(b[[m+'_count' for m in mods]]>=2).all(axis=1)),('COMPLETE',(b[[m+'_count' for m in mods]]==k).all(axis=1))]:
  c=b[mask].reset_index(drop=True);y=c.y.to_numpy();base=dict(mode=mode,landmark=k,cohort=cohort);coverage.append(dict(**base,n=len(c),positive=sum(y)))
  if len(y)<4 or min(np.bincount(y,minlength=2))<2:continue
  hr=['HR_'+s for s in ['mean','std','slope','change']]; miss=[f'HR_missing{j+1}' for j in range(k)];arms={'fixed':[],'missing':miss,'absolute':hr[:1],'relative':hr[1:],'hr':hr,'missing_hr':miss+hr,'multi':[m+'_'+s for m in mods for s in ['mean','std','slope','change']]};arms.update({s:[s] for s in hr})
  loo=list(LeaveOneOut().split(y));splits=[('loso',0,loo)];nfold=min(5,min(np.bincount(y)))
  for rep in range(2 if a.smoke else 20):splits.append(('kfold',rep,list(StratifiedKFold(nfold,shuffle=True,random_state=373+rep).split(y,y))))
  for arm,cols in arms.items():
   x=c[cols].to_numpy(float)
   for method,rep,sp in splits:
    p=predict(x,y,sp)
    pred.extend(dict(**base,arm=arm,method=method,rep=rep,PP=pp,y=int(yy),p=pr) for pp,yy,pr in zip(c.PP,y,p))
   if cohort=='ALL' and arm in ['fixed','hr','absolute','relative','missing','multi']:
    for i in np.flatnonzero(y==1):
     for j in np.flatnonzero(y==0):
      te=np.array([i,j]);tr=np.setdiff1d(np.arange(len(y)),te);p=fit(x[tr],y[tr],x[te]);pairs.append(dict(**base,arm=arm,pos=c.PP[i],neg=c.PP[j],score=float(p[0]>p[1])+.5*float(p[0]==p[1])))
  if cohort=='ALL' and k==6:
   x=c[hr].to_numpy(float);obs=.25-np.mean((y-predict(x,y,loo))**2)
   for rep in range(9 if a.smoke else 999):
    yy=rng.permutation(y);v=.25-np.mean((yy-predict(x,yy,loo))**2);null.append(dict(**base,rep=rep,observed=obs,delta=v))
  print('DONE',base,flush=True)
p=pd.DataFrame(pred);p.to_csv(out/'predictions.csv',index=False);pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False);q=pd.DataFrame(pairs);q.to_csv(out/'pairs.csv',index=False);q.groupby(['mode','landmark','cohort','arm']).score.mean().rename('auc').to_csv(out/'pair_auc.csv');n=pd.DataFrame(null);n.to_csv(out/'permutation.csv',index=False);n.groupby(['mode','landmark','cohort']).apply(lambda g:(1+(g.delta>=g.observed).sum())/(1+len(g))).rename('pvalue').to_csv(out/'permutation_summary.csv')
metrics=[];inc=[];inf=[]
for key,g in p.groupby(['mode','landmark','cohort','method','rep']):
 base=dict(zip(['mode','landmark','cohort','method','rep'],key))
 for arm,h in g.groupby('arm'):metrics.append(dict(**base,arm=arm,n=len(h),auc=roc_auc_score(h.y,h.p),ap=average_precision_score(h.y,h.p),brier=np.mean((h.y-h.p)**2)))
 if base['method']!='loso':continue
 w=g.assign(loss=(g.y-g.p)**2).pivot(index='PP',columns='arm',values='loss')
 for aa,bb in [('fixed','hr'),('missing','missing_hr'),('absolute','hr'),('fixed','relative'),('hr','multi')]:
  v=w[aa]-w[bb];z=v.to_numpy();boot=z[rng.integers(len(z),size=(200 if a.smoke else 20000,len(z)))].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975]);inc.append(dict(**base,baseline=aa,augmented=bb,n=len(z),delta=z.mean(),lo=lo,hi=hi,pvalue=wilcoxon(z).pvalue if np.any(z) else 1.,margin005='above' if lo>.005 else 'below' if hi<.005 else 'inconclusive'))
  for pp in v.index:inf.append(dict(**base,baseline=aa,augmented=bb,excluded=pp,delta=v.drop(pp).mean()))
pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False);i=pd.DataFrame(inc);i['holm']=multipletests(i.pvalue,method='holm')[1];i.to_csv(out/'incremental.csv',index=False);pd.DataFrame(inf).to_csv(out/'influence.csv',index=False);print('EXTENSION 2B COMPLETED',len(p),len(i),flush=True)
