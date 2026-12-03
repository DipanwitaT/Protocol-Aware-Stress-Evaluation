import argparse,zipfile
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--expected',type=int,default=640);args=p.parse_args();root=Path(args.root); files=sorted(root.glob('*.zip'));assert len(files)==args.expected,(len(files),args.expected)
rows=[];alarms=[];bins=[];deltas=[]
for f in files:
 with zipfile.ZipFile(f) as z:
  d=pd.read_csv(z.open('predictions.csv')); a=pd.read_csv(z.open('alarms.csv'))
 assert len(d)==7200 and len(a)==240 and not d.duplicated(['episode','arm','method']).any() and not a.duplicated(['fold','arm','method','budget']).any()
 assert d.filter(regex=r'^p\d+$').apply(lambda s:s.between(0,1).all()).all()
 keys={k:d[k].iloc[0] for k in ['model','q','a','seed','epochs']}
 for (method,arm),v in d.groupby(['method','arm']):
  y=v.y.to_numpy(); prob=v.p18.to_numpy(); b=np.minimum((prob*10).astype(int),9); base=y.mean(); rel=res=0.; grouped=np.zeros(len(y))
  for i in np.unique(b):
   ix=b==i; obs=y[ix].mean(); avg=prob[ix].mean(); w=ix.mean(); rel+=w*(avg-obs)**2;res+=w*(obs-base)**2;grouped[ix]=avg;bins.append(dict(**keys,method=method,arm=arm,bin=int(i),n=sum(ix),observed=obs,predicted=avg))
  bs=np.mean((prob-y)**2); unc=base*(1-base); rows.append(dict(**keys,method=method,arm=arm,brier=bs,auc=roc_auc_score(y,prob),reliability=rel,resolution=res,uncertainty=unc,binning_residual=bs-(rel-res+unc)))
 for method,v in d.groupby('method'):
  w=v.pivot(index=['episode','participant','y'],columns='arm',values='p18').reset_index(); w['delta']=(w[0]-w.y)**2-(w[2]-w.y)**2; x=w.groupby('participant').delta.mean().to_numpy(); lo,hi=np.quantile(x[np.random.default_rng(int(keys['seed'])+99999).integers(len(x),size=(2000,len(x)))].mean(1),[.025,.975]);deltas.append(dict(**keys,method=method,delta=x.mean(),lo=lo,hi=hi))
 alarms.append(a)
r=pd.DataFrame(rows); delta=pd.DataFrame(deltas); a=pd.concat(alarms); assert not r.duplicated(['model','q','a','seed','method','arm']).any(); r.to_csv(root/'risk.csv',index=False);delta.to_csv(root/'delta.csv',index=False);pd.DataFrame(bins).to_csv(root/'calibration_bins.csv',index=False);a.to_csv(root/'alarm_folds.csv',index=False)
keys=['model','q','a','seed','method','arm','budget']; s=a.groupby(keys,as_index=False)[['detected','false','events','hours','lead_sum']].sum();s['far']=s['false']/s.hours;s['sensitivity']=s.detected/s.events;s['lead']=s.lead_sum/s.detected.replace(0,np.nan);s['violation']=s.far>s.budget;s.to_csv(root/'alarm_replicates.csv',index=False);print('Verified',len(files),'replicates')
