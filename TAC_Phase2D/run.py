import argparse,itertools,os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from phase2c_reference import fit_predict,generate,BUDGETS
MODELS=['lr','cnn','lstm','tscl']
CONFIGS=list(itertools.product([0,.5,.9,1],[0,1]))
def logit(p):
 p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def calibrator(p,y):
 m=LogisticRegression(C=1e3).fit(logit(p).reshape(-1,1),y)
 return lambda x:m.predict_proba(logit(x).reshape(-1,1))[:,1].reshape(x.shape)
def threshold(p,y,k,b):
 mx=p[:,3:k+1].max(1); neg=y==0; pos=~neg; cand=np.r_[np.inf,np.unique(mx)[::-1]]
 nc=sum(neg)-np.searchsorted(np.sort(mx[neg]),cand); pc=sum(pos)-np.searchsorted(np.sort(mx[pos]),cand)
 ok=np.flatnonzero(nc<=b*sum(neg)*(k-2)*5/3600); return cand[ok[np.argmax(pc[ok])]]
def run(model,q,a,seed,epochs):
 g,c,y,f,k=generate(seed,30,q,a,.6,1.,30); N,T,_=f.shape
 H=np.stack([f[:,np.maximum(np.arange(T)-lag,0)] for lag in [3,2,1,0]],axis=2); C=np.broadcast_to(c[:,None,None,None],(N,T,4,1)); arrays=[C,H,np.concatenate([C,H],axis=-1)]
 pred=[]; alarms=[]
 for fold,(tr,te) in enumerate(GroupKFold(5).split(c,y,g)):
  # Three disjoint training subsets: fit, calibration, threshold selection.
  fit0,hold=next(GroupShuffleSplit(n_splits=1,test_size=8,random_state=seed+fold).split(tr,groups=g[tr])); cal0,thr0=next(GroupShuffleSplit(n_splits=1,test_size=4,random_state=seed+fold+123).split(hold,groups=g[tr[hold]])); fit,cal,thr=tr[fit0],tr[hold[cal0]],tr[hold[thr0]]
  assert not (set(g[fit])&set(g[cal]) or set(g[fit])&set(g[thr]) or set(g[cal])&set(g[thr]) or set(g[tr])&set(g[te]))
  for arm,A in enumerate(arrays):
   outer=fit_predict(A,y,tr,te,k,model,seed+fold,'cpu',epochs); inner=np.zeros((len(tr),T))
   for it,iv in GroupKFold(3).split(c[tr],y[tr],g[tr]): inner[iv]=fit_predict(A,y,tr[it],tr[iv],k,model,seed+fold,'cpu',epochs)
   ids=np.r_[cal,thr,te]; pp=fit_predict(A,y,fit,ids,k,model,seed+fold,'cpu',epochs); pc,pt,pe=np.split(pp,[len(cal),len(cal)+len(thr)])
   transform=calibrator(pc[:,k],y[cal]); cross=calibrator(inner[:,k],y[tr])
   for method,P,V,vy in [('transfer_raw',outer,inner,y[tr]),('transfer_platt',cross(outer),cross(inner),y[tr]),('fixed_raw',pe,pt,y[thr]),('fixed_platt',transform(pe),transform(pt),y[thr])]:
    for i,idx in enumerate(te): pred.append(dict(fold=fold,episode=int(idx),participant=int(g[idx]),y=int(y[idx]),c=int(c[idx]),arm=arm,method=method,**{f'p{t}':float(P[i,t]) for t in range(T)}))
    for b in BUDGETS:
     th=threshold(V,vy,k,b); hit=P[:,3:k+1]>=th; anyhit=hit.any(1); pos=y[te]==1; first=hit.argmax(1)+3; hours=sum(~pos)*(k-2)*5/3600
     alarms.append(dict(fold=fold,arm=arm,method=method,budget=b,threshold=th,detected=sum(anyhit&pos),false=sum(anyhit&~pos),events=sum(pos),hours=hours,lead_sum=sum((120-first*5)[anyhit&pos]),validation_false=sum((V[:,3:k+1].max(1)>=th)&(vy==0)),validation_hours=sum(vy==0)*(k-2)*5/3600))
 return pd.DataFrame(pred),pd.DataFrame(alarms)
def main():
 p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS);p.add_argument('--seeds',type=int,default=20);p.add_argument('--epochs',type=int,default=20);p.add_argument('--limit-configs',type=int,default=8);p.add_argument('--out',default='results_full');args=p.parse_args(); root=Path(args.out);root.mkdir(exist_ok=True,parents=True)
 for model,(q,a),seed in itertools.product(args.models,CONFIGS[:args.limit_configs],range(10000,10000+args.seeds)):
  dest=root/f'{model}_{q}_{a}_{seed}_ep{args.epochs}.zip'
  if dest.exists():continue
  pred,alarms=run(model,q,a,seed,args.epochs)
  import zipfile
  tmp=dest.with_suffix('.tmp');
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
   for name,df in [('predictions',pred),('alarms',alarms)]: z.writestr(name+'.csv',df.assign(model=model,q=q,a=a,seed=seed,epochs=args.epochs).to_csv(index=False))
  os.replace(tmp,dest);print(dest,flush=True)
if __name__=='__main__':main()
