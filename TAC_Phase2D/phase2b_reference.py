import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from pathlib import Path
import argparse
# 5 s grid, 20 episodes per person, 120 s each; event at end of positive episode.
def generate(seed,n,q,a,rho,noise,h):
 r=np.random.default_rng(seed); m=20; T=24; g=np.repeat(np.arange(n),m); N=len(g)
 c=r.integers(0,2,N); y=np.where(r.random(N)<q,c,r.integers(0,2,N)); z=np.zeros((N,T)); z[:,0]=r.normal(size=N)
 for t in range(1,T): z[:,t]=rho*z[:,t-1]+np.sqrt(1-rho*rho)*r.normal(size=N)
 time=np.arange(T)*5; ramp=np.clip((time-30)/90,0,1)
 x=noise*z+c[:,None]*ramp+ a*y[:,None]*ramp+r.normal(0,.3,n)[g,None]
 # one prespecified decision per episode for risk; all causal decisions for alarms
 k=T-h//5; assert k>=3
 f=np.stack([x, np.concatenate([np.zeros((N,2)),x[:,2:]-x[:,:-2]],axis=1)],axis=2)
 return g,c,y,f,k

def run(seed,n,q,a,rho,noise,h):
 g,c,y,f,k=generate(seed,n,q,a,rho,noise,h); N=len(g); T=f.shape[1]; C=np.broadcast_to(c[:,None,None],(N,T,1)); X=[C,f,np.concatenate([C,f],axis=2)]; p=np.zeros((N,T,3)); support=np.zeros(N,bool); budgets=[.5,1,2,4]; alarm=[]
 def fit(A,tr): return LogisticRegression(max_iter=200).fit(A[tr,k],y[tr])
 def pred(model,A,idx): return model.predict_proba(A[idx].reshape(-1,A.shape[-1]))[:,1].reshape(len(idx),T)
 def counts(P,idx,threshold):
  # one alarm per episode; first crossing from 15 s to target decision inclusive
  hit=P[:,3:k+1]>=threshold; anyhit=hit.any(1); first=hit.argmax(1)+3; pos=y[idx]==1; neg=~pos
  return int(sum(anyhit&pos)),int(sum(anyhit&neg)),int(sum(pos)),float(sum(neg)*(k-2)*5/3600),float(sum((120-first*5)[anyhit&pos]))
 for tr,te in GroupKFold(5).split(c,y,g):
  for v in [0,1]:
   yy=y[tr][c[tr]==v]; support[te[c[te]==v]]=min(sum(yy==0),sum(yy==1))>=5
  for j,A in enumerate(X):
   p[te,:,j]=pred(fit(A,tr),A,te)
   inner=np.zeros((len(tr),T))
   for it,iv in GroupKFold(3).split(c[tr],y[tr],g[tr]): inner[iv]=pred(fit(A,tr[it]),A,tr[iv])
   maxima=inner[:,3:k+1].max(1); candidates=np.r_[np.inf,np.unique(maxima)[::-1]]
   neg=y[tr]==0; pos=~neg; exposure=sum(neg)*(k-2)*5/3600
   for b in budgets:
    negcounts=np.searchsorted(np.sort(maxima[neg]),candidates,side='left'); poscounts=np.searchsorted(np.sort(maxima[pos]),candidates,side='left'); feasible=np.flatnonzero(sum(neg)-negcounts<=b*exposure); threshold=candidates[feasible[np.argmin(poscounts[feasible])]]; d,fa,e,ex,lead=counts(p[te,:,j],te,threshold); alarm.append([j,b,d,fa,e,ex,lead])
 loss=(p[:,k,:]-y[:,None])**2; delta=loss[:,0]-loss[:,2]; d=np.array([delta[g==i].mean() for i in range(n)]); r=np.random.default_rng(seed+99999); lo,hi=np.quantile(d[r.integers(n,size=(2000,n))].mean(1),[.025,.975]); row=dict(seed=seed,n=n,q=q,a=a,rho=rho,noise=noise,h=h,delta=d.mean(),lo=lo,hi=hi,support=support.mean(),auc_c=roc_auc_score(y,p[:,k,0]),auc_x=roc_auc_score(y,p[:,k,1]),auc_cx=roc_auc_score(y,p[:,k,2]))
 for margin in [.001,.005,.01]:
  row[f'decision_{margin}']='unsupported' if not support.all() else 'positive' if lo>margin else 'below_margin' if hi<margin else 'inconclusive'
 for s in [1,5,10]:
  ok=np.zeros(N,bool)
  for tr,te in GroupKFold(5).split(c,y,g):
   for v in [0,1]:
    yy=y[tr][c[tr]==v]; ok[te[c[te]==v]]=min(sum(yy==0),sum(yy==1))>=s
  row[f'support_{s}']=ok.mean()
 ar=pd.DataFrame(alarm,columns=['model','budget','detected','false','events','hours','lead_sum']).groupby(['model','budget']).sum().reset_index(); ar=ar.assign(**{k:row[k] for k in ['seed','n','q','a','rho','noise','h']}); return row,ar
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=20);p.add_argument('--out',default='results');args=p.parse_args();out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
 base=(30,.5,1.,.6,1.,30); configs={base}
 for i,vals in enumerate([[15,30,60],[0,.25,.5,.75,.9,1],[0,.25,.5,1,2],[0,.3,.6,.9],[.5,1,2],[15,30,60,90]]):
  for v in vals: x=list(base);x[i]=v;configs.add(tuple(x))
 # null precursor at every confounding level
 for q in [0,.25,.5,.75,.9,1]: configs.add((30,q,0,.6,1,30))
 rows=[]; alarms=[]
 for cfg in sorted(configs):
  for seed in range(args.seeds):
   row,ar=run(10000+seed,*cfg);rows.append(row);alarms.append(ar)
 d=pd.DataFrame(rows); a=pd.concat(alarms);d.to_csv(out/'replicates.csv',index=False);a.to_csv(out/'alarms.csv',index=False); keys=['n','q','a','rho','noise','h'];d.groupby(keys).agg(delta=('delta','mean'),support=('support','mean'),auc_c=('auc_c','mean'),auc_x=('auc_x','mean'),auc_cx=('auc_cx','mean'),positive=('decision_0.005',lambda x:(x=='positive').mean()),unsupported=('decision_0.005',lambda x:(x=='unsupported').mean())).reset_index().to_csv(out/'summary.csv',index=False); a.groupby(keys+['model','budget'])[['detected','false','events','hours','lead_sum']].sum().reset_index().to_csv(out/'alarm_summary.csv',index=False)
