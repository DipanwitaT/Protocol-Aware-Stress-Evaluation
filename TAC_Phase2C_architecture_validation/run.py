import argparse, itertools, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from phase2b_reference import generate

MODELS=['lr','rf','xgb','cnn','lstm','tscl']
BUDGETS=[.5,1,2,4]

def fit_predict(A,y,tr,te,k,kind,seed,device,epochs):
    # A: episodes x decision times x history x channels
    if kind in ['lr','rf','xgb']:
        if kind=='lr': model=LogisticRegression(max_iter=500)
        elif kind=='rf': model=RandomForestClassifier(n_estimators=100,min_samples_leaf=5,random_state=seed,n_jobs=1)
        else:
            from xgboost import XGBClassifier
            model=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,n_jobs=1,random_state=seed,verbosity=0)
        model.fit(A[tr,k].reshape(len(tr),-1),y[tr]); return model.predict_proba(A[te].reshape(len(te)*A.shape[1],-1))[:,1].reshape(len(te),-1)
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.manual_seed(seed); torch.set_num_threads(1)
    if device=='cuda': torch.cuda.manual_seed_all(seed)
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); d=A.shape[-1]
            self.enc=nn.LSTM(d,32,batch_first=True) if kind=='lstm' else nn.Sequential(nn.Conv1d(d,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
            self.head=nn.Linear(32,1); self.proj=nn.Linear(32,16)
        def encode(self,x):
            return self.enc(x)[0][:,-1] if kind=='lstm' else self.enc(x.transpose(1,2)).squeeze(-1)
        def forward(self,x): return self.head(self.encode(x)).squeeze(-1)
    net=Net().to(device); opt=torch.optim.Adam(net.parameters(),lr=.001)
    X=torch.tensor(A[tr,k],dtype=torch.float32,device=device); Y=torch.tensor(y[tr],dtype=torch.float32,device=device)
    if kind=='tscl':
        # Fold-local adjacent causal windows; a TSCL-style baseline, not original TSCL.
        for ep in range(epochs):
            for ix in torch.randperm(len(tr)).split(64):
                if len(ix)<2: continue
                z=F.normalize(net.proj(net.encode(X[ix])),dim=1)
                prev=torch.tensor(A[tr[ix.numpy()],k-1],dtype=torch.float32,device=device)
                w=F.normalize(net.proj(net.encode(prev)),dim=1)
                logits=z@w.T/.2; labels=torch.arange(len(ix),device=device)
                loss=(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))/2
                opt.zero_grad(); loss.backward(); opt.step()
    for ep in range(epochs):
        for ix in torch.randperm(len(tr)).split(64):
            loss=F.binary_cross_entropy_with_logits(net(X[ix]),Y[ix]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        B=torch.tensor(A[te].reshape(-1,*A.shape[2:]),dtype=torch.float32,device=device)
        return torch.cat([net(b).sigmoid().cpu() for b in B.split(1024)]).numpy().reshape(len(te),-1)

def run(kind,seed,q,a,device,epochs):
    n=30; g,c,y,f,k=generate(seed,n,q,a,.6,1.,30); N,T,_=f.shape
    # Four samples (15 s history), left padded by first available sample.
    H=np.stack([f[:,np.maximum(np.arange(T)-lag,0)] for lag in [3,2,1,0]],axis=2)
    C=np.broadcast_to(c[:,None,None,None],(N,T,4,1)); arrays=[C,H,np.concatenate([C,H],axis=-1)]
    p=np.zeros((N,T,3)); support=np.zeros(N,bool); alarms=[]
    for fold,(tr,te) in enumerate(GroupKFold(5).split(c,y,g)):
        for v in [0,1]:
            yy=y[tr][c[tr]==v]; support[te[c[te]==v]]=min(sum(yy==0),sum(yy==1))>=5
        for j,A in enumerate(arrays):
            p[te,:,j]=fit_predict(A,y,tr,te,k,kind,seed+fold,device,epochs)
            inner=np.zeros((len(tr),T))
            for it,iv in GroupKFold(3).split(c[tr],y[tr],g[tr]):
                inner[iv]=fit_predict(A,y,tr[it],tr[iv],k,kind,seed+fold,device,epochs)
            maxima=inner[:,3:k+1].max(1); neg=y[tr]==0; pos=~neg; exposure=sum(neg)*(k-2)*5/3600
            candidates=np.r_[np.inf,np.unique(maxima)[::-1]]
            nc=np.searchsorted(np.sort(maxima[neg]),candidates); pc=np.searchsorted(np.sort(maxima[pos]),candidates)
            for b in BUDGETS:
                feasible=np.flatnonzero(sum(neg)-nc<=b*exposure); threshold=candidates[feasible[np.argmin(pc[feasible])]]
                hit=p[te,3:k+1,j]>=threshold; anyhit=hit.any(1); positive=y[te]==1; first=hit.argmax(1)+3
                alarms.append(dict(arm=j,budget=b,detected=int(sum(anyhit&positive)),false=int(sum(anyhit&~positive)),events=int(sum(positive)),hours=sum(~positive)*(k-2)*5/3600,lead_sum=int(sum((120-first*5)[anyhit&positive]))))
    loss=(p[:,k]-y[:,None])**2; d=np.array([(loss[g==i,0]-loss[g==i,2]).mean() for i in range(n)])
    lo,hi=np.quantile(d[np.random.default_rng(seed+99999).integers(n,size=(2000,n))].mean(1),[.025,.975])
    row=dict(model=kind,seed=seed,q=q,a=a,delta=d.mean(),lo=lo,hi=hi,support=support.mean(),**{f'auc_{s}':roc_auc_score(y,p[:,k,j]) for j,s in enumerate(['c','x','cx'])})
    for m in [.001,.005,.01]: row[f'decision_{m}']='unsupported' if not support.all() else 'positive' if lo>m else 'below_margin' if hi<m else 'inconclusive'
    ar=pd.DataFrame(alarms).groupby(['arm','budget'],as_index=False).sum(); return row,ar.to_dict('records')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS); p.add_argument('--seeds',type=int,default=20); p.add_argument('--epochs',type=int,default=20); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--out',default='results'); p.add_argument('--limit-configs',type=int,default=12); args=p.parse_args()
    root=Path(args.out); root.mkdir(parents=True,exist_ok=True)
    for kind,(q,a),seed in itertools.product(args.models,list(itertools.product([0,.25,.5,.75,.9,1],[0,1]))[:args.limit_configs],range(10000,10000+args.seeds)):
        path=root/f'{kind}_{q}_{a}_{seed}_ep{args.epochs}.json'
        if path.exists(): continue
        row,ar=run(kind,seed,q,a,args.device,args.epochs); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps({'row':row,'alarms':ar})); os.replace(tmp,path); print(kind,q,a,seed,flush=True)
if __name__=='__main__': main()
