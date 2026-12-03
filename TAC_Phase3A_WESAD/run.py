import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from reference import SUBJECTS,FEATURES,ledger

def fit(d,cols):
 return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(d[cols],d.y)
def pred(m,d,cols):return m.predict_proba(d[cols])[:,1]
def replay(d,th,lo,hi,ex):
 events=[]
 for (s,r),g in d.groupby(['subject','transition_start_s']):
  last=-np.inf
  for z in g.sort_values('decision_s').itertuples():
   if z.p>th and z.decision_s-last>=60:
    last=z.decision_s;events.append((s,z.decision_s,z.lead_s))
 e=pd.DataFrame(events,columns=['subject','decision_s','lead_s']);return e

def main():
 p=argparse.ArgumentParser();p.add_argument('--wesad-root',default='/home/u64721/datasets/WESAD/WESAD');p.add_argument('--out',default='results');p.add_argument('--reference-only',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();o=Path(a.out);o.mkdir(parents=True,exist_ok=True)
 a.recent_s=30;a.reference_s=120;a.guard_s=10;a.step_s=5;a.lead_min_s=30;a.lead_max_s=60
 ref=pd.read_csv(Path(__file__).with_name('reference_ledger.csv'))
 d=ref.copy() if a.reference_only else pd.concat([ledger(a.wesad_root,s,a) for s in SUBJECTS],ignore_index=True)
 assert not d.duplicated(['subject','decision_s']).any();assert set(d.subject)==set(SUBJECTS);assert (d.history_stress_s==0).all();assert (d.history_label0_s==160).all()
 d.to_csv(o/'decision_ledger.csv',index=False)
 if not a.reference_only:
  x=d.merge(ref,on=['subject','decision_s'],suffixes=('_new','_ref'));assert len(x)==len(d)==len(ref);assert all(np.allclose(x[f+'_new'],x[f+'_ref']) for f in FEATURES+['lead_s','elapsed_transition_s'])
 arms={'clock':['decision_s'],'protocol':['decision_s','elapsed_transition_s'],'eda':FEATURES,'combined':['decision_s','elapsed_transition_s']+FEATURES}
 predictions=[];alarms=[];events=[];support=[];metrics=[]
 for lo,hi,ex in ([(30,60,90)] if a.smoke else [(30,60,90),(15,30,90),(60,90,120),(30,60,120)]):
  z=d[d.lead_s>0].copy();z['y']=z.lead_s.between(lo,hi-1).astype(int);z['eligible']=(z.y==1)|(z.lead_s>=ex);z['bin']=z.elapsed_transition_s//30;z['clockbin']=z.decision_s//60
  for s in SUBJECTS:
   tr=z[z.subject!=s];te=z[z.subject==s];train=tr[tr.eligible];test=te[te.eligible]
   for r in test[test.y==1].itertuples():
    g=train[(train.bin==r.bin)&(train.clockbin==r.clockbin)];n=g.groupby('y').size();u=g.groupby('y').subject.nunique();support.append(dict(lo=lo,hi=hi,ex=ex,subject=s,decision_s=r.decision_s,n0=n.get(0,0),n1=n.get(1,0),subjects0=u.get(0,0),subjects1=u.get(1,0)))
   for arm,cols in arms.items():
    m=fit(train,cols);raw=te.copy();raw['p']=pred(m,te,cols)
    # Fixed model: reserve four participants for calibration and four for threshold selection.
    ids=np.array(sorted(train.subject.unique()));ids=np.random.default_rng(2026+SUBJECTS.index(s)).permutation(ids);f=train[train.subject.isin(ids[8:])];c=train[train.subject.isin(ids[:4])];v=tr[tr.subject.isin(ids[4:8])].copy()
    fm=fit(f,cols);v['p']=pred(fm,v,cols);fixed=te.copy();fixed['p']=pred(fm,te,cols)
    logit=lambda x:np.log(np.clip(x,1e-6,1-1e-6)/(1-np.clip(x,1e-6,1-1e-6)))
    cal=LogisticRegression(C=1).fit(logit(pred(fm,c,cols)).reshape(-1,1),c.y);cp=fixed.copy();cp['p']=cal.predict_proba(logit(fixed.p.to_numpy()).reshape(-1,1))[:,1]
    for method,g in [('raw',raw),('fixed_raw',fixed),('fixed_platt',cp)]:
     h=g[g.eligible];predictions.append(g.assign(arm=arm,method=method,lo=lo,hi=hi,ex=ex));metrics.append(dict(subject=s,arm=arm,method=method,lo=lo,hi=hi,ex=ex,brier=np.mean((h.p-h.y)**2),auc=roc_auc_score(h.y,h.p) if h.y.nunique()==2 else np.nan,ap=average_precision_score(h.y,h.p) if h.y.nunique()==2 else np.nan))
    hours=(v.lead_s>=ex).sum()*5/3600
    candidates=np.r_[np.inf,np.quantile(v.p,np.linspace(0,1,101))];grid=[]
    for th in candidates:
     ev=replay(v,th,lo,hi,ex);grid.append((th,ev[ev.lead_s.between(lo,hi-1)].subject.nunique(),sum(ev.lead_s>=ex)))
    for b in [.5,1,2,4]:
     th,_,_=max((r for r in grid if r[2]<=b*hours),key=lambda r:(r[1],-r[2],r[0]));ev=replay(fixed,th,lo,hi,ex);hit=ev[ev.lead_s.between(lo,hi-1)];alarms.append(dict(subject=s,arm=arm,lo=lo,hi=hi,ex=ex,budget=b,threshold=th,detected=int(len(hit)>0),eligible_event=int(test.y.sum()>0),false=sum(ev.lead_s>=ex),hours=sum(te.lead_s>=ex)*5/3600,lead=hit.lead_s.max() if len(hit) else np.nan));events.append(ev.assign(arm=arm,lo=lo,hi=hi,ex=ex,budget=b))
 pd.concat(predictions).to_csv(o/'all_predictions.csv',index=False);pd.DataFrame(metrics).to_csv(o/'participant_metrics.csv',index=False);pd.DataFrame(support).to_csv(o/'protocol_support.csv',index=False);pd.DataFrame(alarms).to_csv(o/'alarm_summary.csv',index=False);pd.concat(events).to_csv(o/'alarm_events.csv',index=False)
 m=pd.DataFrame(metrics).pivot(index=['lo','hi','ex','method','subject'],columns='arm',values='brier').reset_index();m['delta']=m.protocol-m.combined;m.to_csv(o/'participant_delta.csv',index=False);rows=[]
 for key,g in m.groupby(['lo','hi','ex','method']):
  x=g.delta.to_numpy();r=np.random.default_rng(215).choice(x,(20000,len(x)),replace=True).mean(1);l,h=np.quantile(r,[.025,.975]);rows.append(dict(zip(['lo','hi','ex','method'],key),delta=x.mean(),lower=l,upper=h))
 pd.DataFrame(rows).to_csv(o/'incremental_brier.csv',index=False)
if __name__=='__main__':main()
