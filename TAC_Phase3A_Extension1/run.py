import argparse,pickle
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from reference import SUBJECTS,FEATURES,FS,slope,runs
ACC=['acc_level','acc_slope','acc_slope_change','acc_cusum']
C=['decision_s','elapsed_transition_s']; E=FEATURES; A=ACC
ARMS={'clock':C[:1],'protocol':C,'eda':E,'acc':A,'clock_eda':C[:1]+E,'combined':C+E,'protocol_acc':C+A,'protocol_both':C+E+A}
def feat(x,t):
 r=x[t-30:t]; b=x[t-160:t-40]; cs=peak=0.
 for v in np.diff(r):cs=max(0.,cs+float(v));peak=max(peak,cs)
 return [np.median(r)-np.median(b),slope(r),slope(r)-slope(b),peak]
def extract(root,s,ref):
 with open(Path(root)/s/(s+'.pkl'),'rb') as f:o=pickle.load(f,encoding='latin1')
 e=np.asarray(o['signal']['chest']['EDA']).reshape(-1); a=np.asarray(o['signal']['chest']['ACC']); l=np.asarray(o['label']).reshape(-1)
 assert a.ndim==2 and a.shape[1]==3
 n=min(len(e),len(a),len(l))//FS
 e=e[:n*FS].reshape(n,FS).mean(1); a=np.linalg.norm(a[:n*FS],axis=1).reshape(n,FS).mean(1); l=l[:n*FS].reshape(n,FS); l=np.where((l==l[:,:1]).all(1),l[:,0],-1)
 onset=runs(l,2)[0][0]; assert (ref.onset_s==onset).all()
 for f in E: assert np.isfinite(ref[f]).all()
 vals=np.array([feat(e,int(t)) for t in ref.decision_s]); assert np.allclose(vals,ref[E],rtol=1e-8,atol=1e-10)
 ref=ref.copy(); ref[A]=[feat(a,int(t)) for t in ref.decision_s]
 rows=[]
 for t in range(160,n+1,5):
  # Full recording replay: no annotation-based history gating.
  lead=onset-t; rows.append([s,t,lead,*feat(e,t),*feat(a,t)])
 return ref,pd.DataFrame(rows,columns=['subject','decision_s','lead_s']+E+A)
def cohort(d):
 z=d.copy();z['y']=z.lead_s.between(30,59).astype(int);return z[(z.y==1)|(z.lead_s>=90)|(z.lead_s<=0)].copy()
def evaluate(d,arms,tag,rep=0):
 rows=[]; preds=[]
 d=d[np.isfinite(d[list(set(sum(arms.values(),[])))].to_numpy()).all(1)]
 for s in sorted(d.subject.unique()):
  tr=d[d.subject!=s];te=d[d.subject==s]; assert tr.y.nunique()==te.y.nunique()==2,(tag,s)
  for arm,cols in arms.items():
   m=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(tr[cols],tr.y); p=m.predict_proba(te[cols])[:,1]
   rows.append(dict(experiment=tag,rep=rep,subject=s,arm=arm,brier=np.mean((p-te.y)**2),auc=roc_auc_score(te.y,p),ap=average_precision_score(te.y,p),n=len(te),targets=int(te.y.sum())))
   preds.append(te[['subject','decision_s','y']].assign(experiment=tag,rep=rep,arm=arm,p=p))
 return pd.DataFrame(rows),pd.concat(preds)
def support(d):
 rows=[]
 for s in SUBJECTS:
  tr=d[d.subject!=s];te=d[(d.subject==s)&(d.y==1)]
  for r in te.itertuples():
   dc=abs(tr.decision_s-r.decision_s);dt=abs(tr.elapsed_transition_s-r.elapsed_transition_s)
   masks=[('original_bin',30,60,(tr.decision_s//60==r.decision_s//60)&(tr.elapsed_transition_s//30==r.elapsed_transition_s//30))]
   for c in [15,30,60,120,240]:
    masks.extend([('clock',0,c,dc<=c),('transition',c,0,dt<=c)])
    for t in [15,30,60,120,240]:masks.append(('joint',t,c,(dc<=c)&(dt<=t)))
   for mode,t,c,mask in masks:
    g=tr[mask];n=g.groupby('y').size();u=g.groupby('y').subject.nunique();rows.append([s,r.decision_s,mode,t,c,n.get(0,0),n.get(1,0),u.get(0,0),u.get(1,0)])
 return pd.DataFrame(rows,columns=['subject','decision_s','mode','transition_tol','clock_tol','n0','n1','subjects0','subjects1'])
def pseudo(d,rng):
 parts=[];events=[]
 for s,g in d.groupby('subject'):
  # Earlier pseudo-boundary with all six target decisions in one transition and at least 90s before actual onset.
  candidates=[]
  for _,h in g.groupby('transition_start_s'):
   times=set(h.decision_s)
   for t in times:
    if t<=h.onset_s.iloc[0]-90 and all(t-k in times for k in range(30,60,5)) and any(v<=t-90 for v in g.decision_s):candidates.append(t)
  if not candidates:raise ValueError(f'No pseudo-event for {s}')
  t=int(rng.choice(sorted(set(candidates))));z=g[g.decision_s<t].copy();z['lead_s']=t-z.decision_s;z=cohort(z);parts.append(z);events.append((s,t))
 return pd.concat(parts),events
def main():
 p=argparse.ArgumentParser();p.add_argument('--wesad-root',required=True);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 ref=pd.read_csv(Path(__file__).with_name('reference_ledger.csv'));parts=[];wide=[]
 for s in SUBJECTS:
  r,w=extract(a.wesad_root,s,ref[ref.subject==s]);parts.append(r);wide.append(w);print('Extracted',s,flush=True)
 d=pd.concat(parts);w=pd.concat(wide);d.to_csv(out/'augmented_ledger.csv',index=False);w.to_csv(out/'timeline.csv',index=False)
 pre=cohort(d[d.lead_s>0]);sup=support(pre);sup.to_csv(out/'support.csv',index=False)
 ss=[]
 for k,g in sup.groupby(['mode','transition_tol','clock_tol']):
  for m in [1,5,10]:
   for u in [1,2,3]:ss.append([*k,m,u,len(g),int(((g.n0>=m)&(g.n1>=m)&(g.subjects0>=u)&(g.subjects1>=u)).sum())])
 pd.DataFrame(ss,columns=['mode','transition_tol','clock_tol','min_windows','min_subjects','targets','supported']).to_csv(out/'support_summary.csv',index=False)
 metrics=[];preds=[];events=[]
 def run(z,arms,tag,rep=0):
  m,p=evaluate(z,arms,tag,rep);metrics.append(m);preds.append(p)
 run(pre,ARMS,'pre_onset');run(cohort(d),ARMS,'all_transitions');run(cohort(w),{k:v for k,v in ARMS.items() if 'elapsed_transition_s' not in v},'full_timeline')
 for i in range(2 if a.smoke else 30):
  z,ev=pseudo(d[d.lead_s>0],np.random.default_rng(2027+i));run(z,ARMS,'pseudo',i);events.extend([(i,s,t) for s,t in ev])
 pd.DataFrame(events,columns=['rep','subject','pseudo_onset']).to_csv(out/'pseudo_events.csv',index=False)
 m=pd.concat(metrics);m.to_csv(out/'metrics.csv',index=False);pd.concat(preds).to_csv(out/'predictions.csv',index=False)
 m.groupby(['experiment','rep','arm'])[['brier','auc','ap']].mean().to_csv(out/'summary.csv')
 q=m.pivot(index=['experiment','rep','subject'],columns='arm',values='brier');rows=[]
 for x,y in [('protocol','combined'),('protocol','protocol_acc'),('protocol_acc','protocol_both'),('clock','clock_eda')]:
  for k,g in q.groupby(level=[0,1]):
   v=(g[x]-g[y]).dropna().to_numpy()
   if len(v):
    b=np.random.default_rng(215).choice(v,(20000,len(v)),replace=True).mean(1);rows.append([*k,x,y,len(v),v.mean(),*np.quantile(b,[.025,.975])])
 pd.DataFrame(rows,columns=['experiment','rep','base','augmented','n','delta','lower','upper']).to_csv(out/'incremental.csv',index=False)
if __name__=='__main__':main()
