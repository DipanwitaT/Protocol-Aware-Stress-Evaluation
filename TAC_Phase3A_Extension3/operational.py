import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score
E=['eda_level_change','eda_slope_30s','eda_slope_change','eda_cusum']; A=['acc_level','acc_slope','acc_slope_change','acc_cusum']; C=['decision_s']
ARMS={'prevalence':[], 'clock':C,'eda':E,'acc':A,'clock_eda':C+E,'clock_acc':C+A,'eda_acc':E+A,'clock_both':C+E+A}
def fit(tr,te,cols):
 if not cols:return np.full(len(te),tr.y.mean())
 return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(tr[cols],tr.y).predict_proba(te[cols])[:,1]
def logit(p):
 p=np.clip(p,1e-8,1-1e-8);return np.log(p/(1-p)).reshape(-1,1)
def calibrate(p,y,*others):
 m=LogisticRegression(C=1e3,max_iter=1000).fit(logit(p),y);return [m.predict_proba(logit(x))[:,1] for x in others]
def replay(g,p,threshold,lo,hi):
 t=g.decision_s.to_numpy(); lead=g.lead_s.to_numpy(); last=-np.inf; detected=False; events=[]
 for i in np.flatnonzero(p>=threshold):
  if t[i]-last<60:continue
  last=t[i]; l=lead[i]
  if lo<=l<hi:kind='duplicate' if detected else 'target';detected=True
  elif l>=hi:kind='early'
  elif l>0:kind='late'
  else:kind='post'
  events.append((int(t[i]),int(l),kind))
 return events

def exposure(g):return len(g)*5/3600

def threshold_select(g,p,lo,hi,budgets):
 # Candidate grid includes no-alarm and observed score quantiles; not exhaustive.
 candidates=np.unique(np.r_[np.inf,np.quantile(p,np.linspace(0,1,101)),np.nextafter(p.min(),-np.inf)])
 groups=[(h,p[idx]) for _,idx in g.groupby('subject',sort=False).indices.items() for h in [g.iloc[idx]]]; hours=exposure(g); scores=[]
 for th in candidates:
  ev=[replay(h,q,th,lo,hi) for h,q in groups];det=sum(any(k=='target' for _,_,k in e) for e in ev);bad=sum(sum(k!='target' for _,_,k in e) for e in ev);scores.append((th,det,bad))
 return {b:max((x for x in scores if x[2]<=b*hours+1e-12),key=lambda x:(x[1],-x[2],x[0])) for b in budgets}
def main():
 p=argparse.ArgumentParser();p.add_argument('--timeline',default=str(Path(__file__).with_name('timeline.csv')));p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 d=pd.read_csv(a.timeline).sort_values(['subject','decision_s']).reset_index(drop=True);assert not d.duplicated(['subject','decision_s']).any();assert np.isfinite(d[C+E+A+['lead_s']]).all().all();subjects=sorted(d.subject.unique());assert len(subjects)==15
 for s,g in d.groupby('subject'):
  assert (g.decision_s.diff().dropna()==5).all();assert (g.decision_s+g.lead_s).nunique()==1
 metrics=[];alarms=[];events=[];preds=[];bins=[];splits=[];budgets=[.5,1,2,4]
 for lo,hi in ([(30,60)] if a.smoke else [(15,30),(30,60),(60,90)]):
  d['y']=((d.lead_s>=lo)&(d.lead_s<hi)).astype(int)
  for s in subjects:
   tr=d[d.subject!=s].reset_index(drop=True);te=d[d.subject==s].reset_index(drop=True);assert te.y.sum()>0
   for rep in range(1 if a.smoke else 5):
    ids=np.random.default_rng(2027+rep).permutation(sorted(tr.subject.unique()));f=tr[tr.subject.isin(ids[:6])];cal=tr[tr.subject.isin(ids[6:10])];val=tr[tr.subject.isin(ids[10:])].reset_index(drop=True)
    splits.append([lo,hi,s,rep,','.join(ids[:6]),','.join(ids[6:10]),','.join(ids[10:])])
    for arm,cols in ARMS.items():
     strategies=[]
     if rep==0:
      oof=np.empty(len(tr))
      for i,j in GroupKFold(3).split(tr,groups=tr.subject):oof[j]=fit(tr.iloc[i],tr.iloc[j],cols)
      test=fit(tr,te,cols);strategies.append(('transfer_raw',tr,oof,test));v,t=calibrate(oof,tr.y,oof,test);strategies.append(('transfer_platt',tr,v,t))
     q=fit(f,cal,cols);v=fit(f,val,cols);t=fit(f,te,cols);strategies.append(('fixed_raw',val,v,t));v,t=calibrate(q,cal.y,v,t);strategies.append(('fixed_platt',val,v,t))
     for method,vg,vp,tp in strategies:
      key=dict(lo=lo,hi=hi,subject=s,rep=rep,arm=arm,method=method);y=te.y.to_numpy();bs=np.mean((tp-y)**2);z=logit(tp); slope=intercept=np.nan
      if np.ptp(z)>1e-10:
       cm=LogisticRegression(C=1e6,max_iter=1000).fit(z,y);slope=cm.coef_[0,0];intercept=cm.intercept_[0]
      metrics.append(dict(**key,brier=bs,auc=roc_auc_score(y,tp),ap=average_precision_score(y,tp),prevalence=y.mean(),cal_slope=slope,cal_intercept=intercept))
      preds.append(te[['decision_s','lead_s','y']].assign(**key,p=tp))
      rel=res=0.;unc=y.mean()*(1-y.mean())
      for b in np.unique(np.minimum((tp*10).astype(int),9)):
       mask=np.minimum((tp*10).astype(int),9)==b;n=mask.sum();mp=tp[mask].mean();my=y[mask].mean();rel+=n/len(y)*(mp-my)**2;res+=n/len(y)*(my-y.mean())**2;bins.append(dict(**key,bin=int(b),n=n,mean_p=mp,event_rate=my))
      metrics[-1].update(reliability=rel,resolution=res,uncertainty=unc,decomposition_residual=bs-(rel-res+unc))
      for budget,(th,vd,vbad) in threshold_select(vg,vp,lo,hi,budgets).items():
       ev=replay(te,tp,th,lo,hi);counts={k:sum(e[2]==k for e in ev) for k in ['target','duplicate','early','late','post']};bad=len(ev)-counts['target'];hours=exposure(te);alarms.append(dict(**key,budget=budget,threshold=th,validation_detected=vd,validation_bad=vbad,validation_hours=exposure(vg),hours=hours,detected=int(counts['target']>0),bad=bad,total=len(ev),far=bad/hours,violation=int(bad/hours>budget),lead=next((l for _,l,k in ev if k=='target'),np.nan),**counts));events.extend(dict(**key,budget=budget,decision_s=t,lead_s=l,category=k) for t,l,k in ev)
   print('Completed',lo,hi,s,flush=True)
 m=pd.DataFrame(metrics);al=pd.DataFrame(alarms);m.to_csv(out/'metrics.csv',index=False);al.to_csv(out/'alarms.csv',index=False);pd.DataFrame(events,columns=['lo','hi','subject','rep','arm','method','budget','decision_s','lead_s','category']).to_csv(out/'alarm_events.csv',index=False);pd.concat(preds).to_csv(out/'predictions.csv.gz',index=False);pd.DataFrame(bins).to_csv(out/'calibration_bins.csv',index=False);pd.DataFrame(splits,columns=['lo','hi','subject','rep','fit','cal','threshold']).to_csv(out/'splits.csv',index=False)
 keys=['lo','hi','rep','method'];m.groupby(keys+['arm'])[['brier','auc','ap','prevalence','reliability','resolution','uncertainty','decomposition_residual']].mean().to_csv(out/'summary.csv');g=al.groupby(keys+['arm','budget']).agg(detected=('detected','sum'),events=('subject','size'),bad=('bad','sum'),hours=('hours','sum'),total=('total','sum'),violations=('violation','sum'),mean_lead=('lead','mean')).reset_index();g['sensitivity']=g.detected/g.events;g['far']=g.bad/g.hours;g.to_csv(out/'alarm_summary.csv',index=False)
 rows=[];q=m.pivot(index=keys+['subject'],columns='arm',values='brier')
 for k,h in q.groupby(level=keys):
  for base,aug in [('prevalence',x) for x in ARMS if x!='prevalence']+[('clock','clock_eda'),('clock_acc','clock_both'),('clock','clock_both')]:
   v=(h[base]-h[aug]).to_numpy();b=np.random.default_rng(215).choice(v,(20000,len(v)),replace=True).mean(1);rows.append([*k,base,aug,v.mean(),*np.quantile(b,[.025,.975])])
 pd.DataFrame(rows,columns=keys+['base','augmented','delta','lower','upper']).to_csv(out/'incremental.csv',index=False)
if __name__=='__main__':main()
