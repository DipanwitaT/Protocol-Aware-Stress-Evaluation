import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score
P=argparse.ArgumentParser(); P.add_argument('--out',default='results_audit'); P.add_argument('--root',default=str(Path(__file__).parent)); P.add_argument('--scenario',choices=['audit','lag1','lag2','verified'],default='audit'); P.add_argument('--evidence'); P.add_argument('--smoke',action='store_true'); a=P.parse_args(); root=Path(a.root); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
mods=['HR','RMSSD','SCL']; keys=['PP','C','timestamp']
def load(path,sep=','):
 d=pd.read_csv(path,sep=sep,dtype=str); d=d[d.PP.str.fullmatch(r'PP\d+',na=False)].copy(); d.C=pd.to_numeric(d.C,errors='raise').astype(int); d.timestamp=pd.to_datetime(d.timestamp,format='%Y%m%dT%H%M%S%f',errors='raise'); d[mods]=d[mods].apply(pd.to_numeric,errors='coerce').replace(999,np.nan); return d
src=next(root.rglob('*SCL complete).txt')); ann=next(root.rglob('*timestamp-corrected).csv')); x=load(ann); s=load(src,'\t'); assert not x.duplicated(keys).any(); x=x.sort_values(keys); sgroups={k:g for k,g in s.groupby(keys)}
match=[]
for _,r in x.iterrows():
 g=sgroups.get(tuple(r[k] for k in keys)); n=0 if g is None else int(np.isclose(g[mods].to_numpy(float),r[mods].to_numpy(float),rtol=1e-6,atol=1e-6,equal_nan=True).all(axis=1).sum()); match.append(n)
x['source_matches']=match; x.to_csv(out/'alignment.csv',index=False)
e=pd.read_csv(root/'swell_rest_to_task_transitions.csv',parse_dates=['start','end','next_start']); assert not e.duplicated(['PP','C']).any(); events=[]; gaps=[]
for (pp,c),g in x.groupby(['PP','C']):
 r=e[(e.PP==pp)&(e.C==c)].iloc[0]; task=g[g.Condition.isin(['N','T','I'])]; first=task.timestamp.min(); events.append(dict(PP=pp,C=c,event=first,target=task.iloc[0].Condition,annotation_match=bool(first==r.next_start and task.iloc[0].Condition==r.next_condition),rest_end=r.end)); dt=g.timestamp.diff().dt.total_seconds()/60; gaps.append(dict(PP=pp,C=c,rows=len(g),gap_count=int((dt>1).sum()),missing_minutes=int((dt-1).clip(lower=0).sum()),span_minutes=(g.timestamp.max()-g.timestamp.min()).total_seconds()/60))
ev=pd.DataFrame(events); ev.to_csv(out/'events.csv',index=False); pd.DataFrame(gaps).to_csv(out/'gaps.csv',index=False)
status=dict(rows=len(x),source_rows=len(s),unique_matches=int((x.source_matches==1).sum()),events=len(ev),annotation_matches=int(ev.annotation_match.sum()),aggregation_verified=False,continuous_exposure_verified=False,stress_onset_verified=False,scenario=a.scenario,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [src,ann,root/'swell_rest_to_task_transitions.csv']})
lag=1 if a.scenario=='lag1' else 2
if a.scenario=='verified':
 if not a.evidence: raise SystemExit('Verified mode requires evidence JSON')
 evidence=json.loads(Path(a.evidence).read_text()); required=['aggregation_interval','availability_bound','monitoring_coverage','causal_preprocessing','event_definition','reviewer']; assert all(isinstance(evidence.get(k),str) and evidence[k].strip() for k in required); lag=int(evidence['lag_minutes']); assert lag>=0; status['external_evidence']=evidence; status['aggregation_verified']='user_attested_not_independently_verified'
status['timeline_assumed_lag_minutes']=lag
status['operational_claim']='BLOCKED: no independent continuous monitoring or stress-onset evidence; scenario replay only'
(out/'feasibility.json').write_text(json.dumps(status,indent=2)); print(json.dumps(status,indent=2),flush=True)
# Decisions only at observed, uniquely matched source timestamps plus assumed availability lag.
# No retrospective rest gating, no future condition or duration features.
rows=[]
for (pp,c),g in x.groupby(['PP','C']):
 g=g.sort_values('timestamp'); event=ev[(ev.PP==pp)&(ev.C==c)].iloc[0].event; start=g.timestamp.min(); valid=g[g.source_matches==1].copy(); valid['available']=valid.timestamp+pd.Timedelta(minutes=lag)
 for _,r in valid.iterrows():
  t=r.available; hist=valid[(valid.available<=t)&(valid.available>t-pd.Timedelta(minutes=3))]; d=dict(PP=pp,C=c,decision=t,elapsed=(t-start).total_seconds()/60,lead=(event-t).total_seconds()/60,exposure_min=1)
  for m in mods:
   v=hist[m].dropna(); d[m+'_count']=len(v); d[m+'_mean']=v.mean(); d[m+'_change']=v.iloc[-1]-v.iloc[0] if len(v)>=2 else np.nan
  rows.append(d)
t=pd.DataFrame(rows); t.to_csv(out/'timeline.csv',index=False)
if a.scenario=='audit': print('AUDIT COMPLETE; alarm evaluation blocked by unverified semantics. Use lag1/lag2 for explicitly hypothetical replay.'); raise SystemExit(0)
# Replay across all observed opportunities, including task periods. Block boundaries reset alarms.
# Target: 1 <= lead <= horizon minutes. No gap exposure or inferred continuous time.
arms={'prevalence':[], 'clock':['elapsed','C'],'missing':[m+'_count' for m in mods],'hr':['HR_mean','HR_change'],'multi':[m+'_'+f for m in mods for f in ['mean','change']]}; arms['clock_hr']=arms['clock']+arms['hr']; arms['clock_multi']=arms['clock']+arms['multi']
def fit(train,test,cols):
 y=train.y.to_numpy(); cols=[c for c in cols if train[c].notna().any()];
 if not cols or len(np.unique(y))<2: return np.full(len(test),y.mean())
 imp=SimpleImputer(strategy='median'); z=imp.fit_transform(train[cols]); w=imp.transform(test[cols]); sc=StandardScaler(); z=sc.fit_transform(z); w=sc.transform(w); return LogisticRegression(max_iter=1000).fit(z,y).predict_proba(w)[:,1]
def replay(d,p,threshold):
 detected=bad=0; alarms=[]
 for (pp,c),g in d.assign(p=p).groupby(['PP','C']):
  last=None; hit=False
  for r in g.sort_values('decision').itertuples():
   if r.p<threshold or (last is not None and (r.decision-last).total_seconds()<120): continue
   last=r.decision; good=bool(r.y and not hit); hit|=good; detected+=int(good); bad+=int(not good); alarms.append(dict(PP=pp,C=c,decision=r.decision,lead=r.lead,good=good))
 return detected,bad,alarms
pred=[]; results=[]; alarmrows=[]; horizons=[2] if a.smoke else [1,2,3]; budgets=[1] if a.smoke else [.5,1,2,4]
for h in horizons:
 d=t.merge(ev[['PP','C','annotation_match']],on=['PP','C']); d=d[d.annotation_match].copy(); d['y']=d.lead.between(1,h).astype(int)
 positive_pp = d.loc[d.y == 1, 'PP'].nunique()
 negative_pp = d.loc[d.y == 0, 'PP'].nunique()
 if positive_pp < 2 or negative_pp < 2:
     print('HORIZON_NOT_ESTIMABLE',
           'horizon=', h,
           'positive_samples=', int(d.y.sum()),
           'positive_participants=', positive_pp,
           'negative_participants=', negative_pp,
           flush=True)
     continue
 for pp in sorted(d.PP.unique()):
  tr=d[d.PP!=pp].reset_index(drop=True); te=d[d.PP==pp].reset_index(drop=True)
  for arm,cols in arms.items():
   oof=np.empty(len(tr));
   for i,j in GroupKFold(3).split(tr,groups=tr.PP): oof[j]=fit(tr.iloc[i],tr.iloc[j],cols)
   raw=fit(tr,te,cols); logit=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))).reshape(-1,1)
   if tr.y.nunique() >= 2:
       cal = LogisticRegression(C=1000, max_iter=1000).fit(logit(oof), tr.y)
       cp = cal.predict_proba(logit(oof))[:, 1]
       tp = cal.predict_proba(logit(raw))[:, 1]
   else:
       print('CALIBRATION_SKIPPED_SINGLE_CLASS',
             tr.y.value_counts().to_dict(), flush=True)
       cp = oof.copy()
       tp = raw.copy()
   pred.extend(te.assign(horizon=h,arm=arm,p=tp,raw=raw,calibration_status=('platt' if tr.y.nunique() >= 2 else 'single_class_uncalibrated')).to_dict('records'))
   for b in budgets:
    candidates=(np.r_[np.inf,np.unique(np.quantile(cp,np.linspace(0,1,21)))] if tr.y.nunique() >= 2 else np.array([np.inf])); best=(-1,0,0); threshold=np.inf
    for th in candidates:
     hit,bad,_=replay(tr,cp,th)
     if bad<=b*len(tr)/60 and (hit,-bad,th)>best: best=(hit,-bad,th); threshold=th
    hit,bad,al=replay(te,tp,threshold); results.append(dict(PP=pp,horizon=h,arm=arm,budget=b,threshold=threshold,detected=hit,events=te.C.nunique(),bad=bad,opportunity_hours=len(te)/60)); alarmrows.extend(dict(r,horizon=h,arm=arm,budget=b) for r in al)
  print('DONE',h,pp,flush=True)
pd.DataFrame(pred).to_csv(out/'predictions.csv',index=False); r=pd.DataFrame(results); r.to_csv(out/'alarms.csv',index=False); pd.DataFrame(alarmrows,columns=['PP','C','decision','lead','good','horizon','arm','budget']).to_csv(out/'alarm_events.csv',index=False); z=r.groupby(['horizon','arm','budget'])[['detected','events','bad','opportunity_hours']].sum().reset_index(); z['detection_fraction']=z.detected/z.events; z['bad_per_opportunity_hour']=z.bad/z.opportunity_hours; z.to_csv(out/'alarm_summary.csv',index=False)
m=[]
for (h,arm),g in pd.DataFrame(pred).groupby(['horizon','arm']):
    valid = g.y.nunique() >= 2
    m.append(dict(
        horizon=h,
        arm=arm,
        auc=roc_auc_score(g.y,g.p) if valid else np.nan,
        ap=average_precision_score(g.y,g.p) if valid else np.nan,
        brier=np.mean((g.y-g.p)**2),
        n_samples=len(g),
        n_positive=int((g.y==1).sum()),
        n_negative=int((g.y==0).sum()),
        n_uncalibrated=int((g.calibration_status!='platt').sum()),
        discrimination_estimable=bool(valid)
    ))
pd.DataFrame(m).to_csv(out/'metrics.csv',index=False); print('SCENARIO REPLAY COMPLETE',flush=True)
