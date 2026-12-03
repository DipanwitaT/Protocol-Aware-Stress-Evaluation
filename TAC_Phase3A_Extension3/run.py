import argparse,pickle
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import butter,sosfilt,find_peaks
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
import operational as op
FS=700
MOD={'ecg':['hr','rmssd'],'resp':['rate','amplitude'],'temp':['level','slope'],'emg':['rms','amplitude']}
def features(x,mod):
    if not np.isfinite(x).all(): return [np.nan,np.nan]
    if mod=='ecg':
        z=sosfilt(butter(2,[5,25],fs=FS,btype='bandpass',output='sos'),x)
        z=z if abs(z.max())>=abs(z.min()) else -z
        peaks,_=find_peaks(z,distance=int(.3*FS),prominence=max(3*np.median(abs(z-np.median(z))),1e-8))
        rr=np.diff(peaks)/FS; good=(rr>=.3)&(rr<=2)
        if good.sum()<10 or good.mean()<.8:return [np.nan,np.nan]
        pair=good[1:]&good[:-1]; dif=np.diff(rr)[pair]
        return [60/np.median(rr[good]),1000*np.sqrt(np.mean(dif**2)) if len(dif)>=5 else np.nan]
    if mod=='resp':
        z=sosfilt(butter(2,[.08,.7],fs=FS,btype='bandpass',output='sos'),x)
        peaks,_=find_peaks(z,distance=FS,prominence=max(np.std(z)*.4,1e-8)); rr=np.diff(peaks)/FS; rr=rr[(rr>=1.4)&(rr<=12)]
        return [60/np.median(rr) if len(rr)>=2 else np.nan,np.quantile(z,.95)-np.quantile(z,.05)]
    if mod=='temp':
        z=x.reshape(-1,FS).mean(1);return [np.median(z),np.polyfit(np.arange(len(z)),z,1)[0]]
    z=sosfilt(butter(2,[20,250],fs=FS,btype='bandpass',output='sos'),x)
    return [np.sqrt(np.mean(z*z)),np.mean(abs(z))]
def extract(root,d,out):
    parts=[]
    for s,g in d.groupby('subject'):
        cache=out/f'features_{s}.csv'
        if cache.exists():
            h=pd.read_csv(cache);assert h[['subject','decision_s']].equals(g[['subject','decision_s']].reset_index(drop=True));parts.append(h);continue
        with open(Path(root)/s/f'{s}.pkl','rb') as f:o=pickle.load(f,encoding='latin1')
        h=g.copy(); chest=o['signal']['chest']
        for mod,names in MOD.items():
            x=np.asarray(chest[{k.lower(): k for k in chest}[mod]]).reshape(-1);assert len(x)>=g.decision_s.max()*FS
            vals=[]
            for t in g.decision_s:
                r=np.array(features(x[(t-30)*FS:t*FS],mod));b=np.array(features(x[(t-160)*FS:(t-40)*FS],mod));vals.append(np.r_[r,r-b])
            h[[f'{mod}_{n}_{w}' for w in ['recent','delta'] for n in names]]=vals
        h.to_csv(cache.with_suffix('.tmp'),index=False);cache.with_suffix('.tmp').replace(cache);parts.append(h);print('Extracted',s,flush=True)
    return pd.concat(parts,ignore_index=True)
def fit(tr,te,cols):
    if not cols:return np.full(len(te),tr.y.mean())
    cols=[c for c in cols if tr[c].notna().any()]
    if not cols:return np.full(len(te),tr.y.mean())
    return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(tr[cols],tr.y).predict_proba(te[cols])[:,1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--wesad-root',required=True);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).parent;d=pd.read_csv(root/'timeline.csv');d=extract(a.wesad_root,d,out);d.to_csv(out/'multimodal_timeline.csv',index=False)
    cols={m:[f'{m}_{n}_{w}' for w in ['recent','delta'] for n in ns] for m,ns in MOD.items()};cols['eda']=op.E;allphys=sum(cols.values(),[]);base=op.C+op.A
    arms={'prevalence':[],'clock':op.C,'clock_acc':base,'eda':op.E,'multimodal':allphys,'clock_acc_multi':base+allphys};arms.update({m:c for m,c in cols.items()});arms.update({'clock_acc_'+m:base+c for m,c in cols.items()})
    d.groupby('subject')[allphys].agg(lambda x:x.isna().mean()).to_csv(out/'missing_fraction.csv')
    ann=pd.read_csv(root/'annotated.csv')[['subject','decision_s','elapsed_transition_s']];sup=pd.read_csv(root/'support.csv');sup=sup[(sup['mode']=='joint')&(sup.clock_tol==60)&(sup.transition_tol==60)];sup=sup[(sup.subjects0>=2)&(sup.subjects1>=2)&(sup.n0>=5)&(sup.n1>=5)]
    metrics=[];preds=[];alarms=[];events=[];matched=[]
    for lo,hi in ([(30,60)] if a.smoke else [(15,30),(30,60),(60,90)]):
        d['y']=d.lead_s.between(lo,hi-1).astype(int)
        for s in sorted(d.subject.unique()):
            tr=d[d.subject!=s].reset_index(drop=True);te=d[d.subject==s].reset_index(drop=True)
            for arm,c in arms.items():
                oof=np.empty(len(tr))
                for i,j in op.GroupKFold(3).split(tr,groups=tr.subject):oof[j]=fit(tr.iloc[i],tr.iloc[j],c)
                tp=fit(tr,te,c);v,t=op.calibrate(oof,tr.y,oof,tp)
                for method,vp,pp in [('raw',oof,tp),('platt',v,t)]:
                    key=dict(lo=lo,hi=hi,subject=s,arm=arm,method=method);y=te.y.to_numpy();metrics.append(dict(**key,brier=np.mean((pp-y)**2),auc=roc_auc_score(y,pp),ap=average_precision_score(y,pp)));preds.append(te[['decision_s','lead_s','y']].assign(**key,p=pp))
                    for budget,(th,vd,vbad) in op.threshold_select(tr,vp,lo,hi,[.5,1,2,4]).items():
                        ev=op.replay(te,pp,th,lo,hi);det=sum(k=='target' for _,_,k in ev);bad=len(ev)-det;hours=op.exposure(te);alarms.append(dict(**key,budget=budget,threshold=th,validation_bad=vbad,validation_hours=op.exposure(tr),detected=det,bad=bad,total=len(ev),hours=hours,far=bad/hours,lead=next((l for _,l,k in ev if k=='target'),np.nan)));events.extend(dict(**key,budget=budget,decision_s=t,lead_s=l,category=k) for t,l,k in ev)
            # Exploratory supported-target comparison with local held-out controls; not causal matching.
            if (lo,hi)==(30,60):
                z=te.merge(ann,on=['subject','decision_s']);z=z[z.lead_s>0];targets=z.merge(sup[sup.subject==s][['subject','decision_s']],on=['subject','decision_s']);controls=z[z.lead_s>=90];train=tr.merge(ann,on=['subject','decision_s']);train=train[(train.y==1)|(train.lead_s>=90)]
                for r in targets.itertuples():
                    h=controls[(abs(controls.decision_s-r.decision_s)<=60)&(abs(controls.elapsed_transition_s-r.elapsed_transition_s)<=60)]
                    if h.empty:continue
                    q=pd.concat([z[z.decision_s==r.decision_s],h]);c=base+['elapsed_transition_s'];p0=fit(train,q,c);p1=fit(train,q,c+allphys);matched.append(dict(subject=s,decision_s=r.decision_s,controls=len(h),delta=np.mean((p0-q.y)**2-(p1-q.y)**2)))
            print('Completed',lo,hi,s,flush=True)
    m=pd.DataFrame(metrics);m.to_csv(out/'metrics.csv',index=False);pd.concat(preds).to_csv(out/'predictions.csv.gz',index=False);al=pd.DataFrame(alarms);al.to_csv(out/'alarms.csv',index=False);pd.DataFrame(events,columns=['lo','hi','subject','arm','method','budget','decision_s','lead_s','category']).to_csv(out/'alarm_events.csv',index=False);pd.DataFrame(matched,columns=['subject','decision_s','controls','delta']).to_csv(out/'matched.csv',index=False)
    keys=['lo','hi','method'];m.groupby(keys+['arm'])[['brier','auc','ap']].mean().to_csv(out/'summary.csv');g=al.groupby(keys+['arm','budget']).agg(detected=('detected','sum'),bad=('bad','sum'),hours=('hours','sum'),mean_lead=('lead','mean')).reset_index();g['far']=g.bad/g.hours;g.to_csv(out/'alarm_summary.csv',index=False)
    rows=[];influence=[]
    for k,h in m.pivot(index=keys+['subject'],columns='arm',values='brier').groupby(level=keys):
        for aug in ['clock_acc_'+x for x in cols]+['clock_acc_multi']:
            v=h.clock_acc-h[aug];b=np.random.default_rng(215).choice(v.to_numpy(),(20000,len(v)),replace=True).mean(1);pv=wilcoxon(v).pvalue if np.any(v!=0) else 1.;rows.append([*k,aug,v.mean(),*np.quantile(b,[.025,.975]),pv]);influence.extend([*k,aug,s[-1],v.drop(s).mean()] for s in v.index)
    r=pd.DataFrame(rows,columns=keys+['augmented','delta','lower','upper','p']);order=np.argsort(r.p.to_numpy());adj=np.empty(len(r));adj[order]=np.minimum(1,np.maximum.accumulate(r.p.to_numpy()[order]*(len(r)-np.arange(len(r)))));r['holm_p']=adj;r.to_csv(out/'incremental.csv',index=False);pd.DataFrame(influence,columns=keys+['augmented','excluded_subject','delta']).to_csv(out/'influence.csv',index=False)
if __name__=='__main__':main()
