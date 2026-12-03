"""Reconstruct diagnostic panels from archived summaries; no model fitting."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path(__file__).resolve().parents[1]; O=R/'figures'; O.mkdir(exist_ok=True)
def read(m,f):return pd.read_csv(R/m/f)
def save(fig,n):fig.tight_layout();fig.savefig(O/(n+'.pdf'));plt.close(fig)
def synthetic():
 d=read('TAC_Phase2C_architecture_validation','results_full/summary.csv'); fig,ax=plt.subplots(figsize=(8,4));
 for m,g in d.groupby('model'):
  g=g.sort_values(['q','a']);ax.plot(range(len(g)),g.delta,marker='o',label=m)
 ax.set_xticks(range(len(g)),[f'{q:g}/{a:g}' for q,a in zip(g.q,g.a)],rotation=45);ax.set(xlabel='Protocol coupling / signal strength',ylabel='Mean Brier improvement');ax.axhline(0,color='gray');ax.legend(ncol=3);save(fig,'synthetic_architecture')
def support():
 d=read('TAC_Phase3A_Extension1','results_full/support_summary.csv');d=d[d['mode']=='joint'];d=d[d.clock_tol==d.transition_tol];fig,ax=plt.subplots();
 for (w,s),g in d.groupby(['min_windows','min_subjects']):
  g=g.sort_values('clock_tol');ax.plot(g.clock_tol,g.supported,marker='o',label=f'm={w}, k={s}')
 ax.set(xlabel='Joint tolerance (s)',ylabel='Supported targets');ax.legend(fontsize=7);save(fig,'wesad_common_support')
def wesad_cohort():
 d=read('TAC_Phase3A_Extension1','results_full/summary.csv');d=d[d.rep==0];p=d.pivot(index='experiment',columns='arm',values='auc');ax=p.plot.bar(figsize=(9,4));ax.set_ylabel('Participant mean AUROC');save(ax.figure,'wesad_cohort_comparison')
def replay():
 ds=[]
 for lag,folder in [(1,'results_full_lag1'),(2,'results_full_lag2_final')]:
  d=read('TAC_Phase3B_Extension3',folder+'/metrics.csv');d['scenario']=str(lag)+' / '+d.horizon.astype(str);ds.append(d)
 p=pd.concat(ds).pivot(index='scenario',columns='arm',values='auc');ax=p.plot.bar(figsize=(10,4));ax.set_ylabel('Pooled AUROC');save(ax.figure,'swell_replay_discrimination')
def incremental():
 d=read('TAC_Phase3A_Extension3','results_full/incremental.csv');d=d[(d.lo==30)&(d.hi==60)&(d.method=='platt')].copy();forest(d,'augmented','lower','upper','holm_p','wesad_incremental_utility')
def forest(d,label,lo,hi,p,n):
 fig,ax=plt.subplots(figsize=(8,max(3,len(d)*.28)));y=np.arange(len(d));ax.hlines(y,d[lo],d[hi],color='gray');ax.scatter(d.delta,y,c=np.where(d[p]<.05,'black','gray'));ax.set_yticks(y,d[label]);ax.axvline(0,color='gray',ls='--');ax.set_xlabel('Brier improvement');save(fig,n)
def alarms():
 d=read('TAC_Phase3A_Extension3','results_full/alarm_summary.csv');d=d[(d.lo==30)&(d.hi==60)&(d.method=='platt')];fig,ax=plt.subplots(figsize=(8,4));
 for m,g in d.groupby('arm'):ax.plot(g.far,g.detected/15,marker='o',label=m)
 ax.set(xlabel='Non-target alarms / opportunity hour',ylabel='Detected / 15 scheduled events');ax.legend(fontsize=6,ncol=2);save(fig,'wesad_alarm_utility')
def swell_alarm():
 ds=[]
 for lag,folder in [(1,'results_full_lag1'),(2,'results_full_lag2_final')]:
  d=read('TAC_Phase3B_Extension3',folder+'/alarm_summary.csv');d=d[d.budget==4].copy();d['scenario']=str(lag)+' / '+d.horizon.astype(str);ds.append(d)
 d=pd.concat(ds);p=d.pivot(index='scenario',columns='arm',values='detection_fraction');ax=p.plot.bar(figsize=(10,4));ax.set_ylabel('Overall event detection fraction');save(ax.figure,'swell_alarm_utility')
def swell_incremental():
 # Recompute paired participant Brier differences from archived replay predictions.
 from scipy.stats import wilcoxon
 from statsmodels.stats.multitest import multipletests
 rows=[];rng=np.random.default_rng(2026)
 for lag,folder in [(1,'results_full_lag1'),(2,'results_full_lag2_final')]:
  d=read('TAC_Phase3B_Extension3',folder+'/predictions.csv');d['loss']=(d.y-d.p)**2
  for h,g in d.groupby('horizon'):
   for arm in sorted(set(g.arm)-{'clock','prevalence'}):
    a=g[g.arm=='clock'];b=g[g.arm==arm];j=a.merge(b,on=['PP','C','decision','y'],validate='one_to_one',suffixes=('_a','_b'));v=(j.loss_a-j.loss_b).groupby(j.PP).mean().to_numpy();
    if not len(v):continue
    ci=np.quantile(rng.choice(v,(20000,len(v)),replace=True).mean(axis=1),[.025,.975]);rows.append(dict(label=f'{lag}/{h}: {arm}',delta=v.mean(),lo=ci[0],hi=ci[1],p=1 if np.allclose(v,0) else wilcoxon(v).pvalue))
 d=pd.DataFrame(rows);d['holm']=multipletests(d.p,method='holm')[1];d.to_csv(O/'swell_replay_diagnostic_statistics.csv',index=False);forest(d,'label','lo','hi','holm','swell_incremental_utility')
if __name__=='__main__':
 for f in [synthetic,support,wesad_cohort,replay,incremental,alarms,swell_alarm,swell_incremental]:
  try:f();print('OK',f.__name__)
  except FileNotFoundError as e:print('SKIP (controlled data absent)',f.__name__,e)
