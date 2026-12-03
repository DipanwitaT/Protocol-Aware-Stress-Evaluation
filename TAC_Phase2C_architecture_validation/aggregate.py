import argparse,json
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--expected',type=int,default=1440);a=p.parse_args();root=Path(a.out); rows=[]; alarms=[]
for f in sorted(root.glob('*.json')):
 d=json.loads(f.read_text());r=d['row'];rows.append(r);alarms.extend([{**{k:r[k] for k in ['model','seed','q','a']},**v} for v in d['alarms']])
r=pd.DataFrame(rows);b=pd.DataFrame(alarms);key=['model','seed','q','a'];assert len(r)==a.expected,(len(r),a.expected);assert not r.duplicated(key).any();assert len(b)==12*len(r);assert not b.duplicated(key+['arm','budget']).any();r.to_csv(root/'replicates.csv',index=False);b.to_csv(root/'alarms.csv',index=False);r.groupby(['model','q','a']).agg(delta=('delta','mean'),auc_c=('auc_c','mean'),auc_x=('auc_x','mean'),auc_cx=('auc_cx','mean'),positive=('decision_0.005',lambda x:(x=='positive').mean()),unsupported=('decision_0.005',lambda x:(x=='unsupported').mean())).to_csv(root/'summary.csv');print('Verified',len(r),'records')
