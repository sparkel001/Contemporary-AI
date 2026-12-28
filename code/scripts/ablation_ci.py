"""Reconstruct validation ablation intervals using the fixed string-sorted groups."""
from pathlib import Path as P
import os
os.chdir(P(__file__).resolve().parents[1]/'results')
import numpy as np,csv
def rows(f):return list(csv.DictReader(P(f).read_text().splitlines()))
ids=P('../data/processed/inner_val_guids.txt').read_text().splitlines()
group={r["guid"]:r["train_group"] for r in rows('../data/processed/groups.csv') if r['split']=='inner_val'}
names,idx=np.unique([group[g] for g in ids],return_inverse=True)
w=np.random.default_rng(2026).multinomial(453,[1/453]*453,size=5000)
w=np.vstack([np.ones(453),w])
labels=['positive','negative','neutral']
truth=rows('phase3_results/E8/seed17/predictions.csv')
y=np.array([labels.index(x['truth']) for x in truth])
def score(k):
 d=rows('phase5_results/internal/E10_1'+k+'/ensemble.csv')
 assert [r['guid'] for r in d]==ids
 z=np.array([labels.index(r['prediction']) for r in d])
 cm=(w @ np.bincount(9*idx+3*y+z,minlength=453*9).reshape(453,9)).reshape(-1,3,3)
 return (2*np.diagonal(cm,axis1=1,axis2=2)/np.maximum(1,cm.sum(1)+cm.sum(2))).mean(1)*100
out=[]
for k in ['_text','_image']:
 delta=score('')-score(k)
 out.append(str((k,delta[0],np.percentile(delta[1:],[2.5,97.5]))))
print('Validation ablation in points:', *out)
