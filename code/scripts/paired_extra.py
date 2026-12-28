"""Offline paired analysis of the registered intervention and the separate neutral cost contrast."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data/processed'
R=ROOT/'results'
B=R/'brightness_results'
def read(p):
    with p.open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))
def compute():
    ids=(D/'inner_val_guids.txt').read_text().splitlines()
    group={r['guid']:r['train_group'] for r in read(D/'groups.csv') if r['split']=='inner_val'}
    names,idx=np.unique([group[g] for g in ids],return_inverse=True)
    assert len(names)==453 and len(ids)==479
    w=np.random.default_rng(2026).multinomial(453,[1/453]*453,size=5000)
    w=np.vstack([np.ones(453),w])
    labels=['positive','negative','neutral']
    def score(rows):
        assert [r['guid'] for r in rows]==ids
        y=np.array([labels.index(r['truth']) for r in rows])
        pred=np.array([[float(r[k]) for k in labels] for r in rows]).argmax(1)
        assert all(r['prediction']==labels[i] for i,r in zip(pred,rows))
        cm=(w @ np.bincount(9*idx+3*y+pred,minlength=453*9).reshape(453,9)).reshape(-1,3,3)
        tp=np.diagonal(cm,axis1=1,axis2=2)
        p=tp/np.maximum(1,cm.sum(1))
        r=tp/np.maximum(1,cm.sum(2))
        f=2*tp/np.maximum(1,cm.sum(1)+cm.sum(2))
        return np.column_stack([tp.sum(1)/cm.sum((1,2)),f.mean(1),p[:,2],r[:,2],f[:,2]])*100
    values=[]
    for s in (17,73,101):
        pair=[read(path/f'seed{s}/predictions.csv') for path in [R/'phase4_2_results/E10_1',B/'bright']]
        assert all(a['truth']==b['truth'] for a,b in zip(*pair))
        values.append([score(q) for q in pair])
    v=np.array(values)
    delta=(v[:,1]-v[:,0]).mean(0)
    return dict(fields=['Accuracy','Macro-F1','neutral_P','neutral_R','neutral_F1'],seeds=[17,73,101],
                runs=v[:,:,0].tolist(),mean=v[:,:,0].mean(0).tolist(),sd=v[:,:,0].std(0,ddof=1).tolist(),
                delta=delta[0].tolist(),interval=np.percentile(delta[1:],[2.5,97.5],axis=0).tolist())

def costs():
    h=R/'phase5_results/holdout'
    truth=read(h/'truth.csv')
    out={}
    for model in ['E8','E10_1']:
        rows=read(h/model/'ensemble.csv')
        assert [r['guid'] for r in truth]==[r['guid'] for r in rows]
        y=np.array([r['truth']=='neutral' for r in truth])
        p=np.array([r['prediction']=='neutral' for r in rows])
        tp,fp,fn=map(int,((y&p).sum(),(~y&p).sum(),(y&~p).sum()))
        out[model]=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp),recall=tp/(tp+fn))
    out['fn_to_fp_break_even']=(out['E10_1']['fp']-out['E8']['fp'])/(out['E8']['fn']-out['E10_1']['fn'])
    return out

if __name__=='__main__':
    for target,actual in [(B/'paired.json',compute()),(R/'analysis/neutral_cost.json',costs())]:
        expected=json.loads(target.read_text())
        if 'runs' in actual:
            for k in actual:
                if k=='fields':assert expected[k]==actual[k]
                else:np.testing.assert_allclose(expected[k],actual[k],atol=1e-10,rtol=0)
        else:assert expected==actual
    print('PASS: brightness comparison and neutral cost')
