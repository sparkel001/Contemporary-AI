"""Review-only utilities. No training data or checkpoints needed."""
import csv,json
from pathlib import Path
import numpy as np
R=Path("phase4_2_results")
R.mkdir(exist_ok=True)
C=json.loads(Path("configs/phase4_2.json").read_text())
S=C["seeds"]
L=["positive","negative","neutral"]
ids=Path("data/processed/inner_val_guids.txt").read_text().splitlines()
P4=Path("phase4_1_results")
P3=Path("phase3_results")


def read(p):
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def write(p,d):
    with p.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(d[0]))
        w.writeheader()
        w.writerows(d)


def old(k,s):
    root=Path("phase2_results") if k in ("E1","E3") else P3
    return root/k/f"seed{s}"/"predictions.csv"


truth=[r["truth"] for r in read(old("E8",S[0]))]
y=np.array([L.index(t) for t in truth])


def pred(path):
    d=read(path)
    assert [r["guid"] for r in d]==ids and [r["truth"] for r in d]==truth
    p=np.array([[float(r[l]) for l in L] for r in d])
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    return p


def bootstrap():
    groups={r["guid"]:r["train_group"] for r in read(Path("data/processed/groups.csv"))
            if r["split"]=="inner_val"}
    names,g=np.unique([groups[i] for i in ids],return_inverse=True)
    assert set(ids)==groups.keys() and len(names)==453
    rng=np.random.default_rng(C["bootstrap_seed"])
    w=rng.multinomial(len(names),np.ones(len(names))/len(names),size=C["bootstrap"])
    return g,np.vstack([np.ones(len(names)),w])


def stats(p,g,w):
    counts=np.zeros((w.shape[1],9))
    np.add.at(counts,(g,3*y+p.argmax(1)),1)
    cm=(w@counts).reshape(-1,3,3)
    tp=np.diagonal(cm,axis1=1,axis2=2)
    a,b=cm.sum(1),cm.sum(2)
    f=2*tp/np.maximum(1,a+b)
    arrays=[f.mean(1),tp.sum(1)/cm.sum((1,2))]
    keys=["macro_f1","accuracy"]
    for j,l in enumerate(L):
        keys.extend([l+"_"+field for field in ("precision","recall","f1")])
        arrays.extend([tp[:,j]/np.maximum(1,a[:,j]),tp[:,j]/np.maximum(1,b[:,j]),f[:,j]])
    return keys,np.column_stack(arrays)
