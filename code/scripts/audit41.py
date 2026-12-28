"""Independent Phase 3 recheck. No features or checkpoints required."""
from pathlib import Path
import csv,json
import numpy as np
from sklearn.metrics import roc_auc_score

R=Path("phase4_1_results")
OLD=Path("phase3_results")
C=json.loads(Path("configs/phase4_1.json").read_text())
L=["positive","negative","neutral"]
S=C["seeds"]
ids=Path("data/processed/inner_val_guids.txt").read_text().splitlines()


def read(p):
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (R/name).open("w",newline="",encoding="utf8") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def rows(k,s,ctrl=False):
    base=Path("phase2_results") if k in ("E1","E3") else OLD
    d=read(base/k/(("control" if ctrl else "seed")+str(s))/"predictions.csv")
    assert [r["guid"] for r in d]==ids
    return d


def probs(d,prefix=""):
    return np.array([[float(r[prefix+l]) for l in L] for r in d])


def main():
    changes,aucs,bias,calib,risks,rel,errors=[],[],[],[],[],[],[]
    for s in S:
        ref=rows("E1",s)
        y=np.array([L.index(r["truth"]) for r in ref])
        t,v=probs(ref).argmax(1),probs(rows("E3",s)).argmax(1)
        mask=t!=v
        e9=rows("E9",s)
        w=np.array([float(r["image_weight"]) for r in e9])
        for kind,a,b in [("external",t,v),("auxiliary",probs(e9,"aux_text_").argmax(1),
                                            probs(e9,"aux_image_").argmax(1))]:
            chosen=(a==y)^(b==y)
            aucs.append(dict(seed=s,reference=kind,n=chosen.sum(),image_right=(chosen&(b==y)).sum(),
                             auc=roc_auc_score((b==y)[chosen],w[chosen])))
        for j,l in enumerate(L):
            z=w[y==j]
            bias.append(dict(seed=s,label=l,n=len(z),mean=z.mean(),image_majority=(z>.5).mean()))
        for mode,ca,cb in [("selected",False,False),("drop0.1",False,True),("drop0.4",True,False)]:
            a,b=[probs(rows(k,s,c)).argmax(1) for k,c in [("E8",ca),("E9",cb)]]
            for key,h in [("E8",a),("E9",b)]:
                fixed=np.sum(mask&(t!=y)&(h==y))
                added=np.sum(mask&(t==y)&(h!=y))
                changes.append(dict(seed=s,mode=mode,key=key,disagreements=mask.sum(),
                                    fixed=fixed,added=added,net=fixed-added,
                                    e9_minus_e8=np.sum(mask&(b==y))-np.sum(mask&(a==y))))
        for k in ("E1","E3","E4","E5","E6","E7","E8","E9"):
            d=rows(k,s)
            assert [r["truth"] for r in d]==[r["truth"] for r in ref]
            p=probs(d)
            c=p.max(1)
            bad=p.argmax(1)!=y
            order=np.argsort(-c,kind="stable")
            risk=np.cumsum(bad[order])/np.arange(1,len(y)+1)
            for i,r in enumerate(risk):
                risks.append(dict(key=k,seed=s,count=i+1,coverage=(i+1)/len(y),risk=r))
            ece=0
            bins=np.minimum((c*C["ece_bins"]).astype(int),C["ece_bins"]-1)
            for i in range(C["ece_bins"]):
                take=bins==i
                if take.any():
                    acc=1-bad[take].mean()
                    conf=c[take].mean()
                    ece+=take.mean()*abs(acc-conf)
                    rel.append(dict(key=k,seed=s,bin=i,n=take.sum(),confidence=conf,acc=acc))
            high=c>=.9
            for j,l in enumerate(L):
                for dis in (True,False):
                    take=high&(y==j)&(mask==dis)
                    errors.append(dict(key=k,seed=s,label=l,disagree=int(dis),n=take.sum(),errors=sum(take&bad)))
            calib.append(dict(key=k,seed=s,brier=np.square(p-np.eye(3)[y]).sum(1).mean(),
                              ece=ece,aurc=risk.mean(),high_n=high.sum(),high_errors=sum(high&bad),
                              **{f"risk{m}":risk[m-1] for m in C["top"]}))
    for name,data in zip(("disagreement","aucs","bias","calibration","risk","reliability","high"),
                         (changes,aucs,bias,calib,risks,rel,errors)):
        write(name+".csv",data)


if __name__=="__main__":
    main()
