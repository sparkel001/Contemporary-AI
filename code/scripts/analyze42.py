"""Rebuild comparisons from archived probabilities alone."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
from review42 import *


families=list(C["search"])
previous=["E1","E3","E4","E5","E6","E7","E8","E9"]


def obj(p):
    return json.loads(p.read_text(encoding="utf8"))


def folder(k,s):
    return old(k,s).parent if k in previous else R/k/f"seed{s}"


def selected(f):
    return f+"_"+str(obj(R/f"{f}_selection.json")["selected"])


def point(p):
    h=p.argmax(1)
    conf=p.max(1)
    high=conf>=C["coverage"]
    cm=np.bincount(3*y+h,minlength=9).reshape(3,3)
    bins=np.minimum((conf*C["bins"]).astype(int),C["bins"]-1)
    return dict(neutral_pred=(h==2).sum(),neutral_tp=cm[2,2],neutral_fp=cm[:2,2].sum(),
                neutral_fn=cm[2,:2].sum(),high_n=high.sum(),high_errors=(high&(h!=y)).sum(),
                high_risk=(h[high]!=y[high]).mean() if high.any() else float("nan"),
                high_coverage=high.mean(),neutral_high_errors=(high&(y==2)&(h!=y)).sum(),
                brier=np.square(p-np.eye(3)[y]).sum(1).mean(),
                ece=sum(abs(((h[m]==y[m])-conf[m]).sum()) for m in [bins==i for i in range(C["bins"])])/len(y))


def decide():
    baseline=np.array([[obj(folder("E8",s)/"run.json")[m] for m in ["macro_f1","acc"]] for s in S])
    details=[]
    gate=C["e13"]
    for f in families:
        k=selected(f)
        a=np.array([[obj(folder(k,s)/"run.json")[m] for m in ["macro_f1","acc"]] for s in S])
        f1,acc=(a-baseline).mean(0)
        wins=int((a[:,0]>baseline[:,0]).sum())
        ok=bool(f1>=gate["min_gain"] and acc>=gate["min_acc"] and wins>=gate["min_wins"])
        details.append(dict(key=k,category=f.split("-")[0],delta=f1,acc_delta=acc,wins=wins,eligible=ok,
                            spec=C["search"][f][int(k.split("_")[1])]))
    picks={}
    for item in sorted(details,key=lambda r:-r["delta"]):
        if item["eligible"] and len(picks)<2:
            picks.setdefault(item["category"],item)
    combo={q:v for d in picks.values() for q,v in d["spec"].items()} if len(picks)==2 else None
    result=dict(details=details,combo=combo)
    (R/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
    return combo


def intervals(delta):
    lo,hi=np.quantile(delta[1:],[.025,.975])
    return dict(delta=delta[0],lo=lo,hi=hi)


def main():
    combo=decide()
    all_families=families+(["E13"] if combo else [])
    if combo and not (R/"E13_selection.json").exists():
        print("E13 eligible; run E13 before final summary")
        return
    picks=[selected(f) for f in all_families]
    variants=[p.name for p in sorted(R.glob("E*_*")) if p.is_dir() and (p/"seed17/run.json").exists()]
    runs,summary,paired,cost,search=[],[],[],[],[]
    g,w=bootstrap()
    draws={}
    confusion,changes=[],[]
    for k in sorted(previous+variants,key=lambda k:k!="E8"):
        records=[]
        matrices=[]
        for s in S:
            sub=folder(k,s)
            p=pred(sub/"predictions.csv")
            fields,sim=stats(p,g,w)
            base=pred(old("E8",s)).argmax(1)
            h=p.argmax(1)
            for i,l in enumerate(L):
                subpop=y==i
                confusion.append(dict(key=k,seed=s,truth=l,**dict(zip(L,np.bincount(h[subpop],minlength=3)))))
                fixed=(subpop & (base!=y) & (h==y)).sum()
                harm=(subpop & (base==y) & (h!=y)).sum()
                changes.append(dict(key=k,seed=s,truth=l,fixed=fixed,harmed=harm,net=fixed-harm))
            matrices.append(sim)
            r=obj(sub/"run.json")
            row=dict(key=k,seed=s,**dict(zip(fields,sim[0])),**point(p))
            assert abs(row["macro_f1"]-r["macro_f1"])<1e-7
            runs.append(row)
            records.append(row)
        draws[k]=np.mean(matrices,0)
        rec=dict(key=k,eligible=int(k in previous+picks))
        for field in list(records[0])[2:]:
            a=[d[field] for d in records]
            rec[field]=np.mean(a)
            rec[field+"_sd"]=np.std(a,ddof=1)
        rec["worst_class_f1"]=min(rec[l+"_f1"] for l in L)
        rc=[obj(folder(k,s)/"run.json") for s in S]
        rec["params"]=rc[0]["trainable"]
        if k in ("E5","E6"):
            rec["params"]=sum(obj(folder(i,S[0])/"run.json")["trainable"] for i in ("E1","E3"))
        summary.append(rec)
        if k!="E8":
            for j,f in enumerate(fields):
                paired.append(dict(key=k,metric=f,**intervals(draws[k][:,j]-draws["E8"][:,j])))
    write(R/"confusions.csv",confusion)
    write(R/"changes_vs_E8.csv",changes)
    # Secondary comparison only, with the same paired group draws.
    left,right=selected("E10"),selected("E12-V")
    write(R/"weighted_vs_vision.csv",[dict(left=left,right=right,metric=f,
          **intervals(draws[left][:,j]-draws[right][:,j])) for j,f in enumerate(fields)])
    for runpath in sorted(R.glob("E*_*/*/run.json")):
        r=obj(runpath)
        h=read(runpath.parent/"history.csv")
        b=h[r["epoch"]-1]
        cost.append({**{f:r.get(f,"") for f in ["key","seed","power","mask","side","block_lr","trainable","total",
            "block_params","peak_mib","seconds","micro","accumulation","effective_batch","epoch","epochs","macro_f1",
            "acc","loss","validation_ms","best_block_change","restored_max_error","sha256"]},
            "mean_epoch_s":np.mean([float(a["epoch_s"]) for a in h]),"best_train_f1":b["train_macro_f1"],
            "last_val_f1":h[-1]["macro_f1"],"last_val_loss":h[-1]["loss"],"last_train_loss":h[-1]["train_loss"]})
    for f in all_families:
        for r in obj(R/f"{f}_selection.json")["screen"]:
            search.append(dict(key=r["key"],selected=int(r["key"] in picks),
                               **{j:r.get(j,"") for j in ["seed","power","mask","side","block_lr","epoch","epochs",
                                                        "macro_f1","acc","loss","seconds","peak_mib"]}))
    for name,d in [("all_seeds",runs),("comparison",summary),("paired",paired),("costs",cost),("screen",search)]:
        write(R/f"{name}.csv",d)
    candidates=[d for d in summary if d["eligible"]]
    overall=max(candidates,key=lambda d:(d["macro_f1"],d["accuracy"]))
    balanced=max(candidates,key=lambda d:(d["worst_class_f1"],d["macro_f1"]))
    compact=min((d for d in candidates if d["macro_f1"]>=overall["macro_f1"]-.01),
                key=lambda d:(d["params"],-d["macro_f1"]))
    choices=dict(overall=overall["key"],balanced=balanced["key"],compact=compact["key"])
    (R/"choices.json").write_text(json.dumps(choices,indent=2)+"\n")
    print(choices)
    for r in summary:
        print(r["key"],*[round(r[f],5) for f in ("macro_f1","macro_f1_sd","accuracy","positive_f1","negative_f1",
               "neutral_precision","neutral_recall","neutral_f1","neutral_fp","high_n","high_errors","brier","ece")])


if __name__=="__main__":
    main()
