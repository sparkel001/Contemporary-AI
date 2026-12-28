"""Recreate every paired comparison from prediction files alone, without model access."""
import csv
import json
import itertools
from pathlib import Path

import numpy as np

R = Path("phase3_results")
P = Path("phase2_results")
cfg = json.loads(Path("configs/phase3.json").read_text())
labels = cfg["labels"]
seeds = cfg["repeat"]
models = ["E1","E3","E4","E5","E6","E7","E8","E9"]


def read(file):
    with file.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with (R/file).open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def scores(y,h):
    cm = np.bincount(3*y+h,minlength=9).reshape(3,3)
    correct = np.diag(cm)
    f1 = 2*correct/np.maximum(cm.sum(0)+cm.sum(1),1)
    return dict(n=len(y),correct=int(correct.sum()),acc=correct.sum()/len(y),
                macro_f1=f1.mean(),**{l+"_f1":f1[i] for i,l in enumerate(labels)})


def load():
    ids = Path("data/processed/inner_val_guids.txt").read_text().splitlines()
    groups = {r["guid"]:r["train_group"] for r in read(Path("data/processed/groups.csv"))
              if r["split"]=="inner_val"}
    assert groups.keys()==set(ids) and len(ids)==479
    predictions, gates, y = {},{},None
    for k in models:
        root = P if k in ("E1","E3") else R
        for s in seeds:
            rows = read(root/k/f"seed{s}"/"predictions.csv")
            byid = {r["guid"]:r for r in rows}
            assert len(rows)==len(byid)==len(ids)
            expected = np.array([labels.index(byid[g]["truth"]) for g in ids])
            if y is None:
                y = expected
            assert np.array_equal(expected,y)
            p = np.array([[float(byid[g][l]) for l in labels] for g in ids])
            np.testing.assert_allclose(p.sum(1),1,atol=2e-7)
            predictions[k,s] = p
            if k in ("E7","E9"):
                gates[k,s] = np.array([float(byid[g]["image_weight"]) for g in ids])
    return ids,y,predictions,gates,np.unique([groups[g] for g in ids],return_inverse=True)[1]


def analyze():
    ids,y,probs,weights,mapping = load()
    per_seed,subsets,changes,bins,gates,high,resources = [],[],[],[],[],[],[]
    for s in seeds:
        t,v = [probs[k,s].argmax(1) for k in ("E1","E3")]
        agree = t==v
        for k in models:
            p = probs[k,s]
            h,conf = p.argmax(1),p.max(1)
            per_seed.append(dict(model=k,seed=s,**scores(y,h)))
            for subset,mask in (("all",np.ones(len(ids),bool)),("agree",agree),("disagree",~agree)):
                subsets.append(dict(model=k,seed=s,subset=subset,**scores(y[mask],h[mask])))
                for l in ["all"]+labels:
                    take = mask if l=="all" else mask & (y==labels.index(l))
                    for ref,a in (("E1",t),("E3",v)):
                        good = ((a!=y)&(h==y)&take).sum()
                        bad = ((a==y)&(h!=y)&take).sum()
                        changes.append(dict(model=k,seed=s,ref=ref,subset=subset,label=l,n=take.sum(),
                                            fixed=good,introduced=bad,net=good-bad))
                    if (k,s) in weights:
                        for kind,sub in (("all",take),("text_only_right",take&(t==y)&(v!=y)),
                                         ("image_only_right",take&(v==y)&(t!=y)),
                                         ("both_wrong",take&(t!=y)&(v!=y))):
                            if not sub.any():
                                continue
                            w = weights[k,s][sub]
                            gates.append(dict(model=k,seed=s,subset=subset,label=l,condition=kind,n=len(w),
                                              mean=w.mean(),sd=w.std(),image_majority=(w>.5).mean()))
            for a,b in zip(cfg["bins"],cfg["bins"][1:]):
                sub = (conf>=a)&((conf<b) if b<1 else (conf<=b))
                bins.append(dict(model=k,seed=s,lower=a,upper=b,n=sub.sum(),errors=(sub&(h!=y)).sum(),
                                 acc=(h[sub]==y[sub]).mean() if sub.any() else "",
                                 mean_conf=conf[sub].mean() if sub.any() else ""))
            for j in np.where((conf>=cfg["high_confidence"])&(h!=y))[0]:
                high.append(dict(model=k,seed=s,guid=ids[j],truth=labels[y[j]],prediction=labels[h[j]],
                                 confidence=conf[j],agree=int(agree[j])))
    summary = []
    for k in models:
        row = dict(model=k)
        for name in ("macro_f1","acc","positive_f1","negative_f1","neutral_f1"):
            values = [d[name] for d in per_seed if d["model"]==k]
            row[name] = np.mean(values)
            row[name+"_sd"] = np.std(values,ddof=1)
        for subset in ("agree","disagree"):
            part = [r for r in subsets if r["model"]==k and r["subset"]==subset]
            row[subset+"_n"] = sum(d["n"] for d in part)
            row[subset+"_acc_pooled"] = sum(d["correct"] for d in part)/row[subset+"_n"]
        top = [d for d in bins if d["model"]==k and d["lower"]>=cfg["high_confidence"]]
        row.update(high_n=sum(d["n"] for d in top),high_errors=sum(d["errors"] for d in top))
        summary.append(row)
        if k not in ("E1","E3"):
            repeat = read(R/k/"repeat.csv")
            runs = repeat+(read(R/k/"search.csv") if k in cfg["learned"] else [])
            resources.append(dict(model=k,total=repeat[0]["total"],trainable=repeat[0]["trainable"],
                                  head_peak_mib=max(float(r["peak_mib"]) for r in runs),
                                  all_train_s=sum(float(r["train_s"]) for r in runs),
                                  repeat_train_s=np.mean([float(r["train_s"]) for r in repeat]),
                                  head_ms=np.mean([float(r["head_ms"]) for r in repeat]),
                                  encoder_ms=repeat[0]["encoder_ms"]))
    for name,rows in [("by_seed",per_seed),("subsets",subsets),("changes",changes),("confidence_bins",bins),
                      ("gates",gates),("high_errors",high),("summary",summary),("costs",resources)]:
        write(name+".csv",rows)
    grouped = []
    for name,ref,sub,l in itertools.product(models,["E1","E3"],["all","agree","disagree"],["all"]+labels):
        part = [r for r in changes if (r["model"],r["ref"],r["subset"],r["label"])==(name,ref,sub,l)]
        grouped.append(dict(model=name,ref=ref,subset=sub,label=l,
                            **{f:sum(d[f] for d in part) for f in ("n","fixed","introduced","net")}))
    write("changes_total.csv",grouped)
    print("E6 versus text", [r for r in grouped if r["model"]=="E6" and r["ref"]=="E1" and r["subset"]=="disagree"])
    boot = cfg["bootstrap"]
    n = mapping.max()+1
    w = np.random.default_rng(boot["seed"]).multinomial(n,np.full(n,1/n),size=boot["draws"])
    def resample(p):
        counts = np.zeros((n,9),dtype=np.int64)
        np.add.at(counts,(mapping,3*y+p.argmax(1)),1)
        cm = (w@counts).reshape(-1,3,3)
        tp = np.diagonal(cm,axis1=1,axis2=2)
        f = 2*tp/np.maximum(1,cm.sum(1)+cm.sum(2))
        return np.column_stack([f.mean(1),tp.sum(1)/cm.sum((1,2)),f[:,2]])
    draws = {k:np.mean([resample(probs[k,s]) for s in seeds],axis=0) for k in models}
    intervals = []
    for a,b in itertools.combinations(models[::-1],2):
        for j,metric in enumerate(["macro_f1","acc","neutral_f1"]):
            lo,hi = np.quantile(draws[a][:,j]-draws[b][:,j],[.025,.975])
            delta = summary[models.index(a)][metric]-summary[models.index(b)][metric]
            intervals.append(dict(model=a,reference=b,metric=metric,delta=delta,lo=lo,hi=hi,
                                  groups=n,**boot))
    write("bootstrap.csv",intervals)

    if (R/"controls.csv").exists():
        controls = read(R/"controls.csv")
        results = []
        for pair in ("E7-E4","E9-E8"):
            a,b = pair.split("-")
            for donor in (a,b):
                rows = [r for r in controls if r["comparison"]==pair and r["config_from"]==donor]
                assert [int(r["seed"]) for r in rows] == seeds
                other = b if a==donor else a
                parts = []
                for seed in seeds:
                    data = read(R/other/f"control{seed}"/"predictions.csv")
                    assert [r["guid"] for r in data] == ids
                    parts.append(resample(np.array([[float(r[l]) for l in labels] for r in data])))
                diff = (draws[donor]-np.mean(parts,axis=0))*(1 if a==donor else -1)
                lo,hi = np.quantile(diff[:,0],[.025,.975])
                results.append(dict(comparison=pair,config_from=donor,lr=rows[0]["lr"],dropout=rows[0]["dropout"],
                                    mean_delta_f1=np.mean([float(r["delta_f1"]) for r in rows]),lo=lo,hi=hi,
                                    mean_delta_acc=np.mean([float(r["delta_acc"]) for r in rows])))
        write("control_intervals.csv",results)


if __name__=="__main__":
    analyze()
