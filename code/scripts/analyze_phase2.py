"""Post-selection diagnostics. All calculations use internal validation only."""
import csv
import json
from pathlib import Path
import numpy as np

root = Path("phase2_results")
cfg = json.loads(Path("configs/phase2.json").read_text())
labels = cfg["labels"]


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with (root/path).open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


ids = Path("data/processed/inner_val_guids.txt").read_text().splitlines()
by_id = {r["guid"]:r["train_group"] for r in read(Path("data/processed/groups.csv"))
         if r["split"] == "inner_val"}
assert set(ids) == set(by_id)
group, mapping = np.unique([by_id[g] for g in ids],return_inverse=True)
models = [k for k in cfg["models"] if (root/k/"summary.json").exists()]
metrics, costs, preds = [], [], {}
y = np.array([labels.index(r["truth"]) for r in read(root/"E0/predictions.csv")])
for k in models:
    base = root/k
    seeds = [base/f"seed{s}" for s in cfg["repeat"]]
    per_seed = [json.loads((p/"metrics.json").read_text()) for p in seeds]
    preds[k] = []
    for folder in seeds:
        rows = read(folder/"predictions.csv")
        assert [r["guid"] for r in rows] == ids
        assert np.array_equal(y,[labels.index(r["truth"]) for r in rows])
        preds[k].append([labels.index(r["prediction"]) for r in rows])
    preds[k] = np.array(preds[k])
    for j,l in enumerate(labels):
        row = dict(model=k,label=l,n=int((y==j).sum()))
        for field in ("precision","recall","f1"):
            values = [m[field][j] for m in per_seed]
            row[field] = np.mean(values)
            row[field+"_sd"] = np.std(values,ddof=1)
        metrics.append(row)
    s = json.loads((base/"summary.json").read_text())
    f = json.loads((base/"features.json").read_text())
    runs = read(base/"search.csv")+read(base/"repeat.csv")
    costs.append(dict(model=k,trainable=s["selected"]["trainable"],total=s["selected"]["total"],
                      extraction_s=sum(f["extraction_s"].values()),load_s=f["load_s"],
                      all_head_runs_s=sum(float(r["train_s"]) for r in runs),
                      mean_repeat_s=s["train_s"],cuda_mib=f["peak_cuda_mib"],
                      val_encoder_ms=f["val_ms_per_example"],head_ms=s["head_ms"]))
save("class_metrics.csv",metrics)
save("costs.csv",costs)

# Group bootstrap, paired across models and seeds. Recompute F1, never pool model outputs.
rng = np.random.default_rng(2026)
n = len(group)
weights = rng.multinomial(n,np.full(n,1/n),size=5000)


def scores(pred):
    counts = np.zeros((n,9),dtype=np.int64)
    np.add.at(counts,(mapping,3*y+pred),1)
    cm = (weights@counts).reshape(-1,3,3)
    tp = np.diagonal(cm,axis1=1,axis2=2)
    f = (2*tp/np.maximum(1,cm.sum(1)+cm.sum(2))).mean(1)
    a = tp.sum(1)/cm.sum((1,2))
    return np.column_stack((f,a))


comparisons = []
for k in ("E1","E2"):
    if k not in preds or "E3" not in preds:
        continue
    delta = np.mean([scores(a)-scores(b) for a,b in zip(preds["E3"],preds[k])],axis=0)
    for j,field in enumerate(("macro_f1","acc")):
        lo,hi = np.quantile(delta[:,j],[.025,.975])
        comparisons.append(dict(comparison="E3-"+k,metric=field,groups=n,
                                draws=len(weights),seed=2026,low=lo,high=hi))
    matched = []
    for seed,a,b in zip(cfg["repeat"],preds["E3"],preds[k]):
        for i,l in enumerate(labels):
            mask = y==i
            matched.append(dict(seed=seed,label=l,both=int((mask&(a==y)&(b==y)).sum()),
                                image_only=int((mask&(a==y)&(b!=y)).sum()),
                                text_only=int((mask&(a!=y)&(b==y)).sum()),
                                neither=int((mask&(a!=y)&(b!=y)).sum())))
    save(f"matched_E3_{k}.csv",matched)
if comparisons:
    save("paired_intervals.csv",comparisons)
