"""Rebuild all Phase 2 plots from exported logs, without model access."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("phase2_results")
names = {"E0":"Majority", "E1":"RoBERTa", "E2":"BERTweet", "E3":"CLIP vision"}
palette = {"E0":"#687980", "E1":"#006759", "E2":"#6446a0", "E3":"#c15327"}
keys = [k for k in names if (root/k/"summary.json").exists()]
learned = [k for k in keys if k != "E0"]
cfg = json.loads(Path("configs/phase2.json").read_text())
seeds = cfg["repeat"]
plt.rcParams.update({"font.size":10, "axes.titlesize":12, "axes.titleweight":"bold",
                     "axes.titlelocation":"left", "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#bbc6c9", "text.color":"#142d39", "axes.labelcolor":"#142d39"})


def obj(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def export(name):
    plt.savefig(root/(name+".png"), dpi=185, bbox_inches="tight", facecolor="white")
    plt.close()


summary = {k:obj(root/k/"summary.json") for k in keys}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
for axis, metric, label in zip(axes, ["macro_f1","acc"], ["Macro-F1 (%)","Accuracy (%)"]):
    for j,k in enumerate(keys):
        m = 100*summary[k][metric]
        sd = 100*summary[k].get(metric+"_sd", 0)
        axis.barh(j,m,height=.53,xerr=sd or None,color=palette[k],capsize=4)
        axis.text(m+sd+1.3,j,f"{m:.2f}",va="center",fontsize=10)
    axis.set(yticks=range(len(keys)),yticklabels=[names[k] for k in keys],xlim=(0,90))
    axis.invert_yaxis()
    axis.set_title(label)
fig.suptitle("Internal validation   /   mean ± sample SD across three seeds; majority is deterministic")
export("comparison")

fig, axes = plt.subplots(len(learned),3,figsize=(11,3*len(learned)),squeeze=False,layout="constrained")
sensitivity = []
for r,k in enumerate(learned):
    grid = rows(root/k/"search.csv")
    for col,field in enumerate(("lr","dropout","hidden")):
        ax = axes[r,col]
        values = cfg[field]
        other = [f for f in ("lr","dropout","hidden") if f!=field]
        strata = sorted({tuple(row[q] for q in other) for row in grid})
        curves = []
        for pair in strata:
            line = [next(100*float(row["macro_f1"]) for row in grid
                         if tuple(row[q] for q in other)==pair and float(row[field])==v) for v in values]
            ax.plot(range(len(values)),line,"o-",color="#c3ced4",lw=1,ms=4)
            curves.append(line)
        mean = np.mean(curves,axis=0)
        ax.plot(range(len(values)),mean,"o-",lw=2.8,color=palette[k])
        for x,m in enumerate(mean):
            sensitivity.append([k,field,values[x],m])
        ax.set_xticks(range(len(values)),[str(v) for v in values])
        ax.margins(x=.17,y=.25)
        if col==0:
            ax.set_ylabel(names[k]+"\nMacro-F1 (%)")
        if not r:
            ax.set_title(["Learning rate","Dropout","Hidden width"][col])
    low,high = [100*fn(float(x["macro_f1"]) for x in grid) for fn in (min,max)]
    for ax in axes[r]:
        ax.set_ylim(low-.45,high+.45)
fig.suptitle("Seed 42   /   grey lines hold the other two parameters fixed; colour shows the mean")
export("sensitivity")
with (root/"sensitivity.csv").open("w",newline="") as f:
    w = csv.writer(f)
    w.writerow(["model","factor","value","mean_macro_f1_pct"])
    w.writerows(sensitivity)

fig, axes = plt.subplots(len(learned),3,figsize=(11,3*len(learned)),squeeze=False,layout="constrained")
for r,k in enumerate(learned):
    selected = summary[k]["selected"]
    history = rows(root/k/selected["run"]/"history.csv")
    for col,metric in enumerate(("loss","macro_f1","acc")):
        ax = axes[r,col]
        for prefix,color,label in [("train_","#828b97","Train"),("",palette[k],"Validation")]:
            ax.plot([int(x["epoch"]) for x in history],[float(x[prefix+metric]) for x in history],
                    color=color,label=label,lw=2)
        ax.axvline(selected["epoch"],ls=":",color="#232b33",label="Selected")
        if col==0:
            ax.set_ylabel(names[k])
            ax.legend(frameon=False,fontsize=8)
        if not r:
            ax.set_title(["Cross-entropy","Macro-F1","Accuracy"][col])
        ax.set_xlabel("Epoch")
fig.suptitle("Selected screening runs   /   seed 42, metrics recomputed in evaluation mode")
export("curves")

fig, axes = plt.subplots(1,len(keys),figsize=(3.55*len(keys),3.3),squeeze=False,layout="constrained")
for ax,k in zip(axes[0],keys):
    stats = [obj(root/k/f"seed{s}"/"metrics.json") for s in seeds] if k!="E0" else [obj(root/k/"metrics.json")]
    cm = np.array([s["matrix"] for s in stats]).sum(0)
    cm = cm/cm.sum(1,keepdims=True)*100
    ax.imshow(cm,cmap="BuGn",vmin=0,vmax=100)
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,f"{cm[i,j]:.1f}",ha="center",va="center",color="white" if cm[i,j]>55 else "#123")
    labels = ["Pos","Neg","Neu"]
    ax.set(xticks=range(3),yticks=range(3),xticklabels=labels,yticklabels=labels,xlabel="Prediction")
    ax.set_title(names[k])
axes[0,0].set_ylabel("True label")
fig.suptitle("Row-normalized confusion (%)   /   repeat predictions pooled per true class")
export("confusion")
print("Generated comparison, sensitivity, curves, confusion for",keys)
