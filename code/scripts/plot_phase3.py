"""Draw reproducible diagnostic plots from the Phase 3 tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_phase3 import R, read, models, cfg, write

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#c9d1d4","text.color":"#183541","axes.labelcolor":"#183541",
                     "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlesize":12})
teal,red,grey,blue = "#007668","#bc4d33","#819099","#2e5894"
colors = [grey,grey,blue,blue,blue,blue,teal,red]
learned = cfg["learned"]
summary = read(R/"summary.csv")


def finish(file):
    plt.savefig(R/(file+".png"),dpi=165,bbox_inches="tight",facecolor="white")
    plt.close()


fig,axs = plt.subplots(1,3,figsize=(12,4.6),layout="constrained")
for ax,f,title in zip(axs,["macro_f1","acc","neutral_f1"],["Macro-F1","Accuracy","Neutral F1"]):
    for i,r in enumerate(summary):
        x,sd = 100*float(r[f]),100*float(r[f+"_sd"])
        ax.barh(i,x,height=.59,color=colors[i],xerr=sd,capsize=2)
        ax.text(x+sd+1.2,i,f"{x:.2f}",va="center",fontsize=9)
    ax.set(xlim=(0,95),yticks=np.arange(len(models)),yticklabels=models)
    ax.set_title(title+" (%)")
    ax.invert_yaxis()
fig.suptitle("Internal validation   /   three-seed mean and sample SD")
finish("comparison")

fig,axes = plt.subplots(2,4,figsize=(13,5.4),layout="constrained")
trials = {}
for j,k in enumerate(learned):
    grid = read(R/k/"search.csv")
    trials[k] = grid
    best = max(grid,key=lambda r:(float(r["macro_f1"]),float(r["acc"]),-float(r["loss"])))
    hist = read(R/k/best["run"]/"history.csv")
    for ax,field in zip(axes[:,j],["loss","macro_f1"]):
        for prefix,c,label in [("train_",grey,"Train"),("",teal,"Validation")]:
            ax.plot([int(r["epoch"]) for r in hist],[float(r[prefix+field]) for r in hist],
                    color=c,label=label,linewidth=2)
        ax.axvline(int(best["epoch"]),color=red,ls=":",label="Selected")
        ax.locator_params(axis="x",integer=True,nbins=5)
    axes[0,j].set_title(k+"  /  "+best["run"])
    axes[1,j].set_xlabel("Epoch")
axes[0,0].legend(fontsize=8,frameon=False)
axes[0,0].set_ylabel("Main cross-entropy")
axes[1,0].set_ylabel("Macro-F1")
fig.suptitle("Screening curves   /   seed 42")
finish("curves")

fig,axs = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
matrix = np.array([[float(r["macro_f1"])*100 for r in trials[k]] for k in learned])
labels = [r["lr"]+" / "+r["dropout"] for r in trials["E8"]]
ax = axs[0]
ax.imshow(matrix,aspect="auto",cmap="BuGn",vmin=matrix.min()-1,vmax=matrix.max()+.3)
for i,j in np.ndindex(matrix.shape):
    ax.text(j,i,f"{matrix[i,j]:.2f}",ha="center",va="center",
            color="white" if matrix[i,j]>(matrix.min()+matrix.max())/2 else "#16333d")
ax.set(yticks=range(4),yticklabels=learned,xticks=range(4),xlabel="Learning rate / dropout")
ax.set_xticklabels(labels,rotation=20,ha="right")
ax.set_title("Macro-F1 (%)   /   seed 42")
delta = matrix[3]-matrix[2]
ax = axs[1]
ax.barh(range(4),delta,color=[teal if d>=0 else red for d in delta])
ax.axvline(0,color=grey,linewidth=.8)
ax.set(yticks=range(4),yticklabels=labels,xlabel="Percentage points")
ax.invert_yaxis()
ax.set_title("E9 minus E8   /   matched settings")
write("matched_grid.csv",[dict(lr=r["lr"],dropout=r["dropout"],e8=matrix[2,i],e9=matrix[3,i],
                               delta_pp=delta[i]) for i,r in enumerate(trials["E8"])])
finish("search")

changes = read(R/"changes_total.csv")
gates = read(R/"gates.csv")
fig,axs = plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
for j,l in enumerate(cfg["labels"]):
    subset = [r for r in changes if r["ref"]=="E1" and r["subset"]=="disagree" and r["label"]==l and r["model"] not in ("E1","E3")]
    axs[0].bar(np.arange(6)+(j-1)*.24,[int(r["net"]) for r in subset],width=.23,label=l,color=[teal,red,blue][j])
axs[0].set(xticks=np.arange(6),xticklabels=models[2:],ylabel="Corrections minus new errors")
axs[0].set_title("Disagreements   /   net change vs E1")
axs[0].axhline(0,color=grey,lw=1)
axs[0].legend(frameon=False,fontsize=8,ncol=3)
conds = ["text_only_right","image_only_right","both_wrong"]
for j,k in enumerate(("E7","E9")):
    means = []
    for cond in conds:
        part = [r for r in gates if r["label"]=="all" and r["subset"]=="disagree" and r["condition"]==cond and r["model"]==k]
        means.append(np.average([float(r["mean"]) for r in part],weights=[int(r["n"]) for r in part]))
    bars = axs[1].bar(np.arange(3)+(j-.5)*.31,means,width=.3,color=[blue,red][j],label=k)
    axs[1].bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
axs[1].set(xticks=range(3),xticklabels=["Text correct","Image correct","Both wrong"],ylim=(0,1),ylabel="Mean image weight")
axs[1].axhline(.5,color=grey,ls=":")
axs[1].legend(frameon=False)
axs[1].set_title("Gate weights   /   same disagreement set")
fig.suptitle("Fixed E1 vs E3 disagreements   /   counts pooled across three seeds")
finish("disagreements")

bins = read(R/"confidence_bins.csv")
fig,axes = plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
for ax,keys in zip(axes,[models[:2]+["E5","E6"],learned]):
    ax.plot([.33,1],[.33,1],ls=":",color=grey)
    for k,col in zip(keys,[grey,blue,teal,red]):
        xs,ys=[],[]
        for a in cfg["bins"][:-1]:
            part = [r for r in bins if r["model"]==k and float(r["lower"])==a and int(r["n"])]
            n = sum(int(r["n"]) for r in part)
            if n:
                xs.append(sum(float(r["mean_conf"])*int(r["n"]) for r in part)/n)
                ys.append(1-sum(int(r["errors"]) for r in part)/n)
        ax.plot(xs,ys,"o-",color=col,label=k,ms=4)
    ax.set(xlabel="Mean probability in bin",ylabel="Observed accuracy",xlim=(.33,1),ylim=(0,1.03))
    ax.legend(frameon=False,ncol=2,fontsize=9)
fig.suptitle("Confidence vs accuracy   /   internal validation, pooled by confidence bin")
finish("confidence")

if (R/"control_intervals.csv").exists():
    rows = read(R/"bootstrap.csv")
    controls = read(R/"control_intervals.csv")
    fig,ax = plt.subplots(figsize=(9.2,4.5),layout="constrained")
    ticks = []
    for a,b in [("E9","E8"),("E7","E4")]:
        row = next(r for r in rows if r["model"]==a and r["reference"]==b and r["metric"]=="macro_f1")
        sets = [(row,"Selected separately",teal)] + [
            (r,"LR "+r["lr"]+"   dropout "+r["dropout"],blue)
            for r in controls if r["comparison"]==a+"-"+b]
        for r,title,color in sets:
            d = float(r.get("delta",r.get("mean_delta_f1")))*100
            left,right = float(r["lo"])*100,float(r["hi"])*100
            i = len(ticks)
            ticks.append(f"{a} - {b}   /   {title}")
            ax.errorbar(d,i,xerr=[[d-left],[right-d]],fmt="o",lw=2,capsize=4,color=color)
            ax.text(3.05,i,f"{d:+.2f}",ha="left",va="center",color=color,fontweight="bold")
    ax.axvline(0,color=grey,linestyle=":")
    ax.set(yticks=range(len(ticks)),yticklabels=ticks,xlim=(-4,4.1),ylim=(5.55,-.55),
           xlabel="Gated minus ungated Macro-F1 (percentage points)")
    ax.set_title("Gate effect   /   paired group bootstrap, 95% percentile intervals")
    finish("gate_effect")
