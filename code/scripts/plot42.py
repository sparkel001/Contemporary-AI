"""All panels are rebuilt from CSV/JSON evidence; no model imports."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze42 import R,read,S,np,obj

O=R/"plots"
O.mkdir(exist_ok=True)
ink,teal,amber,slate="#183651","#008877","#c25728","#667489"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#cbd5dc",
    "font.size":10,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
    "axes.titleweight":"bold","axes.titlecolor":ink,"axes.grid":True,"grid.alpha":.16,"axes.axisbelow":True})


def save(fig,name):
    fig.savefig(O/(name+".png"),dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def curves():
    costs=read(R/"costs.csv")
    for k in sorted({r["key"] for r in costs}):
        runs=[r for s in [42,*S] for r in costs if r["key"]==k and int(r["seed"])==s]
        fig,ax=plt.subplots(2,len(runs),squeeze=False,figsize=(max(5,3.4*len(runs)),5.3),layout="constrained")
        for col,r in enumerate(runs):
            h=read(R/k/("seed"+r["seed"])/"history.csv")
            x=np.arange(1,len(h)+1)
            for j,m in enumerate(["loss","macro_f1"]):
                a=ax[j,col]
                for prefix,color,label in [("train_",slate,"Train"),("",teal,"Validation")]:
                    a.plot(x,[float(v[prefix+m]) for v in h],lw=2,label=label,color=color)
                a.axvline(int(r["epoch"]),ls=":",color=amber,label="Selected")
                if col==0:
                    a.set_ylabel(["Unweighted cross-entropy","Macro-F1"][j])
                if j==0:
                    a.set_title("Seed "+r["seed"]+"   /   epoch "+r["epoch"])
                else:
                    a.set_xlabel("Epoch")
                    a.set_ylim(0,1.03)
        ax[1,0].legend(frameon=False,fontsize=8,loc="lower right")
        fig.suptitle(k+"   |   Complete pairs, evaluated after each epoch",fontweight="bold")
        save(fig,"trajectory_"+k)


def comparisons():
    data={r["key"]:r for r in read(R/"comparison.csv")}
    rows=sorted([r for r in read(R/"paired.csv") if r["metric"]=="macro_f1"],key=lambda r:float(r["delta"]))
    fig,a=plt.subplots(figsize=(9,6),layout="constrained")
    a.axvline(0,color=ink,ls="--",lw=1)
    for j,r in enumerate(rows):
        d,l,u=[100*float(r[v]) for v in ("delta","lo","hi")]
        c=teal if data[r["key"]]["eligible"]=="1" else slate
        a.errorbar(d,j,xerr=[[d-l],[u-d]],fmt="o",capsize=3,color=c)
        a.text(6,j,f"{d:+.2f}   [{l:+.2f}, {u:+.2f}]",va="center",fontfamily="monospace",fontsize=9)
    a.set(yticks=range(len(rows)),yticklabels=[r["key"] for r in rows],xlim=(-13,16),xticks=range(-12,7,3),
          xlabel="Macro-F1 change from E8 (percentage points)   /   grey = diagnostic dose")
    a.set_title("Paired 95% intervals   •   453 validation groups, 5,000 draws",loc="left")
    save(fig,"paired")
    fig,axes=plt.subplots(1,3,figsize=(10.6,3.7),layout="constrained")
    cm=read(R/"confusions.csv")
    for a,k,name in zip(axes,["E8","E10_0","E10_1"],["E8   /   Ordinary","E10   /   Inverse sqrt","E10   /   Inverse"]):
        m=np.array([[int(r[l]) for l in ["positive","negative","neutral"]] for r in cm if r["key"]==k])
        m=m.reshape(3,3,3).sum(0)
        b=m/m.sum(1,keepdims=True)
        a.grid(False)
        a.imshow(b,cmap="Blues",vmin=0,vmax=1)
        for i,j in np.ndindex(m.shape):
            a.text(j,i,f"{m[i,j]}\n{b[i,j]:.1%}",ha="center",va="center",color="white" if b[i,j]>.55 else ink)
        labels=["Pos","Neg","Neu"]
        a.set(xticks=range(3),yticks=range(3),xticklabels=labels,yticklabels=labels,xlabel="Predicted",title=name)
    axes[0].set_ylabel("True class")
    fig.suptitle("Counts across three seeds and within-class rates",fontweight="bold")
    save(fig,"weighting")
    d=read(R/"robustness.csv")
    fig,axes=plt.subplots(1,3,figsize=(11.6,4.2),layout="constrained",sharey=True)
    for a,f,label in zip(axes,["macro_f1","accuracy","neutral_f1"],["Macro-F1","Accuracy","Neutral F1"]):
        for i,(k,c,l) in enumerate(zip(["E8","E11_0","E11_1"],[slate,teal,amber],["E8","p = 0.10","p = 0.30"])):
            vals=[float(r[f])*100 for r in d if r["key"]==k]
            a.bar(np.arange(4)+.25*(i-1),vals,width=.23,color=c,label=l)
        a.set(xticks=range(4),xticklabels=["Full","Text","Image","Shuffle"],title=label,ylim=(0,90))
    axes[0].set_ylabel("Three-seed mean (%)")
    axes[1].legend(ncol=3,loc="upper center",fontsize=8,frameon=False)
    fig.suptitle("Missing inputs and wrong pairs have different effects",fontweight="bold")
    save(fig,"robustness")


if __name__=="__main__":
    curves()
    comparisons()
