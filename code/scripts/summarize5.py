"""Descriptive audit tables and figures from archived predictions only."""
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from phase5_common import (R, VAL, HOLD, TEST, S, FINAL, BASE, BOTH, L, LABEL, np,
                           old, read, write, obj, predictions, dump, FIELDS)
from score5 import verify_lock
from predict5 import SUBMISSION

O = R / "figures"
INK, TEAL, AMBER, GRAY = "#173650","#007E76","#B75221","#566C80"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
    "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
    "axes.edgecolor":"#d6dfe5","axes.titleweight":"bold","axes.titlecolor":INK})


def save(fig, name):
    fig.savefig(O / (name+".png"), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def summarize():
    cm_rows, shifts, costs = [], [], []
    for root in (VAL, HOLD, TEST):
        times = obj(root/"costs.json")
        steps = times["steps"]
        costs.append(dict(split=root.name, samples=times["items"], seconds=times["wall_s"],
                     ms_per_item=times["wall_s"]*1000/times["items"], peak_mib=times["peak_mib"],
                     encoding_seconds=sum(v.get("encoding_seconds",0) for v in steps),
                     head_seconds=sum(v["seconds"] for v in steps if v["task"].startswith("forward"))))
        if root == TEST:
            continue
        truth = read(HOLD/"truth.csv" if root==HOLD else old(BASE,S[0]))
        ids = [v["guid"] for v in truth]
        y = np.array([L.index(v["truth"]) for v in truth])
        for k, records in obj(root/"confusions.json")["matrices"].items():
            for run, matrix in records.items():
                for label, counts in zip(L,matrix):
                    cm_rows.append(dict(split=root.name, model=k, run=run, truth=label,
                                        **dict(zip(L,counts))))
        for k in BOTH:
            probs = predictions(root,k,ids)
            h = np.array([probs[str(s)].argmax(1) for s in S])
            final = probs["ensemble"].argmax(1)
            unanimous = (h==h[0]).all(0)
            assert np.all(h[0,unanimous]==final[unanimous])
            for label, subset in [("all", y>=0), ("seed_disagreement", ~unanimous),
                                  ("unanimous", unanimous)]:
                count = int(subset.sum())
                correct = int((h[:,subset]==y[subset]).sum())
                after = int((final[subset]==y[subset]).sum())
                shifts.append(dict(split=root.name,model=k,subset=label,count=count,
                    seed_correct_total=correct,mean_correct=correct/3,ensemble_correct=after,
                    mean_accuracy=correct/(3*count),ensemble_accuracy=after/count))
    write(R/"confusions.csv",cm_rows)
    write(R/"ensemble_changes_by_seed_agreement.csv",shifts)
    write(R/"costs.csv",costs)
    dump(TEST/"counts.json",dict(Counter(r["tag"] for r in read(SUBMISSION))))
    for r in shifts:
        print(r)


def forest():
    fields = ["macro_f1","accuracy","positive_f1","negative_f1","neutral_f1",
              "neutral_precision","neutral_recall"]
    names = ["Macro-F1","Accuracy","Positive F1","Negative F1","Neutral F1",
             "Neutral precision","Neutral recall"]
    idx = {r["metric"]:r for r in read(HOLD/"intervals.csv")
           if r["comparison"]=="E10_1_minus_E8" and r["run"]=="ensemble"}
    fig, (a, table) = plt.subplots(1,2,figsize=(10.4,4.6),sharey=True,gridspec_kw={"width_ratios":[2,1]})
    fig.subplots_adjust(top=.78,wspace=.03,left=.18,right=.99,bottom=.18)
    a.set_yticks(range(len(names)),names[::-1])
    a.set_xlim(-14,27)
    a.set_ylim(-.58,len(names)-.4)
    a.xaxis.set_major_locator(MultipleLocator(5))
    a.grid(axis="x",alpha=.2)
    a.axvline(0,color=INK,lw=1,ls="--")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y",length=0)
    a.set_xlabel("E10_1 minus E8   (percentage points)")
    table.set_xlim(0,1)
    table.set_axis_off()
    for i,f in enumerate(fields[::-1]):
        v,lo,hi = [float(idx[f][q])*100 for q in ("estimate","lower","upper")]
        c = TEAL if f=="macro_f1" else GRAY
        a.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt="o",color=c,capsize=4,lw=2)
        table.text(.03,i,f"{v:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]",fontfamily="monospace",va="center",
                   color=c,weight="bold" if f=="macro_f1" else "normal")
    n = obj(HOLD/"bootstrap.json")
    fig.text(.035,.92,"Frozen ensembles on the independent holdout",fontsize=15,weight="bold")
    fig.text(.035,.85,f'{n["samples"]} items   /   {n["groups"]} groups   /   {n["draws"]:,} paired draws   /   95% percentile intervals')
    save(fig,"paired_holdout")


def matrices():
    cm = obj(HOLD/"confusions.json")["matrices"]
    fig,axes = plt.subplots(1,2,figsize=(8.6,4.3),layout="constrained")
    for a,k in zip(axes,[BASE,FINAL]):
        counts = np.array(cm[k]["ensemble"])
        rates = counts/counts.sum(1,keepdims=True)
        a.imshow(rates,cmap="Blues",vmin=0,vmax=1)
        for i,j in np.ndindex(counts.shape):
            a.text(j,i,f"{counts[i,j]}\n{rates[i,j]:.1%}",va="center",ha="center",
                   color="white" if rates[i,j]>.55 else INK)
        a.set(xticks=range(3),yticks=range(3),xticklabels=L,yticklabels=L,xlabel="Predicted",title=k+"   /   ensemble")
        a.tick_params(length=0)
    axes[0].set_ylabel("True class")
    fig.suptitle("Independent holdout   •   counts and within-class rates",fontweight="bold")
    save(fig,"confusions")


def ablation():
    vals = {(r["model"],r["run"]): r for r in read(VAL/"metrics.csv")}
    fig,axes = plt.subplots(1,3,figsize=(11,3.6),sharey=True,layout="constrained")
    for a,f,caption in zip(axes,["accuracy","macro_f1","neutral_f1"],["Accuracy","Macro-F1","Neutral F1"]):
        for i,k in enumerate([FINAL,FINAL+"_text",FINAL+"_image"]):
            seeds = [100*float(vals[k,str(s)][f]) for s in S]
            assembly = 100*float(vals[k,"ensemble"][f])
            a.scatter(i+np.array([-.08,0,.08]),seeds,color=GRAY,alpha=.8,s=25)
            a.scatter(i+.19,assembly,marker="D",color=TEAL,s=45)
            a.text(i+.10,max(max(seeds),assembly)+3,f"{assembly:.2f}",color=TEAL,ha="center",fontsize=9)
        a.set(xticks=range(3),xticklabels=["Full","Text only","Image only"],ylim=(10,90),
              xlim=(-.45,2.52),title=caption)
        a.grid(axis="y",alpha=.2)
        a.set_axisbelow(True)
    axes[0].set_ylabel("Score (%)")
    fig.suptitle("Internal E10_1 ablation   /   dots = seeds 17, 73, 101   •   diamonds = probability average",
                 fontweight="bold")
    save(fig,"ablation")


if __name__=="__main__":
    verify_lock()
    O.mkdir(exist_ok=True)
    summarize()
    forest()
    matrices()
    ablation()
