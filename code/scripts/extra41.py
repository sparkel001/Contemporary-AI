"""Aggregate observed overhead and high-confidence strata, retaining denominators."""
from audit41 import R,read,write,np,S,L
import json


def main():
    cost=read(R/"costs.csv")
    out=[]
    for key in ("E8","E9","uniform/E8"):
        runs=[json.loads((R/key/f"seed{s}/run.json").read_text()) for s in S]
        out.append(dict(task=key+"_training",count=len(runs),seconds=sum(r["train_s"] for r in runs),
                        peak_mib=max(r["peak_mib"] for r in runs),params=runs[0]["total"],
                        trainable=runs[0]["trainable"],head_ms_mean=np.mean([r["head_ms"] for r in runs])))
    for task in ("E8_","E9_","clip_","original_clip","load_clip","pixels"):
        part=[r for r in cost if r["task"].startswith(task)]
        out.append(dict(task=task,count=len(part),seconds=sum(float(r["seconds"]) for r in part),
                        peak_mib=max(float(r["peak_mib"]) for r in part)))
    write("cost_summary.csv",out)
    high=read(R/"high.csv")
    strata=[]
    for k in sorted(set(r["key"] for r in high)):
        for label in L+["all"]:
            for dis in ("0","1","all"):
                part=[r for r in high if r["key"]==k and (label=="all" or label==r["label"])
                      and (dis=="all" or dis==r["disagree"])]
                n=sum(int(r["n"]) for r in part)
                bad=sum(int(r["errors"]) for r in part)
                strata.append(dict(key=k,label=label,disagree=dis,n=n,errors=bad,risk=bad/n if n else ""))
    write("high_totals.csv",strata)
    gate=[]
    for s in S:
        d=read(R/"E9"/f"seed{s}"/"deltas.csv")
        for m in ("perm","high","low","random","equal"):
            w=np.array([float(r["weight_change"]) for r in d if r["mode"]==m])
            gate.append(dict(seed=s,mode=m,mean=w.mean(),mean_absolute=np.abs(w).mean(),increased=(w>0).mean()))
    write("gate_change.csv",gate)


if __name__=="__main__":
    main()
