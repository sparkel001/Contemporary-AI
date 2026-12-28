from review42 import *
from collections import Counter


def main():
    g,w=bootstrap()
    paired=[]
    for k in ("E8","E9"):
        diffs=[]
        for s in S:
            folder=P4/k/f"seed{s}"/"interventions"
            text=stats(pred(folder/"text_0.csv"),g,w)[1][:,0]
            files=sorted(folder.glob("perm_*.csv"))
            assert len(files)==10
            shuffled=np.mean([stats(pred(p),g,w)[1][:,0] for p in files],axis=0)
            diffs.append(shuffled-text)
        delta=np.mean(diffs,axis=0)
        lo,hi=np.quantile(delta[1:],[.025,.975])
        paired.append(dict(model=k,perm_minus_text=delta[0],lo=lo,hi=hi,**{f"seed{s}":d[0] for s,d in zip(S,diffs)}))
    write(R/"independent_pairs.csv",paired)
    mistakes=[]
    across=[]
    for s in S:
        a,b,p=[pred(old(k,s)) for k in ("E1","E3","E8")]
        h=p.argmax(1)
        bad=(y==2)&(h!=2)
        across.append(bad)
        for j in np.flatnonzero(bad&(p.max(1)>=C["coverage"])):
            mistakes.append(dict(seed=s,guid=ids[j],predicted=L[h[j]],confidence=p[j,h[j]],
                                  both_wrong=int(a[j].argmax()!=2 and b[j].argmax()!=2)))
    write(R/"neutral_high.csv",mistakes)
    info=dict(total=len(mistakes),unique=len(set(r["guid"] for r in mistakes)),
              predictions=Counter(r["predicted"] for r in mistakes),both_wrong=sum(r["both_wrong"] for r in mistakes),
              neutral=int((y==2).sum()),always_wrong=int(np.all(across,axis=0).sum()))
    (R/"neutral_audit.json").write_text(json.dumps(info,indent=2))
    print(paired,info)


if __name__=="__main__":
    main()
