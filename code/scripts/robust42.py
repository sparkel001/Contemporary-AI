from review42 import *


def main():
    g,w=bootstrap()
    each,summary,paired=[],[],[]
    estimates={}
    for key in ["E8","E11_0","E11_1"]:
        for mode in ["full","text","image","perm"]:
            seedvalues=[]
            for s in S:
                base=R/key/f"seed{s}"
                if mode=="full":
                    paths=[old("E8",s) if key=="E8" else base/"predictions.csv"]
                elif key=="E8":
                    paths=sorted((P4/key/f"seed{s}"/"interventions").glob(f"{mode}_*.csv"))
                else:
                    paths=sorted((base/"diagnostics").glob(f"{mode}_*/predictions.csv"))
                assert len(paths)==(10 if mode=="perm" else 1)
                trials=[]
                for path in paths:
                    names,d=stats(pred(path),g,w)
                    trials.append(d)
                    each.append(dict(key=key,mode=mode,seed=s,source=path.as_posix(),**dict(zip(names,d[0]))))
                seedvalues.append(np.mean(trials,0))
            estimates[key,mode]=avg=np.mean(seedvalues,0)
            summary.append(dict(key=key,mode=mode,**dict(zip(names,avg[0])),
                                macro_sd=np.std([d[0,0] for d in seedvalues],ddof=1),
                                vs_full=avg[0,0]-estimates[key,"full"][0,0]))
            if key!="E8":
                delta=avg-estimates["E8",mode]
                for j,name in enumerate(names):
                    lo,hi=np.quantile(delta[1:,j],[.025,.975])
                    paired.append(dict(key=key,mode=mode,metric=name,delta=delta[0,j],lo=lo,hi=hi))
    write(R/"diagnostics.csv",each)
    write(R/"robustness.csv",summary)
    write(R/"robustness_intervals.csv",paired)
    for r in summary:
        print(r["key"],r["mode"],*[round(100*r[f],3) for f in ("macro_f1","accuracy","neutral_f1")])


if __name__=="__main__":
    main()
