"""Group-paired intervals for fixed predictions, averaging repeated interventions."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
from audit41 import C,L,S,ids,R,OLD,read,write,rows,probs,np
from collections import defaultdict

names=["acc","macro_f1","positive_f1","negative_f1","neutral_f1","true_p","flip","image_weight"]
group={r["guid"]:r["train_group"] for r in read(OLD.parent/"data/processed/groups.csv") if r["split"]=="inner_val"}
assert group.keys()==set(ids)
g,mapid=np.unique([group[i] for i in ids],return_inverse=True)
y=np.array([L.index(r["truth"]) for r in rows("E1",17)])
N=len(ids)


def values(d,ref):
    assert [r["guid"] for r in d]==ids
    assert [r["truth"] for r in d]==[L[j] for j in y]
    p=probs(d)
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    h=p.argmax(1)
    w=np.array([float(r.get("image_weight") or "nan") for r in d])
    return h,p[np.arange(N),y],(h!=ref).astype(float),w


def score(h,t,f,w,weights):
    aggregate=np.zeros((len(g),12))
    np.add.at(aggregate,(mapid,3*y+h),1)
    np.add.at(aggregate[:,9:],mapid,np.column_stack([t,f,w]))
    result=weights@aggregate
    cm=result[:,:9].reshape(-1,3,3)
    totals=cm.sum((1,2))
    tp=np.diagonal(cm,axis1=1,axis2=2)
    f1=2*tp/np.maximum(cm.sum(1)+cm.sum(2),1)
    return np.column_stack((tp.sum(1)/totals,f1.mean(1),f1,result[:,9:]/totals[:,None]))


def tidy(d):
    return {k:"" if isinstance(v,float) and not np.isfinite(v) else v for k,v in d.items()}


def main():
    rng=np.random.default_rng(C["bootstrap_seed"])
    weights=np.vstack([np.ones(len(g)),rng.multinomial(len(g),np.full(len(g),1/len(g)),size=C["bootstrap"])])
    records,summary,paired,per_seed=[],[],[],[]
    for key in ["E8","E9"]:
        scores=defaultdict(list)
        for s in S:
            folder=R/key/f"seed{s}"/"interventions"
            files=sorted(folder.glob("*.csv"))
            if key=="E8":
                files.append(R/"uniform"/"E8"/f"seed{s}"/"predictions.csv")
            ref=probs(read(folder/"full_0.csv")).argmax(1)
            each=defaultdict(list)
            source=values(read(folder/"full_0.csv"),ref)
            small=[]
            for path in files:
                mode,rep=path.stem.split("_") if path.parent==folder else ("uniform","0")
                v=values(read(path),ref)
                at=score(*v,weights)
                each[mode].append(at)
                records.append(tidy(dict(key=key,seed=s,mode=mode,repeat=rep,**dict(zip(names,at[0])))))
                for i,guid in enumerate(ids):
                    small.append(tidy(dict(guid=guid,mode=mode,repeat=rep,true_drop=source[1][i]-v[1][i],
                                          flipped=int(v[2][i]),weight_change=v[3][i]-source[3][i])))
            write(f"{key}/seed{s}/deltas.csv",small)
            for m,arrays in each.items():
                avg=np.mean(arrays,axis=0)
                scores[m].append(avg)
                per_seed.append(tidy(dict(key=key,seed=s,mode=m,**dict(zip(names,avg[0])))))
        means={k:np.mean(v,axis=0) for k,v in scores.items()}
        for m,val in means.items():
            row=dict(key=key,mode=m)
            for j,f in enumerate(names):
                row[f]=val[0,j]
                row[f+"_sd"]=np.std([a[0,j] for a in scores[m]],ddof=1)
                row[f+"_change"]=val[0,j]-means["full"][0,j]
            summary.append(tidy(row))
        for a,b in [(m,"full") for m in means if m!="full"]+[("high","low"),("high","random"),("low","random")]:
            for j,f in enumerate(names):
                dif=means[a][:,j]-means[b][:,j]
                if not np.isfinite(dif[0]):
                    continue
                lo,hi=np.quantile(dif[1:],[.025,.975])
                paired.append(dict(key=key,a=a,b=b,metric=f,delta=dif[0],lo=lo,hi=hi,groups=len(g),draws=C["bootstrap"]))
    for name,d in zip(("metrics","summary","paired","seed_means"),(records,summary,paired,per_seed)):
        write(name+".csv",d)
    for r in summary:
        print(r["key"],r["mode"],*[round(100*r[k],3) for k in names[:-1]],r["image_weight"])
    for r in paired:
        if r["metric"] in ["true_p","macro_f1"] and (r["a"] in ("high","uniform","equal")):
            print(*[r[k] for k in ("key","a","b","metric")],*[round(r[k]*100,3) for k in ("delta","lo","hi")])


if __name__=="__main__":
    main()
