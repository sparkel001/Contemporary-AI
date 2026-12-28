"""Post-selection matched controls. Never overwrite or reselect primary runs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.phase3 import C, ROOT, OUT, obj, data, pooled, sequences, train, table, torch


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids,n,y = data()
    y = y.cuda()
    xs = []
    meta = {k:obj(OUT/k/"features.json") for k in ("E1","E3")}
    for k in ("E1","E3"):
        x,_ = pooled(k,ids)
        xs.append(((x-x[:n].mean(0))/x[:n].std(0,unbiased=False).clamp_min(1e-6)).cuda())
    results = []
    for a,b in [("E4","E7"),("E8","E9")]:
        if a=="E8":
            t,mask = sequences("E1",ids,meta["E1"])
            v,_ = sequences("E3",ids,meta["E3"])
            xs.extend([t.cuda(),v.cuda(),mask.cuda()])
        for key,donor in [(a,b),(b,a)]:
            ref = obj(ROOT/donor/"summary.json")["selected"]
            params = {f:ref[f] for f in ("lr","dropout")}
            for seed in C["repeat"]:
                new = train(key,xs,y,n,params,seed,f"control{seed}",ids,meta)
                other = obj(ROOT/donor/f"seed{seed}"/"run.json")
                l,r = (new,other) if key==a else (other,new)
                results.append(dict(comparison=b+"-"+a,config_from=donor,seed=seed,**params,
                                    control_model=key,train_s=new["train_s"],base_f1=l["macro_f1"],
                                    gated_f1=r["macro_f1"],delta_f1=r["macro_f1"]-l["macro_f1"],
                                    delta_acc=r["acc"]-l["acc"]))
    table(ROOT/"controls.csv",results)


if __name__=="__main__":
    main()
