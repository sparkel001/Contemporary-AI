"""Reuse the exact phase 3 optimizer, scheduler-free epoch loop and selection rule."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.phase41 import (Fusion,Uniform,setup,inputs,KEYS,S,R,OLD,obj,dump,table,sha,
                         checkpoint,read,verify,LABELS,torch,np)
from scripts import phase3


def main(uniform):
    setup()
    if uniform:
        verify()
    ids,n,y,xs,meta,_ = inputs()
    report = []
    # Redirect only this process's Phase 3 training outputs.
    for key in ('E1','E3'):
        dump(R/f'{key}_local.json',obj(OLD/f'{key}_local.json'))
    phase3.ROOT = R
    for k in (["E8"] if uniform else KEYS):
        name = "uniform" if uniform else k
        selected = obj(OLD/k/"summary.json")["selected"]
        params = {p:selected[p] for p in ("lr","dropout")}
        for seed in S:
            class SaveBest(Uniform if uniform else Fusion):
                def load_state_dict(self,state,*args,**kwargs):
                    out = super().load_state_dict(state,*args,**kwargs)
                    torch.save(dict(state=state,model=name,seed=seed,params=params,
                                    config=phase3.C),checkpoint(name,seed))
                    return out
            phase3.Fusion = SaveBest
            run = phase3.train(k,xs,y,n,params,seed,f"seed{seed}",ids,meta)
            folder = R/k/f"seed{seed}"
            if uniform:
                run["model"]="uniform"
                dump(folder/"run.json",run)
                continue
            orig = OLD/k/f"seed{seed}"
            old = obj(orig/"run.json")
            ref = {r["guid"]:r for r in read(orig/"predictions.csv")}
            current = read(folder/"predictions.csv")
            assert [r["guid"] for r in current]==ids[n:] and set(ref)==set(ids[n:])
            errors = []
            for row in current:
                g = row["guid"]
                baseline = ref[g]
                assert baseline["truth"]==row["truth"]
                diffs = {l:abs(float(row[l])-float(baseline[l])) for l in LABELS}
                errors.append(dict(guid=g,**diffs,max_abs=max(diffs.values()),
                                   changed=int(row["prediction"]!=baseline["prediction"])))
            table(folder/"errors.csv",errors)
            report.append(dict(key=k,seed=seed,sha256=sha(checkpoint(k,seed).read_bytes()),
                               max_abs=max(e["max_abs"] for e in errors),
                               changed=sum(e["changed"] for e in errors),epoch=run["epoch"],
                               previous_epoch=old["epoch"],params=params,
                               differences={f:abs(run[f]-old[f]) for f in ("macro_f1","acc","loss","objective")}))
    if not uniform:
        ok = all(r["epoch"]==r["previous_epoch"] and r["max_abs"]<=1e-6 and not r["changed"]
                 and max(r["differences"].values())<=1e-6 for r in report)
        dump(R/"restoration.json",dict(passed=ok,models=report))
        verify()
        print("Restoration verified",max(r["max_abs"] for r in report))


if __name__=="__main__":
    # Uniform control uses a separate root, including its own training logs.
    if "--uniform" in sys.argv:
        R = R/"uniform"
        R.mkdir(exist_ok=True)
    main("--uniform" in sys.argv)
