"""Reload saved states without optimization, then test the fixed E11 interventions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train42 import (C,K,R,setup,inputs,Prefix,run,restore,torch,read,table,obj,sha,Fusion,
                     predict,permute,tick,report,LABELS)
from src.features import source
from src.phase41 import R as PREV


@torch.inference_mode()
def diagnose(key,seed,spec,dataset):
    ids,n,y,xs,_,_=dataset
    val=ids[n:]
    head=Fusion("E8",C["dropout"]).cuda()
    restore(K/f"{key}_{seed}.pt",head,None,ids)
    head.eval()
    d=R/key/f"seed{seed}"/"diagnostics"
    d.mkdir(exist_ok=True)
    x=[a[n:] for a in xs]
    images={g:sha(source("E3",g).read_bytes()) for g in val}
    byid={g:i for i,g in enumerate(val)}
    mapping=read(PREV/"permutations.csv")
    tests={"text_0":None,"image_0":None}
    for rep in sorted(set(int(r["seed"]) for r in mapping)):
        rows=[r for r in mapping if int(r["seed"])==rep]
        assert [r["guid"] for r in rows]==val and {r["image_guid"] for r in rows}==set(val)
        assert all(images[r["guid"]]!=images[r["image_guid"]] for r in rows)
        tests[f"perm_{rep}"]=torch.tensor([byid[r["image_guid"]] for r in rows],device="cuda")
    assert len(tests)==12
    timings=[]
    for name,idx in tests.items():
        before=tick()
        z=permute(x,idx) if idx is not None else x
        p=torch.cat([predict(head,[a[lo:lo+128] for a in z],name.split("_")[0])[0]
                     for lo in range(0,len(val),128)]).softmax(-1)
        elapsed=tick()-before
        (d/name).mkdir(exist_ok=True)
        scores=report(d/name,val,y[n:].cpu(),p.cpu())
        timings.append(dict(mode=name,seconds=elapsed,**scores))
    table(d/"metrics.csv",timings)


if __name__=="__main__":
    setup()
    dataset=inputs()
    checks=[]
    for family in list(C["search"])+["E13"]:
        file=R/f"{family}_selection.json"
        if not file.exists():
            if family=="E13":
                continue
            raise FileNotFoundError(file)
        for item in obj(file)["screen"]:
            key=item["key"]
            spec={k:item[k] for k in ("mask","power","side","block_lr") if k in item}
            prefix=Prefix(spec["side"],dataset[0],dataset[4],dataset[5]) if "side" in spec else None
            for path in sorted((R/key).glob("seed*/run.json")):
                seed=obj(path)["seed"]
                checks.append(run(key,spec,seed,dataset,prefix,verify_only=True))
                if family=="E11" and seed in C["seeds"]:
                    assert not prefix
                    diagnose(key,seed,spec,dataset)
            del prefix
            torch.cuda.empty_cache()
            print(key,len(checks),"restored",flush=True)
    table(R/"restored.csv",checks)
