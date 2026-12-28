"""Paired brightness study. Run after E10_1; write only new experiment directories."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import train42 as t
from src.features import source,load,CFG
from PIL import Image,ImageEnhance
import torch,numpy as np

@torch.no_grad()
def variants(ids,stats):
    start=time.perf_counter()
    model,processor=load("E3",Path("cache/models/E3")/CFG["models"]["E3"][1])
    factors=np.random.default_rng(2026).choice([.9,1.1],len(ids))
    t.table(t.R/"factors.csv",[dict(guid=g,factor=f) for g,f in zip(ids,factors)])
    glob,patch=[],[]
    for i in range(0,len(ids),32):
        imgs=[]
        for j,g in enumerate(ids[i:i+32],i):
            with Image.open(source("E3",g)) as im:
                imgs.append(ImageEnhance.Brightness(im.convert("RGB")).enhance(factors[j]))
        out=model(**processor(images=imgs,return_tensors="pt").to("cuda"))
        glob.append(out.image_embeds.cpu())
        patch.append(out.last_hidden_state[:,1:].half())
    mu,sd=stats["E3"]
    v=((torch.cat(glob)-mu)/sd).cuda()
    p=torch.cat(patch)
    assert p.shape==(2720,49,768) and torch.isfinite(v).all() and torch.isfinite(p).all()
    t.dump(t.R/"encoder.json",dict(seconds=t.tick()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20))
    return v,p

def main():
    t.setup()
    data=t.inputs()
    ids,n,y,xs,meta,stats=data
    assert n==2720 and len(ids)==3199
    t.R=Path("brightness_results")
    t.R.mkdir(exist_ok=False)
    t.K=Path("cache/brightness")
    t.K.mkdir(exist_ok=True)
    v,p=variants(ids[:n],stats)
    original=t.sample
    for seed in (17,73,101):
        gen=torch.Generator().manual_seed(50000+seed)
        counts=[]
        def sample(xs,idx,prefix=None,training=False):
            x=original(xs,idx,prefix,training)
            if training:
                mask=torch.rand(len(idx),generator=gen)<.5
                counts.append(dict(batch=len(counts),n=len(idx),augmented=int(mask.sum())))
                mask=mask.cuda()
                x[1][mask]=v[idx[mask]]
                x[3][mask]=p[idx[mask]]
            return x
        t.sample=sample
        record=t.run("bright",{"power":1},seed,data,None)
        assert sum(r["n"] for r in counts)==record["epochs"]*n
        t.table(t.R/f"mix{seed}.csv",counts)
    t.sample=original

if __name__=="__main__":
    main()

