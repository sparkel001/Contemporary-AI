"""Validated frozen-head interventions and aligned pixel-space occlusion."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from src.phase41 import (C,S,KEYS,CK,R,OLD,setup,inputs,restore,verify,obj,read,
                         sha,dump,table,torch,np,LABELS)
from src.features import source,load,CFG
from src.fusion import interact


def predict(model,x,mode):
    if mode=="text" or mode=="image":
        # Completely bypass absent projections, local paths, auxiliary heads and gate.
        z=model.text(x[0]) if mode=="text" else model.image(x[1])
        pair=[z,torch.zeros_like(z)]
        return model.head(torch.cat(pair if mode=="text" else pair[::-1],1)),None,None
    if mode=="equal":
        ct,cv,*_=interact(model.tokens(x[2].float()),model.patches(x[3].float()),x[4])
        logits=model.head(torch.cat([model.text(x[0])+ct,model.image(x[1])+cv],1))
        return logits,logits.new_full((len(logits),1),.5),None
    out=model(*x,return_maps=mode=="full")
    weights=None
    if mode=="full":
        weights=out["text_to_patch"].sum(1)/x[4].sum(1,keepdim=True)
    return out["logits"],out.get("image_weight"),weights


def perms(ids):
    hashes=np.array([sha(source("E3",g).read_bytes()) for g in ids])
    result={}
    for seed in C["permutations"]:
        rng=np.random.default_rng(seed)
        for _ in range(10000):
            idx=rng.permutation(len(ids))
            if np.all(hashes[idx]!=hashes):
                result[seed]=idx
                break
        else:
            raise RuntimeError("no valid derangement")
    return result


def permute(x,index):
    return [x[0],x[1][index],x[2],x[3][index],x[4]]


def regions(weights,order,seed):
    count=C["patches"]
    if order=="random":
        return np.random.default_rng(seed).random(weights.shape).argsort(1)[:,:count]
    return np.argsort(-weights if order=="high" else weights,axis=1,kind="stable")[:,:count]


def occlude(pixels,indices):
    # CLIP channel mean is zero after normalisation. One 32 x 32 cell per ViT patch.
    z=torch.zeros((len(indices),49),device=pixels.device,dtype=torch.bool)
    z.scatter_(1,torch.as_tensor(indices.copy(),device=pixels.device),True)
    grid=z.reshape(-1,1,7,7).repeat_interleave(32,2).repeat_interleave(32,3)
    return pixels.masked_fill(grid,0)


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def main():
    setup()
    verify()
    ids,n,labels,all_x,meta,stats=inputs()
    ids,y=ids[n:],labels[n:].cpu().numpy()
    x=[v[n:].clone() for v in all_x]
    del all_x
    models={(k,s):restore(k,s) for k in KEYS for s in S}
    timing=[]
    def timed(tag,fn):
        torch.cuda.reset_peak_memory_stats()
        start=tick()
        result=fn()
        timing.append(dict(task=tag,seconds=tick()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20))
        return result
    def score(k,s,mode,repeat,z):
        def forward():
            batches=[]
            for i in range(0,len(ids),128):
                batches.append(predict(models[k,s],[v[i:i+128] for v in z],mode))
            return [torch.cat(a) if a[0] is not None else None for a in zip(*batches)]
        logits,w,a=timed(f"{k}_{s}_{mode}_{repeat}",forward)
        p=logits.softmax(-1).cpu().numpy()
        assert np.isfinite(p).all()
        h=p.argmax(1)
        if mode=="full":
            base=read(OLD/k/f"seed{s}"/"predictions.csv")
            np.testing.assert_allclose(p,[[float(r[l]) for l in LABELS] for r in base],atol=1e-6,rtol=0)
        rows=[dict(guid=g,truth=LABELS[y[i]],prediction=LABELS[h[i]],true_p=p[i,y[i]],
                   image_weight="" if w is None else float(weight),**dict(zip(LABELS,p[i].tolist())))
              for i,(g,weight) in enumerate(zip(ids,[None]*len(ids) if w is None else w.flatten().cpu().tolist()))]
        folder=R/k/f"seed{s}"/"interventions"
        folder.mkdir(exist_ok=True)
        table(folder/f"{mode}_{repeat}.csv",rows)
        return None if a is None else a.cpu().numpy()

    shifts=perms(ids)
    table(R/"permutations.csv",[dict(seed=seed,guid=g,image_guid=ids[j]) for seed,idx in shifts.items()
                               for g,j in zip(ids,idx)])
    att={}
    for k,s in models:
        a=att[k,s]=score(k,s,"full",0,x)
        np.testing.assert_allclose(a.sum(1),1,atol=1e-6)
        assert a.shape==(len(ids),49)
        table(R/k/f"seed{s}"/"attention.csv",
              [dict(guid=g,**{f"p{j}":float(v) for j,v in enumerate(a[i])}) for i,g in enumerate(ids)])
        for mode in ["text","image"]+(["equal"] if k=="E9" else []):
            score(k,s,mode,0,x)
        for seed,idx in shifts.items():
            score(k,s,"perm",seed,permute(x,torch.as_tensor(idx,device="cuda")))
        print(k,s,"ablations and swaps verified",flush=True)
    folder=Path("cache/models/E3")/CFG["models"]["E3"][1]
    for f,h in meta["E3"]["spec"]["model_files"].items():
        assert sha((folder/f).read_bytes())==h
    vision,proc=timed("load_clip",lambda:load("E3",folder))
    def pixels():
        images=[]
        for g in ids:
            with Image.open(source("E3",g)) as im:
                images.append(im.convert("RGB"))
        return torch.cat([proc(images=images[i:i+32],return_tensors="pt").pixel_values
                          for i in range(0,len(ids),32)]).cuda()
    px=timed("pixels",pixels)
    assert px.shape==(len(ids),3,224,224)
    torch.save(dict(ids=ids,px=px.cpu(),mean=proc.image_mean,sd=proc.image_std),CK/"aligned.pt")
    mu,sd=stats["E3"]
    def reencode(block):
        vecs,patches=[],[]
        for b in block.split(32):
            out=vision(pixel_values=b)
            vecs.append(out.image_embeds.cpu())
            patches.append(out.last_hidden_state[:,1:].half())
        return [x[0],((torch.cat(vecs)-mu)/sd).cuda(),x[2],torch.cat(patches),x[4]]
    original=timed("original_clip",lambda:reencode(px))
    torch.testing.assert_close(original[1],x[1],atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(original[3],x[3])
    masks=[]
    def block(mode,rep,which,tag):
        masks.extend(dict(mode=mode,repeat=rep,owner=tag,guid=g,patches=" ".join(map(str,idx)))
                     for g,idx in zip(ids,which))
        return timed(f"clip_{mode}_{rep}_{tag}",lambda:reencode(occlude(px,which)))
    for seed in C["random_masks"]:
        z=block("random",seed,regions(a,"random",seed),"shared")
        for k,s in models:
            score(k,s,"random",seed,z)
        print("random",seed,flush=True)
    for k,s in models:
        for mode in ("high","low"):
            z=block(mode,0,regions(att[k,s],mode,0),f"{k}_{s}")
            score(k,s,mode,0,z)
        print("occluded",k,s,flush=True)
    table(R/"masks.csv",masks)
    table(R/"costs.csv",timing)
    dump(R/"clip_check.json",dict(n=len(ids),passes=1+len(C["random_masks"])+2*len(models),
        global_diff=(original[1]-x[1]).abs().max().item(),patch_diff=(original[3]-x[3]).abs().max().item(),
        fill_rgb=proc.image_mean,normalization_sd=proc.image_std))
    assert not any(p.grad is not None or p.requires_grad for p in vision.parameters())


if __name__=="__main__":
    main()
