"""Controlled E8 variants. Training does not read any error analysis files."""
import sys,time,copy,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.phase41 import inputs,setup,read,table,dump,obj,sha,LABELS,Fusion,torch,np
from src.prefix42 import K,R,get_model,block_name
from src.fusion import interact
from scripts.phase2 import metrics,rank,report
from scripts.intervene41 import predict,permute
import torch.nn.functional as F

C=obj(Path("configs/phase4_2.json"))


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda:f.read(2**20),b""):
            h.update(data)
    return h.hexdigest()


def weights(y,power):
    counts=y.bincount(minlength=3).float()
    a=counts.pow(-power)
    return a*counts.sum()/(a@counts)


def masks(draw,p):
    # 1: text only. 2: image only. 0: both.
    return (draw<p).long()+(draw<p/2).long()


def masked_forward(model,x,mode):
    text,image,tok,patch,valid=x
    keep_t=(mode!=2)[:,None]
    keep_i=(mode!=1)[:,None]
    both=(mode==0)[:,None]
    t=model.text(text.masked_fill(~keep_t,0)).masked_fill(~keep_t,0)
    v=model.image(image.masked_fill(~keep_i,0)).masked_fill(~keep_i,0)
    # A finite dummy row for single-modality items, discarded before the classifier.
    tokens=model.tokens(tok.float().masked_fill(~both[:,:,None],0))
    patches=model.patches(patch.float().masked_fill(~both[:,:,None],0))
    ct,cv,*_=interact(tokens,patches,valid|~both)
    z=torch.cat([t+ct.masked_fill(~both,0),v+cv.masked_fill(~both,0)],1)
    return model.head(z),model.aux_t(t),model.aux_v(v)


class Prefix:
    def __init__(self,side,ids,meta,stats):
        key="E1" if side=="T" else "E3"
        path=K/f"{side}.pt"
        info=obj(R/f"prefix_{side}.json")
        assert digest(path)==info["sha256"]
        buf=torch.load(path,map_location="cpu",weights_only=True)
        assert buf["ids"]==ids and buf["signature"]==meta[key]["signature"]
        self.hidden=buf["hidden"].cuda()
        self.visible=buf["visible"].cuda()
        self.mu,self.sd=[a.cuda() for a in stats[key]]
        self.side=side
        self.encoder,_,self.block=get_model(side)
        self.block.requires_grad_(True)
        self.prefix=block_name(side)
        self.initial=copy.deepcopy(self.block.state_dict())
        self.frozen=[(p,p._version) for p in self.encoder.parameters() if not p.requires_grad]
        self.names=[k for k,p in self.encoder.named_parameters() if p.requires_grad]
        assert self.names and all(k.startswith(self.prefix+".") for k in self.names)

    def check(self):
        assert all(not p.requires_grad and p.grad is None and p._version==v for p,v in self.frozen)

    def apply(self,x,idx,train):
        z=self.hidden.index_select(0,idx)
        attention=self.visible.index_select(0,idx)[:,None,None,:] if self.side=="T" else None
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=train):
            h=self.block(z,attention_mask=attention)
        h=h.float()
        if self.side=="T":
            valid=x[4]
            pooled=(h*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
            x[0]=(pooled-self.mu)/self.sd
            x[2]=h.half()
        else:
            pooled=self.encoder.visual_projection(self.encoder.vision_model.post_layernorm(h[:,0]))
            x[1]=(pooled-self.mu)/self.sd
            x[3]=h[:,1:].half()
        return x


def norm(params):
    return float(torch.stack([p.detach().float().square().sum() for p in params]).sum().sqrt())


def change(block):
    return norm(p-block.initial[k] for k,p in block.block.named_parameters())


def sample(xs,idx,prefix=None,training=False):
    x=[a.index_select(0,idx) for a in xs]
    return prefix.apply(x,idx,training) if prefix else x


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def evaluate(head,prefix,xs,y,lo,hi):
    head.eval()
    if prefix:
        prefix.block.eval()
    scores=[]
    for j in range(lo,hi,64 if prefix else 128):
        end=min(hi,j+(64 if prefix else 128))
        idx=torch.arange(j,end,device="cuda")
        out=head(*sample(xs,idx,prefix))
        scores.append(out["logits"])
    z=torch.cat(scores)
    m=metrics(y[lo:hi].cpu(),z.cpu())[0]
    return dict(**m,loss=F.cross_entropy(z,y[lo:hi]).item()),z.softmax(1)


def restore(path,head,prefix,ids):
    blob=torch.load(path,map_location="cpu",weights_only=True)
    assert blob["manifest"]==sha(" ".join(ids).encode())
    head.load_state_dict(blob["head"])
    if prefix:
        assert blob["spec"]["side"]==prefix.side
        prefix.block.load_state_dict(blob["block"])
    return blob


def run(key,spec,seed,dataset,prefix,verify_only=False):
    ids,n,y,xs,meta,stats=dataset
    folder=R/key/f"seed{seed}"
    folder.mkdir(exist_ok=True,parents=True)
    path=K/f"{key}_{seed}.pt"
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    head=Fusion("E8",C["dropout"]).cuda()
    if verify_only:
        info=obj(folder/"run.json")
        assert digest(path)==info["sha256"]
        restore(path,head,prefix,ids)
        _,p=evaluate(head,prefix,xs,y,n,len(ids))
        saved=read(folder/"predictions.csv")
        assert [r["guid"] for r in saved]==ids[n:]
        err=np.abs(p.cpu().numpy()-np.array([[float(r[l]) for l in LABELS] for r in saved]))
        assert err.max()<=1e-6
        return dict(key=key,seed=seed,max_error=float(err.max()),sha256=info["sha256"])
    order=torch.Generator().manual_seed(seed)
    missing=torch.Generator().manual_seed(10000+seed)
    groups=[dict(params=head.parameters(),lr=C["lr"])]
    if prefix:
        prefix.block.load_state_dict(prefix.initial)
        groups.append(dict(params=prefix.block.parameters(),lr=spec["block_lr"]))
    opt=torch.optim.AdamW(groups,weight_decay=C["wd"])
    w=weights(y[:n],spec.get("power",0))
    micro=C["micro"] if prefix else C["batch"]
    history=[]
    evidence=[]
    best=None
    start=tick()
    for epoch in range(1,C["epochs"]+1):
        epoch_start=tick()
        head.train()
        if prefix:
            prefix.block.train()
        shuffled=torch.randperm(n,generator=order).cuda()
        modes=masks(torch.rand(n,generator=missing),spec.get("mask",0)).cuda()
        train_loss=torch.zeros((),device="cuda")
        for step,batch in enumerate(shuffled.split(C["batch"])):
            opt.zero_grad(set_to_none=True)
            denom=w[y[batch]].sum()
            for idx in batch.split(micro):
                x=sample(xs,idx,prefix,True)
                mode=modes[idx]
                if "mask" in spec:
                    output=masked_forward(head,x,mode)
                else:
                    out=head(*x)
                    output=(out["logits"],out["aux_t"],out["aux_v"])
                target=y[idx]
                # Batch-level denominators keep gradient accumulation equivalent.
                z,t,v=output
                main=(F.cross_entropy(z,target,reduction="none")*w[target]).sum()/denom
                a,b=(mode!=2).float(),(mode!=1).float()
                aux=(a*F.cross_entropy(t,target,reduction="none")+b*F.cross_entropy(v,target,reduction="none"))/(a+b)
                value=main+C["aux"]*aux.sum()/len(batch)
                value.backward()
                train_loss+=value.detach()*len(batch)
            if prefix and step==0:
                grad=norm(p.grad for p in prefix.block.parameters())
                assert grad>0 and np.isfinite(grad)
                if epoch==1:
                    initial_grads={k:float(p.grad.norm()) for k,p in prefix.block.named_parameters()}
            opt.step()
            if prefix and epoch==1 and step==0:
                for k,p in prefix.block.named_parameters():
                    evidence.append(dict(parameter=prefix.prefix+"."+k,numel=p.numel(),first_grad=initial_grads[k],
                                         first_update=float((p.detach()-prefix.initial[k]).norm())))
                table(folder/"updates.csv",evidence)
        fit_s=tick()-epoch_start
        tr,_=evaluate(head,prefix,xs,y,0,n)
        va,p=evaluate(head,prefix,xs,y,n,len(ids))
        assert np.isfinite(va["loss"])
        history.append(dict(epoch=epoch,train_s=fit_s,epoch_s=tick()-epoch_start,objective=float(train_loss/n),
                            train_acc=tr["acc"],train_macro_f1=tr["macro_f1"],train_loss=tr["loss"],**va,
                            text_only=int((modes==1).sum()),image_only=int((modes==2).sum()),
                            first_block_grad=grad if prefix else 0,block_change=change(prefix) if prefix else 0))
        if best is None or rank(va)>rank(best):
            best=va
            selected=epoch
            original=p.cpu()
            state=copy.deepcopy(head.state_dict())
            blockstate=copy.deepcopy(prefix.block.state_dict()) if prefix else None
        elif epoch-selected>=C["patience"]:
            break
    elapsed=tick()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    table(folder/"history.csv",history)
    torch.save(dict(key=key,seed=seed,spec=spec,config=C,epoch=selected,head=state,block=blockstate,
                    signatures={k:m["signature"] for k,m in meta.items()},manifest=sha(" ".join(ids).encode())),path)
    restore(path,head,prefix,ids)
    if prefix:
        prefix.check()
        assert change(prefix)>0
    before=tick()
    for _ in range(3):
        check,p=evaluate(head,prefix,xs,y,n,len(ids))
    ms=(tick()-before)*1000/3/(len(ids)-n)
    err=(p.cpu()-original).abs().amax().item()
    assert err<=1e-6 and check==best
    report(folder,ids[n:],y[n:].cpu(),p.cpu())
    count=sum(p.numel() for p in head.parameters())
    tunable=sum(p.numel() for p in prefix.block.parameters()) if prefix else 0
    row=dict(key=key,seed=seed,**spec,**best,epoch=selected,epochs=epoch,seconds=elapsed,peak_mib=peak,
             trainable=count+tunable,block_params=tunable,total=count+sum(m["encoder_params"] for m in meta.values()),
             effective_batch=C["batch"],micro=micro,accumulation=C["batch"]//micro,
             validation_ms=ms,restored_max_error=err,sha256=digest(path),class_weights=w.tolist(),
             best_block_change=change(prefix) if prefix else 0,frozen_check=True)
    dump(folder/"run.json",row)
    print(key,seed,selected,epoch,round(best["macro_f1"],5),round(best["acc"],5),round(elapsed,2),flush=True)
    return row


def main():
    setup()
    dataset=inputs()
    for family in sys.argv[1:]:
        specs=C["search"][family] if family!="E13" else [obj(R/"decision.json")["combo"]]
        assert all(specs)
        prefix=Prefix(specs[0]["side"],dataset[0],dataset[4],dataset[5]) if "side" in specs[0] else None
        results=[]
        for i,spec in enumerate(specs):
            results.append(run(f"{family}_{i}",spec,C["screen"],dataset,prefix))
        choice=max(range(len(results)),key=lambda i:rank(results[i]))
        dump(R/f"{family}_selection.json",dict(selected=choice,screen=results))
        for i,spec in enumerate(specs):
            if i==choice or family in ("E10","E11"):
                for seed in C["seeds"]:
                    run(f"{family}_{i}",spec,seed,dataset,prefix)
        del prefix
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
