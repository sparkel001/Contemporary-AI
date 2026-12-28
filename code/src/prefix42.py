"""Cache the frozen prefixes only. Verify exact pre-update representations."""
from pathlib import Path
import time
import torch
import numpy as np
from src.features import CFG,source,load,encode,dump,sha
from src.phase41 import inputs,setup

R=Path("phase4_2_results")
K=Path("cache/phase4_2")
R.mkdir(exist_ok=True)
K.mkdir(exist_ok=True)


def block_name(side):
    return "encoder.layer.11" if side=="T" else "vision_model.encoder.layers.11"


def get_model(side):
    key="E1" if side=="T" else "E3"
    model,proc=load(key,Path("cache/models")/key/CFG["models"][key][1])
    return model,proc,model.get_submodule(block_name(side))


@torch.no_grad()
def build(side,ids,n,xs,stats,meta):
    key="E1" if side=="T" else "E3"
    for file,digest in meta[key]["spec"]["model_files"].items():
        assert sha((Path("cache/models")/key/CFG["models"][key][1]/file).read_bytes())==digest
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model,proc,block=get_model(side)
    buf=[]
    def collect(module,args,kwargs):
        buf.append((args[0] if args else kwargs["hidden_states"]).detach().clone())
    hook=block.register_forward_pre_hook(collect,with_kwargs=True)
    length=xs[4].size(1) if side=="T" else 50
    hidden=torch.zeros((len(ids),length,768))
    visible=torch.zeros((len(ids),length),dtype=torch.bool)
    mu,sd=stats[key]
    for lo,hi in [(0,n),(n,len(ids))]:
        for i in range(lo,hi,32):
            end=min(i+32,hi)
            vec,tok,mask,_=encode(key,model,proc,ids[i:end])
            assert len(buf)==1
            state=buf.pop().cpu()
            size=state.size(1)
            hidden[i:end,:size]=state
            if side=="T":
                texts=[source(key,g).read_bytes().decode().strip() for g in ids[i:end]]
                visible[i:end,:size]=proc(texts,padding=True,truncation=True,max_length=CFG["max_length"],
                                          return_tensors="pt").attention_mask.bool()
                assert torch.equal(mask,xs[4][i:end,:size])
            else:
                visible[i:end]=True
            j=0 if side=="T" else 1
            torch.testing.assert_close((vec.cpu()-mu)/sd,xs[j][i:end].cpu(),rtol=2e-5,atol=2e-5)
            torch.testing.assert_close(tok.half(),xs[2+j][i:end,:tok.size(1)])
    hook.remove()
    max_error=0.
    for i in range(0,len(ids),32):
        z=hidden[i:i+32].cuda()
        valid=xs[4][i:i+32]
        if side=="T":
            out=block(z,attention_mask=visible[i:i+32,None,None,:].cuda())
            vec=(out*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
        else:
            out=block(z,attention_mask=None)
            vec=model.visual_projection(model.vision_model.post_layernorm(out[:,0]))
        max_error=max(max_error,float((((vec.cpu()-mu)/sd)-xs[j][i:i+32].cpu()).abs().max()))
    assert max_error<.001,max_error
    path=K/f"{side}.pt"
    torch.save(dict(ids=ids,hidden=hidden,visible=visible,signature=meta[key]["signature"]),path)
    info=dict(key=key,block=block_name(side),max_std_error=max_error,shape=list(hidden.shape),
              seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
              signature=meta[key]["signature"],sha256=sha(path.read_bytes()))
    dump(R/f"prefix_{side}.json",info)
    print(info,flush=True)


if __name__=="__main__":
    import sys
    setup()
    dump(R/"environment.json",dict(device=torch.cuda.get_device_name(),mem_bytes=torch.cuda.mem_get_info(),
        torch=torch.__version__,cuda=torch.version.cuda,bf16=torch.cuda.is_bf16_supported()))
    ids,n,y,xs,meta,stats=inputs()
    for side in sys.argv[1:] or ["T","V"]:
        build(side,ids,n,xs,stats,meta)
