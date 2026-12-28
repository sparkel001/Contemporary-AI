"""Run matched late fusion, then train and re-evaluate the four fusion heads."""
import copy
import csv
from itertools import product
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.local_features import C, ROOT, obj, pooled, sequences
from src.features import data, table, dump, LABELS, OUT
from src.fusion import Fusion
from scripts.phase2 import metrics, rank
import torch
import torch.nn.functional as F


def references(ids, truth, seed):
    ps = []
    for k in ("E1","E3"):
        sub = obj(OUT/k/"summary.json")["selected"]["run"] if seed==C["grid_seed"] else f"seed{seed}"
        with (OUT/k/sub/"predictions.csv").open() as f:
            rows = list(csv.DictReader(f))
        by_id = {r["guid"]: r for r in rows}
        assert len(rows)==len(by_id)==len(ids) and set(by_id)==set(ids)
        assert [LABELS.index(by_id[g]["truth"]) for g in ids] == truth.tolist()
        p = np.array([[float(by_id[g][l]) for l in LABELS] for g in ids])
        np.testing.assert_allclose(p.sum(1),1,atol=2e-7)
        ps.append(p)
    return ps


def describe(prefix,p):
    return {**{prefix+l:float(v) for l,v in zip(LABELS,p)},
            prefix+"prediction":LABELS[p.argmax()],prefix+"confidence":float(p.max()),
            prefix+"entropy":float(-(p*np.log(np.maximum(p,1e-30))).sum())}


def export(folder, ids, y, p, refs, aux=None, weights=None):
    scores, detail = metrics(y,torch.from_numpy(p))
    dump(folder/"metrics.json", {**scores,**detail})
    rows = []
    for i,g in enumerate(ids):
        t,v = [r[i] for r in refs]
        row = dict(guid=g,truth=LABELS[int(y[i])],agree=int(t.argmax()==v.argmax()),
                   confidence_gap=v.max()-t.max(),**describe("E1_",t),**describe("E3_",v),
                   **describe("",p[i]))
        if weights is not None:
            row.update(image_weight=float(weights[i]),text_weight=1-float(weights[i]))
        if aux is not None:
            row.update(describe("aux_text_",aux[0][i]))
            row.update(describe("aux_image_",aux[1][i]))
        rows.append(row)
    table(folder/"predictions.csv",rows)
    return scores


def objective(output,y):
    main = F.cross_entropy(output["logits"],y)
    total = main
    if "aux_t" in output:
        total = main+C["aux"]*(F.cross_entropy(output["aux_t"],y)+F.cross_entropy(output["aux_v"],y))/2
    return main,total


def batch(xs,idx):
    return [x.index_select(0,idx) for x in xs]


@torch.no_grad()
def evaluate(model,xs,y,start,end):
    model.eval()
    buffers = {}
    for lo in range(start,end,128):
        res = model(*[x[lo:min(lo+128,end)] for x in xs])
        for key,v in res.items():
            buffers.setdefault(key,[]).append(v)
    out = {k:torch.cat(v) for k,v in buffers.items()}
    labels = y[start:end]
    main,total = objective(out,labels)
    m = metrics(labels.cpu(),out["logits"].cpu())[0]
    return dict(**m,loss=main.item(),objective=total.item()),out


def train(key,xs,y,n,params,seed,name,ids,meta):
    folder = ROOT/key/name
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = Fusion(key,params["dropout"]).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=params["lr"],weight_decay=C["weight_decay"])
    history,best = [],None
    torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(1,C["epochs"]+1):
        model.train()
        for idx in torch.randperm(n,generator=order).cuda().split(C["batch"]):
            opt.zero_grad(set_to_none=True)
            objective(model(*batch(xs,idx)),y[idx])[1].backward()
            opt.step()
        tr,_ = evaluate(model,xs,y,0,n)
        scores,_ = evaluate(model,xs,y,n,len(y))
        history.append(dict(epoch=epoch,**{"train_"+k:v for k,v in tr.items()},**scores))
        if best is None or rank(scores)>rank(best):
            best,best_epoch = scores,epoch
            state = copy.deepcopy(model.state_dict())
        elif epoch-best_epoch>=C["patience"]:
            break
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/2**20
    table(folder/"history.csv",history)
    model.load_state_dict(state)
    check,out = evaluate(model,xs,y,n,len(y))
    assert check == best
    with torch.inference_mode():
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            for lo in range(n,len(y),128):
                model(*[x[lo:lo+128] for x in xs])["logits"].softmax(-1)
        torch.cuda.synchronize()
        infer_ms = (time.perf_counter()-start)*1000/10/(len(y)-n)
    probs = out["logits"].softmax(-1).cpu().numpy()
    aux = [out[k].softmax(-1).cpu().numpy() for k in ("aux_t","aux_v")] if model.local else None
    weights = out["image_weight"].flatten().cpu().numpy() if model.gated else None
    refs = references(ids[n:],y[n:].cpu(),seed)
    saved = export(folder,ids[n:],y[n:].cpu(),probs,refs,aux,weights)
    assert abs(saved["macro_f1"]-best["macro_f1"])<1e-10
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = dict(model=key,run=name,seed=seed,**params,**best,epoch=best_epoch,epochs=len(history),
                train_s=elapsed,head_ms=infer_ms,trainable=count,peak_mib=peak,
                total=count+sum(m["encoder_params"] for m in meta.values()),
                encoder_ms=sum(obj(ROOT/f"{k}_local.json")["val_ms"] if model.local else
                               m["val_ms_per_example"] for k,m in meta.items()))
    dump(folder/"run.json",info)
    print(key,name,best_epoch,round(best["macro_f1"],5),round(best["acc"],5),flush=True)
    return info


def late(key,ids,y,seed,meta):
    folder = ROOT/key/f"seed{seed}"
    folder.mkdir(exist_ok=True,parents=True)
    t,v = references(ids,y,seed)
    start = time.perf_counter()
    for _ in range(200):
        if key=="E5":
            w = np.full(len(ids),.5)
            p = (t+v)/2
        else:
            w = v.max(1)>t.max(1)
            p = np.where(w[:,None],v,t)
    ms = (time.perf_counter()-start)*1000/200/len(ids)
    scores = export(folder,ids,y,p,(t,v),weights=w)
    baseline = [obj(OUT/k/f"seed{seed}"/"run.json") for k in ("E1","E3")]
    row = dict(model=key,run=f"seed{seed}",seed=seed,**scores,trainable=0,train_s=0,
               total=sum(b["total"] for b in baseline),peak_mib=0,combine_ms=ms,
               head_ms=ms+sum(b["head_ms"] for b in baseline),
               encoder_ms=sum(b["encoder_ms"] for b in baseline))
    dump(folder/"run.json",row)
    return row


def run(key,ids,n,y):
    base = ROOT/key
    meta = {k:obj(OUT/k/"features.json") for k in ("E1","E3")}
    selected = None
    if key in ("E5","E6"):
        repeats = [late(key,ids[n:],y[n:],s,meta) for s in C["repeat"]]
    else:
        xs = []
        for k in ("E1","E3"):
            x,_ = pooled(k,ids)
            xs.append(((x-x[:n].mean(0))/x[:n].std(0,unbiased=False).clamp_min(1e-6)).cuda())
        if key in ("E8","E9"):
            t,mask = sequences("E1",ids,meta["E1"])
            v,_ = sequences("E3",ids,meta["E3"])
            xs.extend([t.cuda(),v.cuda(),mask.cuda()])
            del t,v,mask
        y = y.cuda()
        assert all(not x.requires_grad for x in xs)
        grid = []
        for j,(lr,drop) in enumerate(product(C["lr"],C["dropout"])):
            grid.append(train(key,xs,y,n,dict(lr=lr,dropout=drop),C["grid_seed"],
                              f"grid{j:02d}",ids,meta))
            table(base/"search.csv",grid)
        selected = max(grid,key=rank)
        params = {f:selected[f] for f in ("lr","dropout")}
        repeats = [train(key,xs,y,n,params,s,f"seed{s}",ids,meta) for s in C["repeat"]]
    table(base/"repeat.csv",repeats)
    summary = dict(model=key,selected=selected)
    for name in ("macro_f1","acc","head_ms","train_s"):
        values = [r[name] for r in repeats]
        summary[name] = statistics.mean(values)
        summary[name+"_sd"] = statistics.stdev(values)
    dump(base/"summary.json",summary)
    print(key,summary["macro_f1"],summary["acc"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert __debug__ and LABELS==C["labels"]
    data_tuple = data()
    for key in sys.argv[1:] or ["E5","E6",*C["learned"]]:
        assert key in ["E5","E6",*C["learned"]]
        run(key,*data_tuple)
        torch.cuda.empty_cache()
