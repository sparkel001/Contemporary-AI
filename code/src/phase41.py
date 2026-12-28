"""Phase 4.1. Pure adapters; never modify historical files."""
import csv
import json
from pathlib import Path

from src.local_features import obj, pooled, sequences, ROOT as OLD
from src.features import data, dump, table, sha, LABELS
from src.fusion import Fusion
import torch
import numpy as np

R = Path("phase4_1_results")
R.mkdir(exist_ok=True)
CK = Path("cache/phase4_1")
CK.mkdir(parents=True,exist_ok=True)
C = obj(Path("configs/phase4_1.json"))
S = C["seeds"]
KEYS = ("E8","E9")


def read(p):
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert __debug__ and S == obj(Path("configs/phase3.json"))["repeat"]


def inputs():
    ids,n,y = data()
    xs,meta,stats = [],{},{}
    for k in ("E1","E3"):
        x,meta[k] = pooled(k,ids)
        mu = x[:n].mean(0)
        sd = x[:n].std(0,unbiased=False).clamp_min(1e-6)
        stats[k]=(mu,sd)
        xs.append(((x-mu)/sd).cuda())
    t,mask = sequences("E1",ids,meta["E1"])
    v,_ = sequences("E3",ids,meta["E3"])
    xs.extend([t.cuda(),v.cuda(),mask.cuda()])
    return ids,n,y.cuda(),xs,meta,stats


def checkpoint(name,seed):
    return CK/f"{name}_{seed}.pt"


def verify():
    report = obj(R/"restoration.json")
    assert report["passed"] and len(report["models"])==6
    for row in report["models"]:
        assert sha(checkpoint(row["key"],row["seed"]).read_bytes())==row["sha256"]
    assert {(r["key"],r["seed"]) for r in report["models"]}=={(k,s) for k in KEYS for s in S}


def restore(k,s):
    blob = torch.load(checkpoint(k,s),map_location="cpu",weights_only=True)
    assert blob["seed"]==s and blob["model"]==k
    model = Fusion(k,blob["params"]["dropout"])
    model.load_state_dict(blob["state"])
    return model.cuda().requires_grad_(False).eval()


class Uniform(Fusion):
    def forward(self,text,image,tokens,patches,valid,return_maps=False):
        t,v = self.text(text),self.image(image)
        aux_t,aux_v = self.aux_t(t),self.aux_v(v)
        a,b = self.tokens(tokens.float()),self.patches(patches.float())
        tv = valid[:,:,None].expand(-1,-1,b.size(1)).float()/b.size(1)
        vt = valid[:,None,:].expand(-1,b.size(1),-1).float()/valid.sum(1)[:,None,None]
        t = t+(tv@b).sum(1)/valid.sum(1,keepdim=True)
        v = v+(vt@a).mean(1)
        out = dict(logits=self.head(torch.cat([t,v],1)),aux_t=aux_t,aux_v=aux_v)
        if return_maps:
            out.update(text_to_patch=tv,patch_to_text=vt)
        return out

