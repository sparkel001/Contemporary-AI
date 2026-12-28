"""Fusion heads only. The caller supplies frozen representations, never labels."""
import torch
from torch import nn
from src.local_features import C


def reliability(logits):
    p = logits.detach().softmax(-1)
    return torch.cat([p,p.amax(-1,keepdim=True),-(p*p.clamp_min(1e-30).log()).sum(-1,keepdim=True)],-1)


def interact(t, v, valid):
    """Text-to-image and image-to-text maps; no padded rows or columns carry mass."""
    scores = (t @ v.transpose(1,2)) * (t.size(-1)**-0.5)
    tv = scores.softmax(-1) * valid.unsqueeze(-1)
    vt = scores.transpose(1,2).masked_fill(~valid[:,None,:],float("-inf")).softmax(-1)
    text_context = (tv @ v).sum(1)/valid.sum(1,keepdim=True)
    image_context = (vt @ t).mean(1)
    return text_context, image_context, tv, vt


class Fusion(nn.Module):
    def __init__(self,key,dropout):
        super().__init__()
        d = C["width"]
        self.key = key
        self.local = key in ("E8","E9")
        self.gated = key in ("E7","E9")
        def project(size):
            return nn.Sequential(nn.Linear(size,d),nn.LayerNorm(d),nn.GELU())
        self.text = project(768)
        self.image = project(512)
        self.head = nn.Sequential(nn.Linear(2*d,C["hidden"]),nn.GELU(),
                                  nn.Dropout(dropout),nn.Linear(C["hidden"],3))
        if self.local:
            self.tokens = nn.Sequential(nn.LayerNorm(768),nn.Linear(768,d),nn.LayerNorm(d))
            self.patches = nn.Sequential(nn.LayerNorm(768),nn.Linear(768,d),nn.LayerNorm(d))
            self.aux_t = nn.Linear(d,3)
            self.aux_v = nn.Linear(d,3)
        if self.gated:
            self.gate = nn.Sequential(nn.Linear(2*d+(10 if self.local else 0),32),
                                      nn.GELU(),nn.Linear(32,1),nn.Sigmoid())

    def forward(self,text,image,tokens=None,patches=None,valid=None,return_maps=False):
        t,v = self.text(text), self.image(image)
        result = {}
        extra = []
        if self.local:
            aux_t, aux_v = self.aux_t(t), self.aux_v(v)
            result.update(aux_t=aux_t,aux_v=aux_v)
            ct,cv,tv,vt = interact(self.tokens(tokens.float()),self.patches(patches.float()),valid)
            if return_maps:
                result.update(text_to_patch=tv,patch_to_text=vt)
            t,v = t+ct, v+cv
            if self.gated:
                extra = [reliability(aux_t),reliability(aux_v)]
        if self.gated:
            w = self.gate(torch.cat([t,v,*extra],dim=1))
            result["image_weight"] = w
            t,v = 2*(1-w)*t, 2*w*v
        result["logits"] = self.head(torch.cat([t,v],dim=1))
        return result
