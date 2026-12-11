import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
from unittest.mock import patch,Mock
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from models import Translator,MultiHead
from decode import search
from data import ROOT,split,collate,dump,rows
from metrics import metrics,rouge
KINDS = ('E1','E2','E3','E4','E6','E7')


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.src = torch.tensor([[1,5,2,0],[1,4,5,2]])
        self.y = torch.tensor([[1,5,2],[1,6,2]])

    def net(self,k):
        return Translator(k,16,8,12,16,dropout=0).eval()

    def test_backward(self):
        for k in KINDS:
            m = self.net(k)
            y = m(self.src,self.y)
            self.assertEqual(y.shape,(2,3,16))
            y.mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))

    def test_masks(self):
        for k in KINDS:
            m = self.net(k)
            y = m(self.src,self.y)
            torch.testing.assert_close(y[:,:2],m(self.src,self.y[:,:2]))
            torch.testing.assert_close(y,m(torch.nn.functional.pad(self.src,(0,2)),self.y))

    def test_attention(self):
        for k in ('E3','E4','E7'):
            m = self.net(k)
            _,w = m.decode(self.y,m.encode(self.src))
            self.assertTrue((w[0,...,-1]==0).all())
            torch.testing.assert_close(w.sum(-1),torch.ones_like(w[...,0]))

    def test_official_attention(self):
        m = MultiHead(8,2,0)
        official = torch.nn.MultiheadAttention(8,2,batch_first=True)
        with torch.no_grad():
            official.in_proj_weight.copy_(torch.cat([x.weight for x in m.maps[:3]]))
            official.in_proj_bias.copy_(torch.cat([x.bias for x in m.maps[:3]]))
            official.out_proj.load_state_dict(m.maps[3].state_dict())
        x = torch.randn(2,4,8)
        mask = self.src.eq(0)
        a,w = m(x,x,mask[:,None])
        b,v = official(x,x,x,key_padding_mask=mask,average_attn_weights=False)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(w,v)

    def test_batched_greedy(self):
        from decode import greedy_batch
        for kind in KINDS:
            m = self.net(kind)
            self.assertEqual(greedy_batch(m,self.src,5),[search(m,s[None],5)[0] for s in self.src])

    def test_beam(self):
        m = self.net('E1')
        with torch.no_grad():
            m.embed.weight.zero_()
            m.bias.fill_(-10)
            m.bias[2] = 10
        for b in (1,2,4,8):
            self.assertEqual(search(m,self.src[:1],5,b,.6)[0],[2])
        with torch.no_grad():
            m.bias[5] = 20
        self.assertEqual(search(m,self.src[:1],3)[0],[5]*3)

    def test_length_normalization(self):
        class Controlled:
            def encode(self,src):
                return None

            def decode(self,ids,encoded):
                logits = torch.full((1,1,6),-50.)
                if ids.size(1)==1:
                    logits[0,0,2] = .03
                    logits[0,0,4] = 0
                else:
                    logits[0,0,2] = 5
                return logits,None
        net = Controlled()
        self.assertEqual(search(net,self.src[:1],4,2,0)[0],[2])
        self.assertEqual(search(net,self.src[:1],4,2,1)[0],[4,2])
        self.assertEqual(search(net,self.src[:1],4,1,1)[0],[2])

    def test_full_transformer_parity(self):
        a,b = self.net('E2'),self.net('E4')
        b.embed.load_state_dict(a.embed.state_dict())
        with torch.no_grad():
            for official,custom in [(a.core.encoder,b.enc),(a.core.decoder,b.dec)]:
                for o,c in zip(official.layers,custom):
                    pairs = [(o.self_attn,c.attn)]
                    if c.cross is not None:
                        pairs.append((o.multihead_attn,c.cross))
                    for attn,m in pairs:
                        for layer,w,bias in zip(m.maps,attn.in_proj_weight.chunk(3),attn.in_proj_bias.chunk(3)):
                            layer.weight.copy_(w)
                            layer.bias.copy_(bias)
                        m.maps[3].load_state_dict(attn.out_proj.state_dict())
                    for i,norm in enumerate(c.norm,1):
                        norm.load_state_dict(getattr(o,f'norm{i}').state_dict())
                    c.ff[0].load_state_dict(o.linear1.state_dict())
                    c.ff[3].load_state_dict(o.linear2.state_dict())
            torch.testing.assert_close(a(self.src,self.y),b(self.src,self.y),atol=1e-5,rtol=1e-5)

    def test_metrics(self):
        r = metrics(['a b c d'],['a b c d'])
        for n in (1,2,4):
            self.assertAlmostEqual(r[f'BLEU-{n}'],100)
        self.assertEqual(rouge('a b','b a'),.5)

