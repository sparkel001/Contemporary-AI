"""Run from the repository root with all cached features and final results."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from src.local_features import C,ROOT,obj,pooled,sequences
from src.features import data,split_bytes,LABELS,load,encode,source
from src.fusion import Fusion
from scripts.phase3 import objective,references
from scripts.analyze_phase3 import read,load as paired
import torch


class FusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        train,val = [split_bytes(Path(f"data/processed/inner_{k}_guids.txt").read_bytes(),k)
                     for k in ("train","val")]
        cls.ids,cls.n = train+val,len(train)

    def test_isolation_and_alignment(self):
        ids,n,y = data()
        self.assertEqual(ids,self.ids)
        self.assertEqual(len(set(ids)),3199)
        self.assertFalse(set(ids[:n])&set(ids[n:]))
        with self.assertRaises(ValueError):
            split_bytes("\n".join(ids[:n][::-1]).encode(),"train")
        self.assertEqual(y[:n].bincount().tolist(),[1624,811,285])
        self.assertEqual(y[n:].bincount().tolist(),[286,143,50])
        self.assertEqual(LABELS,["positive","negative","neutral"])
        for seed in [C["grid_seed"],*C["repeat"]]:
            references(ids[n:],y[n:],seed)

    def test_real_encoders_and_sequence_cache(self):
        for k in ("E1","E3"):
            x,m = pooled(k,self.ids)
            seq,mask = sequences(k,self.ids,m)
            with self.assertRaises(AssertionError):
                sequences(k,self.ids[::-1],m)
            model,proc = load(k,Path("cache/models")/k/m["spec"]["revision"])
            self.assertFalse(model.training or any(p.requires_grad for p in model.parameters()))
            self.assertTrue(obj(ROOT/f"{k}_local.json")["frozen"])
            for lo in (0,self.n):
                ids = self.ids[lo:lo+32]
                pooled_now,hidden,valid,_ = encode(k,model,proc,ids)
                self.assertFalse(hidden.requires_grad)
                torch.testing.assert_close(pooled_now.cpu(),x[lo:lo+32],rtol=2e-5,atol=2e-5)
                b = hidden.size(1)
                torch.testing.assert_close(seq[lo:lo+32,:b],hidden.cpu().half(),rtol=1e-3,atol=1e-4)
                if k=="E1":
                    text = [source(k,g).read_bytes().decode().strip() for g in ids]
                    batch = proc(text,padding=True,truncation=True,max_length=128,return_tensors="pt")
                    expected = batch.attention_mask.bool()
                    for special in (proc.bos_token_id,proc.eos_token_id,proc.pad_token_id):
                        expected &= batch.input_ids.ne(special)
                    self.assertTrue(torch.equal(valid.cpu(),expected))
                    self.assertTrue(torch.equal(mask[lo:lo+32,:b],expected))
                    self.assertFalse(mask[lo:lo+32,b:].any())
                else:
                    self.assertEqual(b,49)
                    self.assertTrue(mask.all())
            del model,seq

    def test_masks_gradients_and_no_cross_sample_broadcast(self):
        for key in C["learned"]:
            torch.manual_seed(42)
            model = Fusion(key,.1).eval()
            tensors = [torch.randn(*shape,requires_grad=True) for shape in
                       [(3,768),(3,512),(3,6,768),(3,49,768)]]
            valid = torch.tensor([[0,1,0,0,0,0],[0,1,1,1,0,0],[0,1,1,1,1,0]],dtype=torch.bool)
            xs = tensors+[valid] if model.local else tensors[:2]
            out = model(*xs,return_maps=True)
            self.assertEqual(out["logits"].shape,(3,3))
            for i in range(3):
                single = model(*[x[i:i+1] for x in xs])
                torch.testing.assert_close(single["logits"][0],out["logits"][i],rtol=1e-4,atol=2e-6)
            if model.local:
                tv,vt = out["text_to_patch"],out["patch_to_text"]
                torch.testing.assert_close(tv.sum(2),valid.float())
                torch.testing.assert_close(vt.sum(2),torch.ones(3,49))
                self.assertTrue((vt.transpose(1,2)[~valid]==0).all())
                self.assertTrue((tv[~valid]==0).all())
                changed = tensors[2].detach().clone()
                changed[~valid] = torch.randn_like(changed[~valid])*50
                other = model(xs[0],xs[1],changed,xs[3],valid)
                torch.testing.assert_close(out["logits"],other["logits"])
            if model.gated:
                w = out["image_weight"]
                self.assertEqual(w.shape,(3,1))
                self.assertTrue(((w>0)&(w<1)).all())
            main,total = objective(out,torch.arange(3))
            gradients = torch.autograd.grad(main,tensors if model.local else tensors[:2],retain_graph=True)
            self.assertTrue(all(g.abs().sum()>0 and g.isfinite().all() for g in gradients))
            if model.local:
                self.assertEqual(gradients[2][~valid].abs().sum().item(),0)
            total.backward()
            for name,param in model.named_parameters():
                self.assertTrue(param.grad is not None and param.grad.isfinite().all(),name)
                if name.endswith("weight"):
                    self.assertGreater(param.grad.abs().sum().item(),0,name)
            if key=="E9":
                self.assertGreater(model.gate[0].weight.grad[:,-10:].abs().sum().item(),0)

    def test_reliability_ablation_capacity(self):
        torch.manual_seed(73)
        a = Fusion("E8",.1)
        torch.manual_seed(73)
        b = Fusion("E9",.1)
        for name,p in a.named_parameters():
            torch.testing.assert_close(p,b.state_dict()[name])
        self.assertTrue(all(k.startswith("gate.") for k in b.state_dict().keys()-a.state_dict().keys()))

    def test_saved_metrics_and_references(self):
        ids,y,ps,_,_ = paired()
        for seed in C["repeat"]:
            t,v = ps["E1",seed],ps["E3",seed]
            np.testing.assert_allclose(ps["E5",seed],(t+v)/2)
            np.testing.assert_allclose(ps["E6",seed],np.where(v.max(1)[:,None]>t.max(1)[:,None],v,t))
        for path in ROOT.glob("E*/*/predictions.csv"):
            rows = read(path)
            self.assertEqual([r["guid"] for r in rows],ids)
            self.assertEqual([LABELS.index(r["truth"]) for r in rows],y.tolist())
            run = obj(path.parent/"run.json")
            k = run["model"]
            probs = lambda prefix:np.array([[float(r[prefix+l]) for l in LABELS] for r in rows])
            p = probs("")
            self.assertTrue(((p>=0)&(p<=1)).all())
            np.testing.assert_allclose(p.sum(1),1,atol=2e-7)
            t,v = references(ids,torch.tensor(y),run["seed"])
            np.testing.assert_array_equal(probs("E1_"),t)
            np.testing.assert_array_equal(probs("E3_"),v)
            np.testing.assert_array_equal(t.argmax(1)==v.argmax(1),[int(r["agree"]) for r in rows])
            np.testing.assert_allclose(p.max(1),[float(r["confidence"]) for r in rows])
            if k in ("E7","E9"):
                w = np.array([float(r["image_weight"]) for r in rows])
                self.assertTrue(((w>=0)&(w<=1)).all() and w.std()>0)
                np.testing.assert_allclose(1-w,[float(r["text_weight"]) for r in rows])
            if k in ("E8","E9"):
                for prefix in ("aux_text_","aux_image_"):
                    np.testing.assert_allclose(probs(prefix).sum(1),1,atol=2e-7)
            m = obj(path.parent/"metrics.json")
            h = p.argmax(1)
            self.assertEqual([r["prediction"] for r in rows],[LABELS[j] for j in h])
            self.assertAlmostEqual(accuracy_score(y,h),run["acc"])
            np.testing.assert_array_equal(m["matrix"],confusion_matrix(y,h))
            for f,a in zip(("precision","recall","f1","support"),precision_recall_fscore_support(y,h,zero_division=0)):
                np.testing.assert_allclose(m[f],a)
            self.assertAlmostEqual(np.mean(m["f1"]),run["macro_f1"])

    def test_search_and_early_stop(self):
        def rank(r):
            return float(r["macro_f1"]),float(r["acc"]),-float(r["loss"])
        for k in C["learned"]:
            grid = read(ROOT/k/"search.csv")
            repeat = read(ROOT/k/"repeat.csv")
            self.assertEqual(len(grid),len(C["lr"])*len(C["dropout"]))
            self.assertEqual([int(r["seed"]) for r in repeat],C["repeat"])
            chosen = max(grid,key=rank)
            for r in repeat:
                for f in ("lr","dropout"):
                    self.assertEqual(r[f],chosen[f])
            for r in grid+repeat:
                history = read(ROOT/k/r["run"]/"history.csv")
                best = max(history,key=rank)
                self.assertEqual(rank(best),rank(r))
                self.assertEqual(best["epoch"],r["epoch"])
                self.assertEqual(len(history),min(C["epochs"],int(best["epoch"])+C["patience"]))


    def test_controls_and_decompositions(self):
        rows = read(ROOT/"controls.csv")
        self.assertEqual(len(rows),12)
        for r in rows:
            k,other,s = r["control_model"],r["config_from"],r["seed"]
            ctrl = obj(ROOT/k/f"control{s}"/"run.json")
            ref = obj(ROOT/other/f"seed{s}"/"run.json")
            self.assertEqual((ctrl["lr"],ctrl["dropout"],ctrl["seed"]),(ref["lr"],ref["dropout"],ref["seed"]))
            a,b = (ctrl,ref) if k in ("E7","E9") else (ref,ctrl)
            self.assertAlmostEqual(float(r["delta_f1"]),a["macro_f1"]-b["macro_f1"])
        ids,y,ps,_,_ = paired()
        for r in read(ROOT/"changes.csv"):
            k,s = r["model"],int(r["seed"])
            baseline = ps[r["ref"],s].argmax(1)
            pred = ps[k,s].argmax(1)
            agree = ps["E1",s].argmax(1)==ps["E3",s].argmax(1)
            mask = {"agree":agree,"disagree":~agree,"all":np.ones(len(y),bool)}[r["subset"]].copy()
            if r["label"]!="all":
                mask &= y==LABELS.index(r["label"])
            self.assertEqual(int(r["net"]),int(((pred==y)&mask).sum())-int(((baseline==y)&mask).sum()))
        bins = read(ROOT/"confidence_bins.csv")
        for k,s in ps:
            part = [r for r in bins if r["model"]==k and int(r["seed"])==s]
            self.assertEqual(sum(int(r["n"]) for r in part),len(ids))
            self.assertEqual(sum(int(r["errors"]) for r in part),int((ps[k,s].argmax(1)!=y).sum()))



if __name__=="__main__":
    unittest.main(verbosity=2)
