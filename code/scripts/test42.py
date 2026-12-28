import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from review42 import C,L,S,R,y,np,ids,pred,read,old,json
from sklearn.metrics import f1_score,confusion_matrix,accuracy_score,precision_recall_fscore_support
import hashlib


def obj(p):
    return json.loads(p.read_text(encoding="utf8"))


class Offline(unittest.TestCase):
    def test_isolation(self):
        sets=[]
        for k in ("train","val"):
            b=Path(f"data/processed/inner_{k}_guids.txt").read_bytes()
            self.assertEqual(hashlib.sha256(b).hexdigest(),obj(Path("configs/phase2.json"))["splits"][k])
            sets.append(set(b.decode().splitlines()))
        self.assertFalse(sets[0]&sets[1])
        self.assertEqual([len(q) for q in sets],[2720,479])
        self.assertEqual(len(set(r["train_group"] for r in read(Path("data/processed/groups.csv"))
                                 if r["guid"] in sets[1])),453)
        m=read(Path("phase4_1_results/permutations.csv"))
        for s in {r["seed"] for r in m}:
            self.assertEqual({r["image_guid"] for r in m if r["seed"]==s},sets[1])

    def test_probabilities_and_metrics(self):
        files=list(R.glob("E*_*/*/**/predictions.csv"))
        self.assertTrue(files)
        for file in files:
            p=pred(file)
            self.assertTrue((p>=0).all())
            h=p.argmax(1)
            m=obj(file.parent/"metrics.json")
            np.testing.assert_equal(confusion_matrix(y,h),np.asarray(m["matrix"]))
            self.assertAlmostEqual(f1_score(y,h,average="macro"),m["macro_f1"])
            self.assertAlmostEqual(accuracy_score(y,h),m["acc"])
            np.testing.assert_allclose(p.max(1),[float(r["confidence"]) for r in read(file)])
        for row in read(R/"all_seeds.csv"):
            key,s=row["key"],int(row["seed"])
            path=old(key,s) if "_" not in key else R/key/f"seed{s}/predictions.csv"
            p=pred(path)
            h=p.argmax(1)
            pr,rc,f,_=precision_recall_fscore_support(y,h,zero_division=0)
            for i,l in enumerate(L):
                for field,arr in zip(("precision","recall","f1"),(pr,rc,f)):
                    self.assertAlmostEqual(float(row[l+"_"+field]),arr[i])
            self.assertAlmostEqual(float(row["brier"]),np.mean(1+(p*p).sum(1)-2*p[np.arange(len(y)),y]))
            self.assertEqual(int(row["high_errors"]),sum((p.max(1)>=.9)&(h!=y)))
            self.assertEqual(int(row["neutral_fp"]),sum((y!=2)&(h==2)))

    def test_confusions_and_calibration(self):
        for row in read(R/"all_seeds.csv"):
            k,s=row["key"],row["seed"]
            p=pred(old(k,int(s)) if "_" not in k else R/k/f"seed{s}/predictions.csv")
            h=p.argmax(1)
            conf=p.max(1)
            bins=np.searchsorted(np.arange(1,10)/10,conf,side="right")
            ece=0.
            for j in np.unique(bins):
                ix=bins==j
                ece+=ix.mean()*abs((y[ix]==h[ix]).mean()-conf[ix].mean())
            self.assertAlmostEqual(float(row["ece"]),ece)
            records=[r for r in read(R/"confusions.csv") if r["key"]==k and r["seed"]==s]
            np.testing.assert_equal([[int(r[l]) for l in L] for r in records],confusion_matrix(y,h))
            base=pred(old("E8",int(s))).argmax(1)
            for r in read(R/"changes_vs_E8.csv"):
                if r["key"]==k and r["seed"]==s:
                    m=y==L.index(r["truth"])
                    self.assertEqual(int(r["net"]),int((h[m]==y[m]).sum())-int((base[m]==y[m]).sum()))

    def test_fixed_coverage_and_transitions(self):
        stats={(r["key"],r["seed"]):r for r in read(R/"all_seeds.csv")}
        rows=read(R/"risk_transitions.csv")
        self.assertEqual(len(rows),len(stats))
        for r in rows:
            k,s=r["key"],r["seed"]
            p=pred(old(k,int(s)) if "_" not in k else R/k/f"seed{s}/predictions.csv")
            self.assertEqual(int(r["still_wrong_high"])+int(r["new_high"]),
                             int(stats[k,s]["neutral_high_errors"]))
            self.assertEqual(sum(int(r[j]) for j in ("corrected","still_wrong_below","still_wrong_high")),
                             int(stats["E8",s]["neutral_high_errors"]))
            order=sorted(range(len(y)),key=lambda i:-max(p[i]))
            for n in [96,240,383]:
                self.assertAlmostEqual(float(r[f"risk_{n}"]),1-accuracy_score(y[order[:n]],p[order[:n]].argmax(1)))

    def test_protocol(self):
        rank=lambda r:(float(r["macro_f1"]),float(r["acc"]),-float(r["loss"]))
        for f in list(C["search"])+(["E13"] if obj(R/"decision.json")["combo"] else []):
            d=obj(R/f"{f}_selection.json")
            self.assertEqual(d["screen"][d["selected"]],max(d["screen"],key=rank))
            for i,r in enumerate(d["screen"]):
                self.assertEqual(r["seed"],42)
                expected=set(S) if f in ("E10","E11") or i==d["selected"] else set()
                self.assertEqual({int(a.name[4:]) for a in (R/r["key"]).glob("seed*")},expected|{42})
        for path in R.glob("E*_*/*/run.json"):
            info=obj(path)
            d=read(path.parent/"history.csv")
            self.assertEqual(len(d),min(C["epochs"],info["epoch"]+C["patience"]))
            self.assertEqual(rank(max(d,key=rank)),rank(info))
            self.assertEqual(info["micro"]*info["accumulation"],64)
            self.assertLessEqual(info["restored_max_error"],1e-6)
            if info.get("side"):
                updates=read(path.parent/"updates.csv")
                prefix="encoder.layer.11." if info["side"]=="T" else "vision_model.encoder.layers.11."
                self.assertTrue(all(r["parameter"].startswith(prefix) for r in updates))
                self.assertEqual(sum(int(r["numel"]) for r in updates),info["block_params"])
                self.assertTrue(all(float(r["first_block_grad"])>0 for r in d))
                self.assertGreater(info["best_block_change"],0)
            if "mask" in info:
                total=sum(int(r["image_only"])+int(r["text_only"]) for r in d)
                self.assertLess(abs(total/len(d)/2720-info["mask"]),.02)

    def test_pairing_and_restoration(self):
        runs=list(R.glob("E*_*/*/run.json"))
        checks=read(R/"restored.csv")
        self.assertEqual({r["sha256"] for r in checks},{obj(p)["sha256"] for p in runs})
        self.assertTrue(all(float(r["max_error"])<=1e-6 for r in checks))
        data={r["key"]:r for r in read(R/"comparison.csv")}
        for r in read(R/"paired.csv"):
            a,b=data[r["key"]],data["E8"]
            self.assertAlmostEqual(float(r["delta"]),float(a[r["metric"]])-float(b[r["metric"]]))
        self.assertEqual(len(read(R/"diagnostics.csv")),3*3*13)


class Training(unittest.TestCase):
    def test_masks_paths_and_gradients(self):
        from train42 import masked_forward,predict,Fusion,torch,masks,setup
        setup()
        torch.manual_seed(17)
        model=Fusion("E8",.1).eval()
        x=[torch.randn(6,*shape,requires_grad=True) for shape in [(768,),(512,),(7,768),(49,768)]]
        valid=torch.tensor([[0,1,1,1,0,0,0]]*6,dtype=torch.bool)
        mode=masks(torch.tensor([.9,.11,.04,.7,.13,.05]),.2)
        self.assertEqual(mode.tolist(),[0,1,2,0,1,2])
        z,t,v=masked_forward(model,x+[valid],mode)
        for i,name in enumerate(("full","text","image")):
            part=[a[mode==i] for a in x+[valid]]
            torch.testing.assert_close(z[mode==i],predict(model,part,name)[0],atol=1e-6,rtol=1e-5)
        alt=[a.detach().clone() for a in x]
        alt[0][mode==2]=float("nan")
        alt[1][mode==1]=float("nan")
        for k in (2,3):
            alt[k][mode!=0]=float("nan")
        valid2=valid.clone()
        valid2[mode!=0]=False
        q=masked_forward(model,alt+[valid2],mode)
        for a,b in zip(q,(z,t,v)):
            torch.testing.assert_close(a,b)
        (z.sum()+t[mode!=2].sum()+v[mode!=1].sum()).backward()
        for a,cut in zip(x,[mode==2,mode==1,mode!=0,mode!=0]):
            self.assertEqual(a.grad[cut].abs().sum().item(),0)
            self.assertGreater(a.grad[~cut].abs().sum().item(),0)

    def test_training_only_weights(self):
        from src.features import data
        from train42 import weights
        _,n,t=data()
        counts=t[:n].bincount().numpy()
        for power in (0,.5,1):
            w=weights(t[:n],power).numpy()
            np.testing.assert_allclose(w/w[0],(counts/counts[0])**(-power),rtol=2e-6)
            self.assertAlmostEqual(counts@w/n,1,places=5)


if __name__=="__main__":
    unittest.main(verbosity=2)
