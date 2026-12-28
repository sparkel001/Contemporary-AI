"""Run full tests locally or just Offline from an extracted review archive."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sklearn.metrics import accuracy_score,f1_score
from audit41 import C,L,S,R,OLD,ids,rows,read,probs,np
from collections import Counter


class Offline(unittest.TestCase):
    def test_manifest_and_restoration(self):
        import json,hashlib
        config=json.loads(Path("configs/phase2.json").read_text())
        for k in ("train","val"):
            b=Path(f"data/processed/inner_{k}_guids.txt").read_bytes()
            self.assertEqual(hashlib.sha256(b).hexdigest(),config["splits"][k])
        train=Path("data/processed/inner_train_guids.txt").read_text().splitlines()
        self.assertTrue(len(set(train))==2720 and len(set(ids))==479 and not set(train)&set(ids))
        for k in ("E8","E9"):
            for s in S:
                path=R/k/f"seed{s}"
                ref=rows(k,s)
                got=read(path/"predictions.csv")
                self.assertEqual([r["guid"] for r in got],ids)
                np.testing.assert_allclose(probs(got),probs(ref),rtol=0,atol=1e-6)
                self.assertEqual([r["prediction"] for r in got],[r["prediction"] for r in ref])
                a,b=[json.loads((p/k/f"seed{s}/run.json").read_text()) for p in (R,OLD)]
                for f in ("epoch","macro_f1","acc","loss","lr","dropout"):
                    self.assertAlmostEqual(a[f],b[f],places=6)

    def test_permutations_and_patches(self):
        d=read(R/"permutations.csv")
        allowed=set(ids)
        files={r["guid"]:r["image"] for r in read(Path("outputs/files.csv")) if r["guid"] in allowed}
        for s in C["permutations"]:
            z=[r for r in d if int(r["seed"])==s]
            self.assertEqual([r["guid"] for r in z],ids)
            self.assertEqual(Counter(r["image_guid"] for r in z),Counter(ids))
            self.assertTrue(all(files[r["guid"]]!=files[r["image_guid"]] for r in z))
        masks=read(R/"masks.csv")
        self.assertEqual(len(masks),len(ids)*(12+len(C["random_masks"])))
        for r in masks:
            indices=set(map(int,r["patches"].split()))
            self.assertEqual(len(indices),C["patches"])
            self.assertTrue(indices<=set(range(49)) and r["guid"] in ids)
        for k in ("E8","E9"):
            for s in S:
                attention=read(R/k/f"seed{s}/attention.csv")
                self.assertEqual([r["guid"] for r in attention],ids)
                a=np.array([[float(r[f"p{i}"]) for i in range(49)] for r in attention])
                self.assertTrue((a>=0).all())
                np.testing.assert_allclose(a.sum(1),1,atol=1e-6)
                for mode,values in [("high",-a),("low",a)]:
                    actual=[list(map(int,r["patches"].split())) for r in masks
                            if r["owner"]==f"{k}_{s}" and r["mode"]==mode]
                    np.testing.assert_equal(np.asarray(actual),values.argsort(1,kind="stable")[:,:9])

    def test_all_metrics(self):
        metrics=read(R/"metrics.csv")
        y=[L.index(r["truth"]) for r in rows("E1",17)]
        self.assertEqual(len(metrics),6*(4+2+10+5))
        for r in metrics:
            k,m,s=r["key"],r["mode"],r["seed"]
            path=R/k/f"seed{s}"/"interventions"/(m+"_"+r["repeat"]+".csv")
            if m=="uniform":
                path=R/"uniform/E8"/f"seed{s}/predictions.csv"
            d=read(path)
            self.assertEqual([a["guid"] for a in d],ids)
            self.assertEqual([L.index(a["truth"]) for a in d],y)
            p=probs(d)
            np.testing.assert_allclose(p.sum(1),1,atol=2e-7)
            h=p.argmax(1)
            self.assertEqual([L.index(a["prediction"]) for a in d],h.tolist())
            self.assertAlmostEqual(float(r["macro_f1"]),f1_score(y,h,average="macro"))
            self.assertAlmostEqual(float(r["acc"]),accuracy_score(y,h))
            self.assertAlmostEqual(float(r["true_p"]),p[np.arange(len(y)),y].mean())
            if m=="equal":
                self.assertTrue(all(float(a["image_weight"])==.5 for a in d))

    def test_confidence(self):
        for r in read(R/"calibration.csv"):
            d=rows(r["key"],int(r["seed"]))
            p=probs(d)
            y=np.array([L.index(a["truth"]) for a in d])
            rank=sorted(range(len(d)),key=lambda i:-max(p[i]))
            for top in C["top"]:
                take=rank[:top]
                self.assertAlmostEqual(float(r[f"risk{top}"]),1-accuracy_score(y[take],p[take].argmax(1)))
            self.assertAlmostEqual(float(r["brier"]),np.mean(1+np.sum(p*p,1)-2*p[np.arange(len(y)),y]))


class Local(unittest.TestCase):
    def test_real_mask_and_uniform(self):
        import torch
        from intervene41 import verify,restore,predict,permute,occlude,setup
        from src.phase41 import Uniform
        setup()
        verify()
        torch.manual_seed(17)
        x=[torch.randn(5,*size,device="cuda") for size in [(768,),(512,),(7,768),(49,768)]]
        x.append(torch.tensor([[False,True,True,True,False,False,False]]*5,device="cuda"))
        for k in ("E8","E9"):
            for s in S:
                model=restore(k,s)
                for mode,absent in [("text",[1,3]),("image",[0,2])]:
                    altered=[a.clone() for a in x]
                    for i in absent:
                        altered[i].fill_(float("nan"))
                    if mode=="image":
                        altered[4].zero_()
                    self.assertTrue(torch.equal(predict(model,x,mode)[0],predict(model,altered,mode)[0]))
                if k=="E9":
                    with torch.no_grad():
                        for p in model.gate.parameters():
                            p.zero_()
                    torch.testing.assert_close(model(*x)["logits"],predict(model,x,"equal")[0])
        idx=torch.tensor([4,0,1,2,3],device="cuda")
        for i,a in enumerate(permute(x,idx)):
            self.assertTrue(torch.equal(a,x[i][idx] if i in (1,3) else x[i]))
        model=Uniform("E8",.1).eval().cuda()
        out=model(*x,return_maps=True)
        tv,vt=out["text_to_patch"],out["patch_to_text"]
        torch.testing.assert_close(tv.sum(-1),x[4].float())
        torch.testing.assert_close(vt.sum(-1),torch.ones_like(vt[:,:,0]))
        self.assertTrue((tv[x[4]]==1/49).all() and (vt.transpose(1,2)[~x[4]]==0).all())
        self.assertTrue((vt.transpose(1,2)[x[4]]==1/3).all())
        out["logits"].sum().backward()
        for branch in (model.tokens,model.patches):
            self.assertGreater(branch[1].weight.grad.abs().sum().item(),0)
        img=torch.ones(1,3,224,224)
        cut=occlude(img,np.array([[0,1,2,3,4,5,6,7,48]]))
        self.assertEqual((cut==0).sum().item(),9*32*32*3)
        self.assertTrue((cut[:,:,192:,192:]==0).all() and (cut[:,:,32:64,32:64]==1).all())

    def test_clip_pixel_replay(self):
        import torch
        from intervene41 import inputs,restore,predict,occlude,setup,load,CFG,CK
        setup()
        _,n,_,xs,_,stats=inputs()
        image=torch.load(CK/"aligned.pt",weights_only=True,map_location="cpu")
        self.assertEqual(image["ids"],ids)
        vision,_=load("E3",Path("cache/models/E3")/CFG["models"]["E3"][1])
        self.assertFalse(vision.training or any(p.requires_grad for p in vision.parameters()))
        masks=read(R/"masks.csv")
        model=restore("E8",17)
        for name in ["high_0","low_0","random_5101"]:
            mode,rep=name.split("_")
            idx=[list(map(int,r["patches"].split())) for r in masks if r["mode"]==mode and r["repeat"]==rep
                 and r["owner"] in ("shared","E8_17")][:32]
            px=occlude(image["px"][:32].cuda(),np.asarray(idx))
            with torch.inference_mode():
                out=vision(pixel_values=px)
                x=[a[n:n+32] for a in xs]
                mu,sd=stats["E3"]
                x[1]=((out.image_embeds.cpu()-mu)/sd).cuda()
                x[3]=out.last_hidden_state[:,1:].half()
                got=predict(model,x,mode)[0].softmax(1).cpu().numpy()
            d=read(R/"E8/seed17/interventions"/(name+".csv"))
            np.testing.assert_allclose(got,probs(d)[:32],atol=1e-5,rtol=1e-5)


if __name__=="__main__":
    unittest.main(verbosity=2)
