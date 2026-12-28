"""NumPy version of the three saved-result tests in test_phase3. No tensor imports."""
import unittest,json,csv
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from analyze_phase3 import read, load as paired, R as ROOT, P as OUT, cfg as C, labels as LABELS

def obj(p):
    return json.loads(p.read_text(encoding="utf8"))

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


class FusionTest(unittest.TestCase):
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
            t,v = references(ids,y,run["seed"])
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
