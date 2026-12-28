"""Offline covers the review ZIP. Local also checks frozen originals and raw-template identity."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import re
import unittest
from datetime import datetime
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support)
from phase5_common import (VAL, HOLD, TEST, R, LOCK, SPEC, L, S, FINAL, BASE, BOTH, PROC, LABEL, FIELDS,
                           digest, sha, obj, read, read_p, pred_path, np, old, internal)
from score5 import groups, splits, verify_lock
from predict5 import SUBMISSION, PROTOCOL, fill


def load(root, k, ids):
    return {str(s):read_p(pred_path(root, k, s), ids) for s in [*S, "ensemble"]}


def sklearn_scores(y, h):
    pr, rc, f, _ = precision_recall_fscore_support(y, h, labels=[0,1,2], zero_division=0)
    return [accuracy_score(y,h), f1_score(y,h,average="macro",labels=[0,1,2]),
            *np.stack([pr,rc,f],axis=1).ravel()]


class Offline(unittest.TestCase):
    def test_prediction_lock_and_sources(self):
        record = verify_lock()
        event = obj(HOLD / "evaluation.json")
        self.assertEqual(event["truth_sha256"],digest(HOLD / "truth.csv"))
        self.assertEqual(event["lock_hash"],digest(LOCK))
        self.assertEqual(record["protocol"],digest(PROTOCOL))
        self.assertEqual(13,len(record["files"]))
        before = obj(HOLD / "blind_sha256.json")
        self.assertEqual(len(before["files"]),8)
        for p,h in before["files"].items():
            self.assertEqual(record["files"][p],h)
            self.assertTrue(p.startswith("phase5_results/holdout/"))
        times = [record[k] for k in ("started_utc","holdout_saved_utc","sealed_utc")]
        times.extend(event[k] for k in ("opened_utc","scored_utc"))
        self.assertEqual(times,sorted(times,key=datetime.fromisoformat))
        cfg = obj(SPEC)
        for name,h in cfg["source_sha256"].items():
            self.assertEqual(sha(Path(name).read_bytes().replace(b"\r\n",b"\n")),h)
        self.assertEqual(cfg["provenance"],obj(VAL/"provenance.json"))
        self.assertEqual(cfg["provenance"],obj(R/"setup.json")["provenance"])
        self.assertEqual(cfg["provenance"]["seeds"],S)
        self.assertEqual(cfg["provenance"]["labels"],L)
        self.assertEqual(cfg["provenance"]["standardization"]["count"],2720)
        self.assertEqual(cfg["provenance"]["standardization"]["source"],"inner_train_guids.txt")

    def test_separation(self):
        a,b = internal()
        h,t = splits()
        self.assertEqual(len(set(a+b+h+t)),4511)
        truth = read(HOLD/"truth.csv")
        self.assertEqual([r["guid"] for r in truth],h)
        self.assertEqual([r["train_group"] for r in truth],groups(h))
        self.assertEqual(len(set(groups(h))),obj(HOLD/"bootstrap.json")["groups"])
        self.assertEqual({p.name for p in TEST.iterdir() if p.is_dir()},{FINAL})
        for folder,ids,keys in [(HOLD,h,BOTH),(TEST,t,[FINAL])]:
            for k in keys:
                for s in [*S,"ensemble"]:
                    rows = read(pred_path(folder,k,s))
                    self.assertEqual([r["guid"] for r in rows],ids)
                    self.assertEqual(list(rows[0]),["guid","prediction","confidence",*L])

    def test_internal_reproduction_and_disagreement(self):
        ids = internal()[1]
        restoration = read(VAL/"restoration.csv")
        self.assertEqual(len(restoration),6)
        pairs = read(VAL/"paired_guids.csv")
        self.assertEqual(len(pairs),len(ids)*3)
        for r in restoration:
            k,s = r["model"],r["seed"]
            expected = read_p(old(k,int(s)),ids)
            actual = read_p(pred_path(VAL,k,s),ids)
            self.assertAlmostEqual(float(r["max_error"]),abs(expected-actual).max())
            np.testing.assert_allclose(expected,actual,rtol=0,atol=1e-6)
            np.testing.assert_array_equal(expected.argmax(1),actual.argmax(1))
            self.assertEqual(r["sha256"],obj(SPEC)["provenance"]["heads"][k][s]["sha256"])
        for seed in S:
            records = [r for r in pairs if int(r["seed"]) == seed]
            self.assertEqual([r["guid"] for r in records],ids)
            orig = {k: read(old(k,seed)) for k in ["E1","E3",BASE,FINAL]}
            for j,r in enumerate(records):
                for k,d in orig.items():
                    self.assertEqual(r[k],d[j]["prediction"])
                    self.assertEqual(r["truth"],d[j]["truth"])
                    self.assertEqual(r["guid"],d[j]["guid"])
                    self.assertTrue(all(float(r[k+"_"+l])==float(d[j][l]) for l in L))
                self.assertEqual(r["subset"]=="agree",r["E1"]==r["E3"])
                a,b = r[FINAL]==r["truth"], r[BASE]==r["truth"]
                self.assertEqual((int(r["fixed"]),int(r["harmed"]),int(r["net"])),
                                 (int(a and not b),int(b and not a),int(a)-int(b)))
        for r in read(VAL/"paired_counts.csv"):
            part = [a for a in pairs if r["seed"] in (a["seed"],"pooled")
                    and r["subset"] in (a["subset"],"all") and r["truth"] in (a["truth"],"all")]
            self.assertEqual(int(r["n"]),len(part))
            for key in ("net","fixed","harmed"):
                self.assertEqual(int(r[key]),sum(int(a[key]) for a in part))

    def test_probability_ensemble_and_metrics(self):
        for root, ids, keys, source in [
            (VAL,internal()[1],[*BOTH,FINAL+"_image",FINAL+"_text"],old(BASE,17)),
            (HOLD,splits()[0],BOTH,HOLD/"truth.csv")
        ]:
            y = np.array([L.index(r["truth"]) for r in read(source)])
            metrics = {(r["model"],r["run"]):r for r in read(root/"metrics.csv")}
            cm = obj(root/"confusions.json")
            self.assertEqual(cm["labels"],L)
            for k in keys:
                ps = load(root,k,ids)
                independent = (ps["17"]+ps["73"]+ps["101"])/3
                np.testing.assert_array_equal(ps["ensemble"],independent)
                actual_m,actual_c = {},{}
                for s,p in ps.items():
                    h = p.argmax(1)
                    actual_m[s] = sklearn_scores(y,h)
                    actual_c[s] = confusion_matrix(y,h,labels=[0,1,2])
                for store in (actual_m,actual_c):
                    a = np.asarray([store[str(s)] for s in S])
                    store["mean"] = a.mean(0)
                    store["sd"] = a.std(0,ddof=1)
                for s,v in actual_m.items():
                    np.testing.assert_allclose([float(metrics[k,s][f]) for f in FIELDS],v,atol=1e-14)
                    np.testing.assert_allclose(cm["matrices"][k][s],actual_c[s],atol=1e-14)
            if root == VAL:
                for row in read(root/"full_minus_masked.csv"):
                    for f in FIELDS:
                        self.assertAlmostEqual(float(row[f]),float(metrics[FINAL,row["run"]][f])
                                               -float(metrics[row["model"],row["run"]][f]))

    def test_independent_group_bootstrap(self):
        # Independently expand each group's multiplicity to its samples.
        ids = splits()[0]
        y = np.array([L.index(r["truth"]) for r in read(HOLD/"truth.csv")])
        names = groups(ids)
        index = {v:i for i,v in enumerate(sorted(set(names)))}
        m = len(index)
        counts = np.random.default_rng(2026).multinomial(m,[1/m]*m,size=5000)
        self.assertEqual(sha(counts.astype("<i4").tobytes()),obj(HOLD/"bootstrap.json")["weight_sha256"])
        weights = np.column_stack([counts[:,index[n]] for n in names])
        n = weights.sum(1)
        results = {}
        for k in BOTH:
            for s,p in load(HOLD,k,ids).items():
                h = p.argmax(1)
                acc = weights[:,h==y].sum(1)/n
                metrics, f1s = [], []
                for j in range(3):
                    tp = weights[:,(h==j)&(y==j)].sum(1)
                    predicted = weights[:,h==j].sum(1)
                    actual = weights[:,y==j].sum(1)
                    f1 = 2*tp/np.maximum(actual+predicted,1)
                    f1s.append(f1)
                    metrics.extend([tp/np.maximum(predicted,1),tp/np.maximum(actual,1),f1])
                results[k,s] = np.column_stack([acc,np.mean(f1s,axis=0),*metrics])
            results[k,"mean"] = np.mean([results[k,str(s)] for s in S],axis=0)
        pts = {(r["model"],r["run"]):r for r in read(HOLD/"metrics.csv")}
        rows = read(HOLD/"intervals.csv")
        self.assertEqual(len(rows),len(FIELDS)*5*3)
        for r in rows:
            s,f,k = r["run"],r["metric"],r["comparison"]
            if k in BOTH:
                data,point = results[k,s], float(pts[k,s][f])
            else:
                self.assertEqual(k,"E10_1_minus_E8")
                data = results[FINAL,s]-results[BASE,s]
                point = float(pts[FINAL,s][f])-float(pts[BASE,s][f])
            endpoints = np.percentile(data[:,FIELDS.index(f)],[2.5,97.5])
            np.testing.assert_allclose([float(r["lower"]),float(r["upper"])],endpoints,atol=1e-12)
            self.assertAlmostEqual(float(r["estimate"]),point)

    def test_official_template_and_order(self):
        ids = splits()[1]
        ps = load(TEST,FINAL,ids)
        np.testing.assert_array_equal(ps["ensemble"],(ps["17"]+ps["73"]+ps["101"])/3)
        output = SUBMISSION.read_bytes()
        rows = output.splitlines()
        self.assertEqual(len(rows),512)
        self.assertEqual(rows[0],b"guid,tag")
        expected = LABEL[ps["ensemble"].argmax(1)].tolist()
        self.assertEqual(rows[1:],[(g+","+v).encode("ascii") for g,v in zip(ids,expected)])
        template = re.sub(rb",(positive|negative|neutral)(?=\r?\n|$)",b",null",output)
        self.assertEqual(sha(template),obj(LOCK)["template"])
        self.assertEqual(fill(template,ids,expected),output)
        with self.assertRaises(AssertionError):
            fill(template,ids[::-1],expected)


class Local(unittest.TestCase):
    def test_original_template_and_git_order(self):
        from predict5 import git,frozen_revision
        template = Path("data/raw/test_without_label.txt").read_bytes()
        self.assertEqual(sha(template),obj(LOCK)["template"])
        expected = read(pred_path(TEST,FINAL,"ensemble"))
        self.assertEqual(SUBMISSION.read_bytes(),fill(template,splits()[1],[r["prediction"] for r in expected]))
        rev = frozen_revision()
        self.assertEqual(rev,obj(LOCK)["freeze"])
        locked = obj(HOLD/"evaluation.json")["locked_commit"]
        self.assertEqual(git("merge-base","--is-ancestor",rev,locked),b"")
        self.assertEqual(git("show",locked+":"+LOCK.as_posix()),LOCK.read_bytes())
        self.assertEqual(git("rev-parse",rev+"^").decode().strip(),obj(SPEC)["code_commit"])

    def test_statistics_and_checkpoint_restore(self):
        from engine5 import block_stats,stat_hash,torch,restore
        torch.set_num_threads(1)
        spec = obj(SPEC)["provenance"]
        train,val = internal()
        for k,meta in spec["encoders"].items():
            cache = Path("cache") / (k+"-"+meta["signature"]+".npz")
            self.assertEqual(digest(cache),meta["cache_sha256"])
            with np.load(cache,allow_pickle=False) as z:
                self.assertEqual(z["ids"].tolist(),train+val)
                v = z["x"]
            # Poison every validation feature; no leakage into the statistics is permitted.
            v[len(train):] = np.nan
            mu,sd = block_stats(torch.from_numpy(v),len(train))
            only = v[:len(train)].astype(np.float64)
            np.testing.assert_allclose(mu.numpy(),only.mean(0),atol=1e-6,rtol=1e-5)
            np.testing.assert_allclose(sd.numpy(),only.std(0).clip(1e-6),atol=1e-6,rtol=1e-5)
            self.assertEqual(stat_hash(mu),meta["mean_sha256"])
            self.assertEqual(stat_hash(sd),meta["std_sha256"])
        for k in BOTH:
            for s in S:
                model = restore(k,s,spec)
                self.assertFalse(model.training)
                self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
