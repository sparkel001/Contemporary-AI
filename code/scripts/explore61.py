"""Exploratory paired contrasts on saved predictions. No model imports or training paths."""
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT
ANALYSIS = ASSETS / "analysis"
P5 = ROOT / "phase5_results"
H = "phase5_results/holdout/"
OFFICIAL = "phase5_results/official/test_without_label.txt"


def obj(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def rows(b):
    return list(csv.DictReader(io.StringIO(b.decode("utf8"))))


def write_csv(path, data):
    with path.open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def read_locked(reader):
    lock = obj(ROOT/"docs/phase5_prediction_lock.json")
    saved = {}
    for name,h in lock["files"].items():
        b = reader(name)
        if digest(b) != h:
            raise ValueError("Frozen prediction digest mismatch: "+name)
        saved[name] = b
    truth = reader(H+"truth.csv")
    assert digest(truth) == obj(P5/"holdout/evaluation.json")["truth_sha256"]
    cfg = obj(ROOT/"configs/phase5.json")
    assert digest((ROOT/"configs/phase5.json").read_bytes()) == lock["config"]
    allowed = cfg["provenance"]["labels"]
    # Template check uses the predicted file alone, with null restored in memory.
    test = saved[OFFICIAL]
    ids = (ROOT/"data/processed/test_guids.txt").read_text().splitlines()
    submission = rows(test)
    assert [r["guid"] for r in submission] == ids and len(ids)==cfg["official"]["count"]
    probs = rows(saved["phase5_results/official/E10_1/ensemble.csv"])
    assert [(r["guid"],r["tag"]) for r in submission] == [(r["guid"],r["prediction"]) for r in probs]
    assert all(r["tag"] in allowed for r in submission)
    for k in allowed:
        test = test.replace(b","+k.encode(),b",null")
    assert digest(test) == lock["template"]
    return cfg, rows(truth), saved


def compute(reader, destination):
    import numpy as np
    cfg, records, saved = read_locked(reader)
    seeds = cfg["provenance"]["seeds"]
    labels = cfg["provenance"]["labels"]
    ids = (ROOT/"data/processed/val_guids.txt").read_text().splitlines()
    assert [r["guid"] for r in records] == ids and len(ids)==len(set(ids))==cfg["holdout"]["count"]
    g = {r["guid"]:r["train_group"] for r in rows((ROOT/"data/processed/groups.csv").read_bytes())
         if r["split"]=="holdout"}
    assert g == {r["guid"]:r["train_group"] for r in records}
    y = np.array([labels.index(r["truth"]) for r in records])
    # Match the original group order and the original 5,000 multinomial draws exactly.
    protocol = cfg["bootstrap"]
    ref = obj(P5/"holdout/bootstrap.json")
    names = sorted(set(g.values()))
    pos = {v:i for i,v in enumerate(names)}
    n = len(names)
    weights = np.random.default_rng(protocol["seed"]).multinomial(
        n, [1/n]*n, size=protocol["draws"])
    assert n == ref["groups"] and digest(weights.astype("<i4").tobytes()) == ref["weight_sha256"]
    # Independent implementation: give each item its group's sampled multiplicity.
    counts = np.vstack([np.ones(len(ids),dtype="int64"),
                        weights[:,[pos[g[i]] for i in ids]]])
    def macro(pred):
        per_class = []
        for j in range(len(labels)):
            hit = counts[:,(pred==j)&(y==j)].sum(axis=1)
            total = counts[:,y==j].sum(axis=1)+counts[:,pred==j].sum(axis=1)
            per_class.append(2*hit/np.maximum(total,1))
        return np.mean(per_class,axis=0)

    result = {"scope":"post_hoc_exploratory", "unit":"percentage points",
              "groups":n,"items":len(ids),"draws":len(weights),"seed":protocol["seed"],
              "weight_sha256":ref["weight_sha256"],"models":{}}
    final, reference = cfg["final"], cfg["reference"]
    ensembles, gains = {}, {}
    def interval(a):
        lo,hi = np.quantile(a[1:],protocol["quantiles"])
        return dict(point=float(a[0]),lo=float(lo),hi=float(hi))

    for k in (reference,final):
        ps = []
        for s in [*seeds,"ensemble"]:
            data = rows(saved[f"{H}{k}/{s}.csv"])
            assert [r["guid"] for r in data] == ids
            p = np.array([[float(r[l]) for l in labels] for r in data])
            assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
            np.testing.assert_allclose(p.sum(1),1.,atol=5e-7,rtol=0)
            assert [labels[j] for j in p.argmax(1)] == [r["prediction"] for r in data]
            ps.append(p)
        voted = np.mean(ps[:-1],axis=0)
        np.testing.assert_array_equal(voted,ps[-1])
        ensembles[k] = voted.argmax(1)
        single = np.mean([macro(p.argmax(1)) for p in ps[:-1]],axis=0)
        pooled = macro(ensembles[k])
        gains[k] = 100*(pooled-single)
        result["models"][k] = dict(mean_macro_f1=float(single[0]),ensemble_macro_f1=float(pooled[0]),
                                    gain_pp=interval(gains[k]))
    contrast = gains[final] - gains[reference]
    result["gain_difference_pp"] = interval(contrast)
    a,b = ensembles[final],ensembles[reference]
    changes = []
    for j,l in enumerate(labels):
        fixed = int(((y==j)&(a==y)&(b!=y)).sum())
        harmed = int(((y==j)&(a!=y)&(b==y)).sum())
        changes.append(dict(truth=l,n=int((y==j).sum()),fixed=fixed,harmed=harmed,net=fixed-harmed,
                            E8_fp=int(((y!=j)&(b==j)).sum()),E10_1_fp=int(((y!=j)&(a==j)).sum())))
    destination.mkdir(exist_ok=True,parents=True)
    write_csv(destination/"class_changes.csv",changes)
    write_csv(destination/"gain_draws.csv",
              [dict(draw=i,E8_gain_pp=f"{x:.12f}",E10_1_gain_pp=f"{z:.12f}",delta_pp=f"{d:.12f}")
               for i,(x,z,d) in enumerate(zip(gains[reference][1:],gains[final][1:],contrast[1:]),1)])
    (destination/"ensemble_gain.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",
                                                  encoding="utf8",newline="\n")
    print("Post-hoc only:",result)
    print(changes)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        compute(lambda name: (ROOT/name).read_bytes(), Path(folder))
        for path in Path(folder).iterdir():
            if path.suffix == ".csv":
                assert path.read_bytes() == (ANALYSIS/path.name).read_bytes()
            else:
                import numpy as np
                actual = obj(path)
                expected = obj(ANALYSIS/path.name)
                for k in ("groups", "items", "draws", "seed", "weight_sha256"):
                    assert actual[k] == expected[k]
                for key in actual["gain_difference_pp"]:
                    np.testing.assert_allclose(actual["gain_difference_pp"][key],
                                               expected["gain_difference_pp"][key], rtol=0, atol=1e-10)
