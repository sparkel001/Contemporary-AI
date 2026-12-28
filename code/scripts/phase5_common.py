"""Pure I/O and scoring for the pre-specified E10_1 and E8 comparisons."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

R = Path("phase5_results")
PROC = Path("data/processed")
VAL = R / "internal"
HOLD = R / "holdout"
TEST = R / "official"
SPEC = Path("configs/phase5.json")
LOCK = Path("docs/phase5_prediction_lock.json")
L = ["positive", "negative", "neutral"]
S = [17, 73, 101]
FINAL = "E10_1"
BASE = "E8"
BOTH = [FINAL, BASE]
LABEL = np.array(L)
if not __debug__:
    raise RuntimeError("Phase 5 integrity checks require Python assertions")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def obj(path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf8", newline="\n")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def manifest(name, count, expected=None):
    b = (PROC / (name + "_guids.txt")).read_bytes()
    if expected:
        assert sha(b) == expected
    ids = b.decode("ascii").splitlines()
    assert len(set(ids)) == len(ids) == count and all(g.isdigit() for g in ids)
    return ids


def internal():
    checks = obj(Path("configs/phase2.json"))["splits"]
    a = manifest("inner_train", 2720, checks["train"])
    b = manifest("inner_val", 479, checks["val"])
    assert set(a).isdisjoint(b)
    return a, b


def old(k, seed):
    root = "phase2_results" if k in ("E1", "E3") else ("phase3_results" if k == BASE else "phase4_2_results")
    return Path(root) / k / f"seed{seed}" / "predictions.csv"


def check(p, n):
    assert p.shape == (n, 3) and np.isfinite(p).all()
    assert (p >= 0).all() and (p <= 1).all()
    assert np.allclose(p.sum(1), 1., atol=5e-7, rtol=0)


def read_p(file, ids, truth=None):
    d = read(file)
    assert [r["guid"] for r in d] == ids
    if truth is not None:
        assert [r["truth"] for r in d] == truth
    p = np.array([[float(r[l]) for l in L] for r in d], dtype=np.float64)
    check(p, len(ids))
    assert [r["prediction"] for r in d] == LABEL[p.argmax(1)].tolist()
    return p


def pred_path(root, key, seed):
    return root / key / f"{seed}.csv"


def write_p(root, key, seed, ids, p):
    check(p, len(ids))
    rows = [dict(guid=g, prediction=L[a.argmax()], confidence=float(a.max()),
                 **{l: float(x) for l, x in zip(L, a)}) for g, a in zip(ids, p)]
    write(pred_path(root, key, seed), rows)


def mean_p(probabilities):
    assert len(probabilities) == len(S)
    return np.asarray(probabilities, dtype=np.float64).mean(axis=0)


def predictions(root, key, ids):
    out = {str(s): read_p(pred_path(root, key, s), ids) for s in S}
    p = mean_p(list(out.values()))
    saved = read_p(pred_path(root, key, "ensemble"), ids)
    np.testing.assert_array_equal(p, saved)
    out["ensemble"] = p
    return out


FIELDS = ["accuracy", "macro_f1"] + [l+"_"+m for l in L for m in ("precision", "recall", "f1")]


def score_cm(cm):
    # Last two axes are truth and prediction respectively.
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    actual, predicted = cm.sum(-1), cm.sum(-2)
    precision = tp / np.maximum(1, predicted)
    recall = tp / np.maximum(1, actual)
    f = 2 * tp / np.maximum(1, actual + predicted)
    vals = [tp.sum(-1) / actual.sum(-1), f.mean(-1)]
    vals.extend(a[..., i] for i in range(3) for a in (precision, recall, f))
    return np.stack(vals, axis=-1)


def confusion(y, p):
    return np.bincount(3*y+p.argmax(1), minlength=9).reshape(3, 3)


def summaries(root, all_probs, y):
    results, matrices = [], {}
    for k, by_seed in all_probs.items():
        cms = {s: confusion(y, p) for s, p in by_seed.items()}
        stack = np.stack([cms[str(s)] for s in S])
        scores = score_cm(stack)
        stats = {s: score_cm(m) for s, m in cms.items()}
        stats.update(mean=scores.mean(0), sd=scores.std(0, ddof=1))
        cms.update(mean=stack.mean(0), sd=stack.std(0, ddof=1))
        matrices[k] = {s: m.tolist() for s, m in cms.items()}
        for name, v in stats.items():
            results.append(dict(model=k, run=name, **dict(zip(FIELDS, v))))
            print(k, name, "accuracy, macro-F1, neutral F1", *(round(v[i], 7) for i in (0, 1, -1)))
    write(root / "metrics.csv", results)
    dump(root / "confusions.json", dict(rows="truth", columns="prediction", labels=L, matrices=matrices))
    return results
