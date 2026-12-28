"""Offline replay from locked, label-free predictions and the separate truth table."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from collections import Counter
from phase5_common import (S, FINAL, BASE, BOTH, L, PROC, SPEC, HOLD, TEST, LOCK, Path, np, sha,
                           manifest, internal, obj, dump, write, read, digest, predictions,
                           FIELDS, summaries, score_cm)


def splits():
    cfg = obj(SPEC)
    train, val = internal()
    h = manifest("val", 801, cfg["holdout"]["manifest_sha256"])
    t = manifest("test", 511)
    assert len(set(train+val+h+t)) == 4511
    assert set(train+val) == set(manifest("train", 3199, obj(Path("configs/split_config.yaml"))["frozen_sha256"]["train"]))
    return h, t


def verify_lock():
    receipt = obj(LOCK)
    assert receipt["config"] == digest(SPEC)
    for name, checksum in receipt["files"].items():
        assert digest(Path(name)) == checksum, name
    assert digest(PROC / "val_guids.txt") == receipt["holdout_order"]
    assert digest(PROC / "test_guids.txt") == receipt["official_order"]
    return receipt


def groups(ids):
    data = read(PROC / "groups.csv")
    byid = {r["guid"]:r["train_group"] for r in data if r["split"] == "holdout"}
    assert set(byid) == set(ids) and all(byid.values())
    other = {r["train_group"] for r in data if r["split"] in ("inner_train", "inner_val")}
    assert set(byid.values()).isdisjoint(other)
    return [byid[g] for g in ids]


def paired(y, names, probs):
    cfg = obj(SPEC)["bootstrap"]
    unique, group = np.unique(names, return_inverse=True)
    n = len(unique)
    rng = np.random.default_rng(cfg["seed"])
    draws = rng.multinomial(n, np.ones(n)/n, size=cfg["draws"])
    info = dict(groups=n, samples=len(y), size_histogram=dict(sorted(Counter(Counter(names).values()).items())),
                weight_sha256=sha(draws.astype("<i4").tobytes()), **cfg)
    w = np.vstack([np.ones(n), draws])
    scores = {}
    for k, series in probs.items():
        sims = {}
        for s, p in series.items():
            counts = np.zeros((n, 9))
            np.add.at(counts, (group, 3*y+p.argmax(1)), 1)
            sims[s] = score_cm((w @ counts).reshape(-1, 3, 3))
        sims["mean"] = np.mean([sims[str(s)] for s in S], 0)
        scores[k] = sims
    intervals = []
    for s in scores[FINAL]:
        a, b = scores[FINAL][s], scores[BASE][s]
        for key, values in [(FINAL, a), (BASE, b), ("E10_1_minus_E8", a-b)]:
            lo, hi = np.quantile(values[1:], [0.025, 0.975], axis=0)
            for j, field in enumerate(FIELDS):
                intervals.append(dict(run=s, comparison=key, metric=field,
                                      estimate=values[0, j], lower=lo[j], upper=hi[j]))
    dump(HOLD / "bootstrap.json", info)
    write(HOLD / "intervals.csv", intervals)
    print("Group bootstrap", info)
    for r in intervals:
        if r["run"] == "ensemble" and r["comparison"] == "E10_1_minus_E8":
            print(r)


def score():
    verify_lock()
    ids, _ = splits()
    group_ids = groups(ids)
    truth = read(HOLD / "truth.csv")
    assert [r["guid"] for r in truth] == ids and [r["train_group"] for r in truth] == group_ids
    y = np.array([L.index(r["truth"]) for r in truth])
    probs = {k:predictions(HOLD, k, ids) for k in BOTH}
    summaries(HOLD, probs, y)
    paired(y, group_ids, probs)
    h = {k:p["ensemble"].argmax(1) for k, p in probs.items()}
    changes = []
    for i, row in enumerate(truth):
        a = bool(h[FINAL][i] == y[i])
        b = bool(h[BASE][i] == y[i])
        changes.append(dict(**row, **{k:L[p[i]] for k, p in h.items()},
                            fixed=int(a and not b), harmed=int(b and not a), net=int(a)-int(b)))
    write(HOLD / "ensemble_changes.csv", changes)


if __name__ == "__main__":
    score()
