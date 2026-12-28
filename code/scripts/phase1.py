import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from src.review import analyze, check_intersections
from src.audit import CFG, OUT, PROC, audit, save, table


def buckets(ids, rows, field):
    index = defaultdict(list)
    for g in sorted(ids, key=int):
        index[rows[g][field]].append(g)
    return [v for v in index.values() if len(v) > 1]


def groups(ids, rows):
    parent = {g: g for g in ids}

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for field in ("image", "text"):
        for group in buckets(ids, rows, field):
            for g in group[1:]:
                parent[root(g)] = root(group[0])
    result = defaultdict(list)
    for g in sorted(ids, key=int):
        result[root(g)].append(g)
    return list(result.values())


def split(train, components, seed, fraction):
    rng = random.Random(seed)
    target = {k: round(v * fraction) for k, v in Counter(train.values()).items()}
    need = target.copy()
    val = set()
    rng.shuffle(components)
    # Draw whole duplicate groups first. Fill the exact class quotas with singleton GUIDs.
    for group in sorted(components, key=len, reverse=True):
        if len(group) > 1 and rng.random() >= fraction:
            continue
        counts = Counter(train[g] for g in group)
        if all(need[k] >= v for k, v in counts.items()):
            val.update(group)
            for k, v in counts.items():
                need[k] -= v
    if any(need.values()):
        raise ValueError(f"Unfilled quotas {need}. Keep groups intact and review seed alternatives.")
    return train.keys() - val, val


def main():
    train, test, rows = audit()
    official = train.keys() | test.keys()
    local = groups(train, rows)
    full = groups(official, rows)
    frozen = []
    for name in ("train", "val"):
        path = PROC / (name + "_guids.txt")
        if hashlib.sha256(path.read_bytes()).hexdigest() != CFG["frozen_sha256"][name]:
            raise ValueError(f"Frozen manifest changed: {path}")
        frozen.append(set(path.read_text().splitlines()))
    fit, val = frozen
    assert (fit, val) == split(train, local.copy(), CFG["seed"], CFG["validation_fraction"])
    inner, dev = split({g: train[g] for g in fit}, groups(fit, rows),
                       CFG["inner_seed"], CFG["inner_fraction"])
    parts = dict(inner_train=inner, inner_val=dev, holdout=val)
    assert inner | dev == fit and fit | val == train.keys()
    assert not train.keys() & test.keys()
    membership = {g: c[0] for c in local for g in c}
    global_ids = {g: c[0] for c in full for g in c}
    intersections = check_intersections(parts, rows, membership, global_ids)
    for name in ("inner_train", "inner_val", "test"):
        ids = list(test) if name == "test" else sorted(parts[name], key=int)
        save(PROC / (name + "_guids.txt"), "".join(g + "\n" for g in ids))
    roles = {g: name for name, ids in parts.items() for g in ids}
    conflicts = {g for c in local if len({train[g] for g in c}) > 1 for g in c}
    records = []
    for c in full:
        for g in c:
            records.append(dict(guid=g, group=c[0], train_group=membership.get(g, ""),
                                size=len(c), conflict=int(g in conflicts) if g in train else "",
                                split=roles.get(g, "test")))
    table(PROC / "groups.csv", records)
    summary = dict(conflict_analysis=analyze(local, full, train, rows, roles),
                   intersections=intersections, train_groups=len(local))
    dup = []
    for name, ids in [("train_all", train), ("test", test), ("extra", rows.keys()-official),
                      ("official", official), ("archive", rows), ("train", fit), *parts.items()]:
        s = summary[name] = {"n": len(ids)}
        if name in ("train_all", "train", *parts):
            s["labels"] = Counter(train[g] for g in ids)
        for f in ("utf8_fail", "gbk_fail", "cp1252_fail", "repeated_q", "ellipsis", "questions"):
            s[f] = sum(rows[g][f] for g in ids)
        for f in ("codec", "confidence", "flags", "operation"):
            s[f] = Counter(rows[g][f] for g in ids)
        for field in ("image", "raw_text", "text", "component"):
            sets = ([c for c in groups(ids, rows) if len(c) > 1] if field == "component"
                    else buckets(ids, rows, field))
            conflicts = cross = 0
            for c in sets:
                tags = {train[g] for g in c if g in train}
                conflicts += len(tags) > 1
                cross += bool(train.keys() & set(c) and test.keys() & set(c))
                dup.append(dict(scope=name, field=field, guids=" ".join(c), labels=" ".join(sorted(tags))))
            s[field] = dict(groups=len(sets), copies=sum(len(c)-1 for c in sets),
                            conflicts=conflicts, cross=cross, largest=max(map(len, sets), default=1))
    table(OUT / "duplicates.csv", dup)
    with open("project5.zip", "rb") as f:
        # Use the same bytes on Python 3.10, where hashlib.file_digest is unavailable.
        archive = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            archive.update(block)
        summary["zip_sha256"] = archive.hexdigest()
    save(OUT / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(summary["zip_sha256"])
    for key in ("train_all", "train", *parts, "test"):
        print(key, summary[key]["n"], summary[key].get("labels", {}))
    print(summary["conflict_analysis"])
    print(intersections)


if __name__ == "__main__":
    main()
