"""Independent audit using ZIP members, a graph traversal and byte comparisons."""
import csv
import hashlib
import json
import unicodedata
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

BASE = Path("data/processed")
OUT = Path("outputs")


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def connected(ids, image, norm):
    """Independent graph traversal, no union-find or pipeline imports."""
    buckets = defaultdict(list)
    for g in ids:
        buckets["i", image[g]].append(g)
        buckets["t", norm[g]].append(g)
    links = defaultdict(set)
    for bucket in buckets.values():
        for g in bucket[1:]:
            links[bucket[0]].add(g)
            links[g].add(bucket[0])
    visited = {}
    for root in sorted(ids, key=int):
        if root in visited:
            continue
        stack = [root]
        while stack:
            v = stack.pop()
            if v not in visited:
                visited[v] = root
                stack.extend(links[v])
    return visited


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    cfg = json.loads(Path("configs/split_config.yaml").read_text())
    summary = json.loads((OUT / "summary.json").read_text())
    files = {r["guid"]: r for r in read(OUT / "files.csv")}
    groups = read(BASE / "groups.csv")
    splits = {}
    for name in ("inner_train", "inner_val", "train", "val", "test"):
        path = BASE / f"{name}_guids.txt"
        ids = path.read_text().splitlines()
        assert len(ids) == len(set(ids))
        splits[name] = set(ids)
        if name in cfg["frozen_sha256"]:
            h = digest(path.read_bytes())
            assert h == cfg["frozen_sha256"][name]
            print("Frozen", name, h)
    raw, converted, norm, image = {}, {}, {}, {}
    evidence = {r["guid"]: r for r in read(OUT / "decodings.csv")}
    with zipfile.ZipFile("project5.zip") as z:
        tags = dict(csv.reader(z.read("project5/train.txt").decode("ascii").splitlines()[1:]))
        test = [x.partition(b",")[0].decode("ascii")
                for x in z.read("project5/test_without_label.txt").splitlines()[1:]]
        assert (BASE / "test_guids.txt").read_text().splitlines() == test
        assert not tags.keys() & set(test)
        assert len(files) == len(list((BASE / "utf8").glob("*.txt")))
        for g, r in files.items():
            b = raw[g] = z.read(f"project5/data/{g}.txt")
            image[g] = digest(z.read(f"project5/data/{g}.jpg"))
            assert image[g] == r["image"] and digest(b) == r["raw_text"]
            result = converted[g] = (BASE / "utf8" / f"{g}.txt").read_bytes()
            value = result.decode()
            assert value.strip() and digest(result) == r["processed_sha256"]
            if g in ("3323", "4499", "5084"):
                assert r["codec"] == "gb18030" and r["confidence"] == "uncertain_override"
                assert bytes.fromhex(evidence[g]["raw_hex"]) == b
                assert evidence[g]["gb18030"] == b.decode("gb18030")
                if g != "5084":
                    assert evidence[g]["utf8"] == b.decode()
            if g == "5084":
                original = b.decode("gb18030")
                assert len(original) == len(value)
                changes = [(a, c) for a, c in zip(original, value) if a != c]
                assert len(changes) == int(r["replaced"]) == 4
                assert all(unicodedata.category(a) == "Co" and c == " " for a, c in changes)
                assert not any(unicodedata.category(c) == "Co" for c in value)
                assert r["operation"] == "lossy_cleanup"
            else:
                assert value.encode(r["codec"]) == b and r["operation"] == "lossless_transcode"
            norm[g] = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
            assert digest(norm[g].encode()) == r["text"]
    assert "炉500" in converted["3323"].decode() and "(笑)" in converted["4499"].decode()
    print("Lossless round trips", len(files)-1, "lossy 5084: 4 PUA to spaces; overrides OK")
    print("Test order preserved", len(test))
    local = connected(tags, image, norm)
    full = connected(tags.keys() | set(test), image, norm)
    assert splits["inner_train"] | splits["inner_val"] == splits["train"]
    assert splits["train"] | splits["val"] == tags.keys()
    parts = {k: splits[k] for k in ("inner_train", "inner_val", "val")}
    for a, b in combinations(parts, 2):
        for column in (image, raw, converted, norm, local, full):
            assert not {column[g] for g in parts[a]} & {column[g] for g in parts[b]}
        assert not parts[a] & parts[b]
        print(a, b, "GUID/image/raw/processed/normalized/train_graph/full_graph disjoint")
    for name, ids in parts.items():
        role = "holdout" if name == "val" else name
        counts = Counter(tags[g] for g in ids)
        assert counts == summary[role]["labels"]
        print(role, len(ids), sorted(counts.items()))
    by_group = defaultdict(list)
    for g, key in local.items():
        by_group[key].append(g)
    conflicts = {k: sorted(v, key=int) for k, v in by_group.items() if len({tags[g] for g in v}) > 1}
    listed = read(OUT / "conflicts.csv")
    assert {r["group"]: r["members"].split() for r in listed} == conflicts
    assert len(groups) == len(full) == len({r["guid"] for r in groups})
    for r in groups:
        g = r["guid"]
        assert r["group"] == full[g] and r["train_group"] == local.get(g, "")
        assert r["split"] == ("holdout" if g in splits["val"] else
                              "test" if g in splits["test"] else
                              "inner_val" if g in splits["inner_val"] else "inner_train")
        assert r["conflict"] == (str(int(local[g] in conflicts)) if g in tags else "")
    print("Components", len(by_group), "conflicts", len(conflicts),
          "members", sum(map(len, conflicts.values())), "sizes", sorted(Counter(map(len, conflicts.values())).items()))
    old = {full[g] for v in conflicts.values() for g in v}
    added = {g for g in tags if full[g] in old and local[g] not in conflicts}
    print("Additional training GUIDs via test nodes", sorted(added))
    assert added == {g for r in listed for g in r["via_test"].split()}
    # Compare all unordered training pairs, independently of component membership.
    expected = set()
    for a, b in combinations(sorted(tags, key=int), 2):
        if tags[a] == tags[b]:
            continue
        same = image[a] == image[b]
        for basis, texts in (("raw_text", raw), ("text", norm)):
            if texts[a] == texts[b]:
                expected.add((basis, "both" if same else "text_only", a, b))
            elif same:
                expected.add((basis, "image_only", a, b))
    pairs = read(OUT / "pairs.csv")
    assert len(expected) == len(pairs)
    assert {(p["basis"], p["kind"], p["a"], p["b"]) for p in pairs} == expected
    with zipfile.ZipFile("project5.zip") as z:
        for p in pairs:
            a, b = p["a"], p["b"]
            assert (tags[a], tags[b]) == (p["label_a"], p["label_b"])
            if p["kind"] != "text_only":
                assert z.read(f"project5/data/{a}.jpg") == z.read(f"project5/data/{b}.jpg")
    print("All-pairs check", sorted(Counter((b, k) for b, k, _, _ in expected).items()))
    print("PASS")


if __name__ == "__main__":
    main()
