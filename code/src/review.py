"""Audit annotation disagreements without using any test labels."""
from collections import Counter
from itertools import combinations

from src.audit import OUT, table


def analyze(local, full, train, rows, roles):
    expanded = {g: c for c in full for g in c}
    audit_rows, pairs, bridges = [], [], []
    for c in local:
        if len({train[g] for g in c}) == 1:
            continue
        all_members = expanded[c[0]]
        added = [g for g in all_members if g in train and g not in c]
        audit_rows.append(dict(group=c[0], size=len(c), members=" ".join(c),
                               labels=" ".join(train[g] for g in c), split=roles[c[0]],
                               via_test=" ".join(added),
                               test_nodes=" ".join(g for g in all_members if g not in train)))
        if added:
            for g in all_members:
                bridges.append(dict(guid=g, source=roles.get(g, "test"), image=rows[g]["image"],
                                    raw_text=rows[g]["raw_text"], text=rows[g]["text"]))
        for a, b in combinations(c, 2):
            if train[a] == train[b]:
                continue
            image = rows[a]["image"] == rows[b]["image"]
            for key in ("raw_text", "text"):
                equal = rows[a][key] == rows[b][key]
                if not (equal or image):
                    continue
                kind = "both" if equal and image else "image_only" if image else "text_only"
                pairs.append(dict(basis=key, kind=kind, group=c[0], a=a, b=b,
                                  label_a=train[a], label_b=train[b]))
    table(OUT / "conflicts.csv", audit_rows)
    table(OUT / "pairs.csv", pairs)
    table(OUT / "bridges.csv", bridges, ["guid", "source", "image", "raw_text", "text"])
    stats = {}
    for key in ("raw_text", "text"):
        stats[key] = {}
        for kind in ("text_only", "image_only", "both"):
            part = [r for r in pairs if r["basis"] == key and r["kind"] == kind]
            stats[key][kind] = dict(pairs=len(part), guids=len({r[k] for r in part for k in ("a", "b")}),
                                    components=len({r["group"] for r in part}))
    return dict(distribution=Counter(r["size"] for r in audit_rows),
                samples=sum(r["size"] for r in audit_rows), pair_stats=stats)


def check_intersections(parts, rows, membership, global_ids):
    def values(ids, key):
        if key in ("train_group", "group"):
            return {(membership if key == "train_group" else global_ids)[g] for g in ids}
        return {rows[g][key] for g in ids}

    intersections = {}
    for a, b in combinations(parts, 2):
        scores = intersections[a + "/" + b] = {}
        for key in ("guid", "image", "raw_text", "processed_sha256", "text", "train_group", "group"):
            scores[key] = len(values(parts[a], key) & values(parts[b], key))
        if any(scores.values()):
            raise ValueError(f"Overlap between {a} and {b}: {scores}")
    return intersections
