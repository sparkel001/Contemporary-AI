"""Recompute diagnostics on inner_val from predictions only, without loading training labels."""
from phase5_common import (VAL, BASE, BOTH, FINAL, L, S, LABEL, internal, old, read,
                           read_p, mean_p, predictions, summaries, write, np)


def diagnostics():
    _, ids = internal()
    labels = [r["truth"] for r in read(old(BASE, S[0]))]
    y = np.array([L.index(t) for t in labels])
    rows, results = [], []
    for s in S:
        p = {k: read_p(old(k, s), ids, labels) for k in ["E1", "E3", BASE, FINAL]}
        h = {k: a.argmax(1) for k, a in p.items()}
        same = h["E1"] == h["E3"]
        fixed = (h[BASE] != y) & (h[FINAL] == y)
        harmed = (h[BASE] == y) & (h[FINAL] != y)
        for i, g in enumerate(ids):
            row = dict(guid=g, seed=s, truth=labels[i], subset="agree" if same[i] else "disagree",
                       fixed=int(fixed[i]), harmed=int(harmed[i]), net=int(fixed[i])-int(harmed[i]))
            for k in p:
                row[k] = L[h[k][i]]
                row.update({k+"_"+l: a for l, a in zip(L, p[k][i])})
            rows.append(row)
    for s in [*S, "pooled"]:
        for sub in ["agree", "disagree", "all"]:
            for truth in ["all", *L]:
                r = [a for a in rows if (s == "pooled" or a["seed"] == s)
                     and sub in ("all", a["subset"]) and truth in ("all", a["truth"])]
                result = dict(seed=s, subset=sub, truth=truth, n=len(r),
                              **{k: sum(b[k] for b in r) for k in ("fixed", "harmed", "net")})
                results.append(result)
                if s == "pooled":
                    print(result)
    write(VAL / "paired_guids.csv", rows)
    write(VAL / "paired_counts.csv", results)
    return ids, y, labels


def main():
    ids, y, labels = diagnostics()
    all_probs = {}
    for k in [*BOTH, FINAL+"_text", FINAL+"_image"]:
        series = predictions(VAL, k, ids)
        if k in BOTH:
            original = [read_p(old(k, s), ids, labels) for s in S]
            for s, p in zip(S, original):
                np.testing.assert_allclose(series[str(s)], p, atol=1e-6, rtol=0)
                np.testing.assert_array_equal(series[str(s)].argmax(1), p.argmax(1))
            original_avg = mean_p(original)
            np.testing.assert_array_equal(original_avg.argmax(1), series["ensemble"].argmax(1))
            # Use the historical probabilities for the independent full-pair recomputation.
            series = {**{str(s): a for s, a in zip(S, original)}, "ensemble": original_avg}
        all_probs[k] = series
    scores = summaries(VAL, all_probs, y)
    drops = []
    for d in scores:
        if d["model"] not in BOTH and d["run"] != "sd":
            full = next(a for a in scores if a["model"] == FINAL and a["run"] == d["run"])
            drops.append({j: v if j in ("model", "run") else full[j]-v for j, v in d.items()})
    write(VAL / "full_minus_masked.csv", drops)


if __name__ == "__main__":
    main()
