"""Rebuild the numeric tables and check the saved Phase 5 notes."""
from phase5_common import Path, L, S, BOTH, FINAL, VAL, R, HOLD, FIELDS, read

NOTES = Path("docs/phase5_results.md")


def row(*values):
    return "| "+" | ".join(map(str,values))+" |"


def pc(v):
    return f"{100*float(v):.2f}"


def tables():
    pairs = {(r["subset"],r["truth"]):r for r in read(VAL/"paired_counts.csv") if r["seed"]=="pooled"}
    results = {q:[] for q in ("PAIRS","ABLATION","SCORES","CI","CHANGES","COSTS")}
    for m,name in [("agree","一致"),("disagree","分歧"),("all","总计")]:
        a = pairs[m,"all"]
        results["PAIRS"].append(row(name,a["n"],a["fixed"],a["harmed"],a["net"],
                                    *[pairs[m,l]["net"] for l in L]))
    runs = {**{str(s):str(s) for s in S},"mean":"均值","sd":"样本标准差","ensemble":"概率集成"}
    internal = {(r["model"],r["run"]):r for r in read(VAL/"metrics.csv")}
    for s,label in runs.items():
        a = [internal[k,s] for k in (FINAL,FINAL+"_text",FINAL+"_image")]
        results["ABLATION"].append(row(label,
            *[pc(t["accuracy"])+" / "+pc(t["macro_f1"]) for t in a],
            " / ".join(pc(t["neutral_f1"]) for t in a)))
    holdout = {(r["model"],r["run"]):r for r in read(HOLD/"metrics.csv")}
    for k in BOTH:
        for s,label in runs.items():
            d = holdout[k,s]
            results["SCORES"].append(row(k,label,pc(d["accuracy"]),pc(d["macro_f1"]),
                *[" / ".join(pc(d[l+"_"+m]) for m in ("precision","recall","f1")) for l in L]))
    intervals = {(r["comparison"],r["metric"]):r for r in read(HOLD/"intervals.csv") if r["run"]=="ensemble"}
    for f in FIELDS:
        values = []
        for k in [*BOTH,"E10_1_minus_E8"]:
            a = intervals[k,f]
            z = [100*float(a[c]) for c in ["estimate","lower","upper"]]
            b = [f"{v:.2f}" if k in BOTH else f"{v:+.2f}" for v in z]
            values.append(f"{b[0]} [{b[1]}, {b[2]}]")
        results["CI"].append(row(f.replace("_"," ").title().replace("Macro F1","Macro-F1"),*values))
    changes = read(HOLD/"ensemble_changes.csv")
    for l in L:
        subset = [r for r in changes if r["truth"]==l]
        results["CHANGES"].append(row(l,*[sum(int(a[q]) for a in subset) for q in ("fixed","harmed","net")]))
    for a in read(R/"costs.csv"):
        results["COSTS"].append(row(a["split"],a["samples"],
            *[f"{float(a[q]):.3f}" for q in ("seconds","ms_per_item","encoding_seconds","head_seconds","peak_mib")]))
    return {k:"\n".join(lines) for k,lines in results.items()}


if __name__=="__main__":
    content = NOTES.read_text(encoding="utf8")
    for name,table in tables().items():
        assert table in content,name
        print(name,"verified")
