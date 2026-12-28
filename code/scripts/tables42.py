"""Render the numerical tables in the Phase 4.2 development notes."""
from statistics import mean
from review42 import R, S, read


def rows(name):
    return read(R/(name+".csv"))


def pc(x):
    return f"{100*float(x):.2f}"


def line(*values):
    return "| "+" | ".join(map(str,values))+" |"


def tables():
    all_rows={r["key"]:r for r in rows("comparison")}
    paired={r["key"]:r for r in rows("paired") if r["metric"]=="macro_f1"}
    keys=["E1","E3","E4","E5","E6","E7","E8","E9"]
    keys.extend(k for k in all_rows if k not in keys)
    result={k:[] for k in ["COMPARISON","RISK","RANK","MASK","COST"]}
    for k in keys:
        r=all_rows[k]
        ci="对照"
        if k in paired:
            delta,lo,hi=[100*float(paired[k][x]) for x in ("delta","lo","hi")]
            ci=f"{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        result["COMPARISON"].append(line(k+("（诊断）" if r["eligible"]=="0" else ""),
            pc(r["macro_f1"])+" ± "+pc(r["macro_f1_sd"]),
            *[pc(r[f]) for f in ["accuracy","positive_f1","negative_f1","neutral_f1"]],ci))
        if k in ["E8","E10_0","E10_1"]:
            result["RISK"].append(line(k,
                " / ".join(pc(r["neutral_"+f]) for f in ("precision","recall","f1")),
                *[" / ".join(str(round(len(S)*float(r[f]))) for f in pair)
                  for pair in [("neutral_tp","neutral_fp"),("high_errors","high_n")]],
                " / ".join(pc(r[f]) for f in ("high_risk","high_coverage")),
                " / ".join(f"{float(r[f]):.4f}" for f in ("brier","ece"))))
        if k in ["E8","E10_0","E10_1","E12-V_0"]:
            eligible=[t for t in rows("risk_transitions") if t["key"]==k]
            result["RANK"].append(line(k,*[pc(mean(float(t["risk_"+n]) for t in eligible))+"%"
                                           for n in ["96","240","383"]]))
        if k in ["E8","E11_0","E11_1"]:
            modes={t["mode"]:t for t in rows("robustness") if t["key"]==k}
            result["MASK"].append(line(k,*[pc(modes[m]["macro_f1"])+" / "+pc(modes[m]["accuracy"])
                                           for m in ["full","text","image","perm"]]))
        if "_" in k:
            costs={int(t["seed"]):t for t in rows("costs") if t["key"]==k}
            def value(field,reduce=mean):
                return reduce(float(costs[s][field]) for s in S)
            result["COST"].append(line(k," / ".join(costs[s]["epoch"] for s in S),
                f"{value('seconds'):.2f}",f"{value('mean_epoch_s'):.2f}",f"{value('validation_ms'):.3f}",
                f"{value('peak_mib',max):.2f}",pc(value("best_train_f1")),pc(value("last_val_f1"))))
    return {k:"\n".join(v) for k,v in result.items()}


if __name__=="__main__":
    for title,table in tables().items():
        print(title,table,sep="\n")
