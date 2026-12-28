"""Post-selection diagnostics only. Keep the original three coverage levels."""
from analyze42 import folder
from review42 import C, S, R, P4, y, np, pred, read, write


def main():
    rows=[]
    prior={(int(r["seed"]),int(r["count"])):float(r["risk"])
           for r in read(P4/"risk.csv") if r["key"]=="E8"}
    for k in [r["key"] for r in read(R/"comparison.csv")]:
        start=len(rows)
        for s in S:
            base=pred(folder("E8",s)/"predictions.csv")
            p=pred(folder(k,s)/"predictions.csv")
            high=(y==2)&(base.argmax(1)!=y)&(base.max(1)>=C["coverage"])
            errors=p.argmax(1)!=y
            conf=p.max(1)
            ordered=np.argsort(-conf,kind="stable")
            row=dict(key=k,seed=s,base_neutral_high=int(high.sum()),
                     corrected=int((high&~errors).sum()),
                     still_wrong_below=int((high&errors&(conf<C["coverage"])).sum()),
                     still_wrong_high=int((high&errors&(conf>=C["coverage"])).sum()),
                     new_high=int((~high&(y==2)&errors&(conf>=C["coverage"])).sum()))
            assert row["base_neutral_high"]==row["corrected"]+row["still_wrong_below"]+row["still_wrong_high"]
            for n in (96,240,383):
                r=errors[ordered[:n]].mean()
                if k=="E8":
                    np.testing.assert_allclose(r,prior[s,n])
                row[f"risk_{n}"]=r
            rows.append(row)
        d=rows[start:]
        print(k, *[sum(r[q] for r in d) for q in list(d[0])[2:7]],
              *[round(100*np.mean([r[q] for r in d]),3) for q in list(d[0])[7:]])
    write(R/"risk_transitions.csv",rows)


if __name__=="__main__":
    main()
