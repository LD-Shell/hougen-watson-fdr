"""Direction and spread of the error in catalyst mass at 80% conversion.

Covers every case with a standard deviation of 0.10 in log rate. The first table
gives the fraction of simulations in which the fitted mass is smaller than the
true mass, the median signed error and the 90th percentile of the absolute
percentage error. The second separates the simulations by the terms selected.
"""
import design as ds
import pandas as pd

METHODS=("FL_BY","BIC","AIC","full")
COLS=["case","design","method","terms","ratio80"]

def read(name):
    return pd.read_csv(ds.OUT/name,keep_default_na=False,low_memory=False)

def records():
    d=read("design_records.csv.gz")
    d=d[d.sigma==.1]
    f=read("pressure_records.csv.gz").assign(design="fixed")
    for x in (d,f):
        x["case"]=[f"dual_site_{v:g}_0.1" for v in x.delta_C]
    t=read("targeted_records.csv.gz")
    t=t[~t.case.str.endswith("_0.05")]
    x=pd.concat([d[COLS],f[COLS],read("scenario_records.csv.gz")[COLS],t[COLS]],ignore_index=True)
    x=x[x.method.isin(METHODS)]
    return x.assign(error=100*(x.ratio80.astype(float)-1))

def summary(g):
    return pd.Series(dict(n=len(g),too_small=(g.error<0).mean(),median_signed=g.error.median(),
                          p90_pct80=g.error.abs().quantile(.9)))

def main():
    x=records()
    keys=["case","design","method"]
    t=x.groupby(keys,sort=False)[["error"]].apply(summary).reset_index()
    assert (t.n==ds.REPS).all()
    t.astype({"n":int}).to_csv(ds.OUT/"sizing_direction.csv",index=False)
    x=x[x.method!="full"]
    has={s:x.terms.str.contains(s) for s in "ABC"}
    x["selected"]="other"
    x.loc[has["A"]&has["B"]&has["C"],"selected"]="A, B and C"
    x.loc[has["A"]&has["B"]&~has["C"],"selected"]="A and B without C"
    x.loc[~has["A"],"selected"]="without A"
    s=x.groupby(keys+["selected"],sort=False)[["error"]].apply(summary).reset_index()
    s.insert(5,"share",s.n/ds.REPS)
    s.astype({"n":int}).to_csv(ds.OUT/"sizing_direction_terms.csv",index=False)
    print(t[t.design=="coupled"].pivot(index="case",columns="method",values="p90_pct80").round(1).to_string())

if __name__=="__main__":
    main()
