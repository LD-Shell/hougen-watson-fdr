"""Runs at the intended outlet, a negative correlation and the sign of the slope for C.

Three additions to design.py for weak inhibition and a standard deviation of 0.10
in log rate, each with 10,000 simulations.

outlet    Twelve runs at the outlet composition for 80% conversion follow the first
          12 runs. The dual-site case reuses the seeds of design.py and the
          single-site case those of scenarios.py, so the comparisons are paired.
negative  The four designs of design.py when pA and pC have a correlation of -0.95,
          as when conversion varies at constant total pressure.
sign      Fraction of simulations in which the test selected C with a positive slope.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import design as ds
from design import np
import pandas as pd
from scenarios import CASES, SEEDLABEL as SCENARIO_SEED, median_interval

SIGMA=0.10
REPS=ds.REPS
WEAK=(1,1,.25,0)
STUDIES={
    # study: (rate law, correlation of pA and pC, seed for each replicate)
    "dual_site":(ds.FAMILY,ds.RHO,lambda i:ds.cell_seed(ds.SEEDLABEL,.25,SIGMA,i)),
    "single_site":(CASES["single_site_0.25"][0],ds.RHO,lambda i:ds.cell_seed(SCENARIO_SEED,"single_site_0.25",i)),
    "negative":(ds.FAMILY,-ds.RHO,lambda i:ds.cell_seed("hw-cace-negative-v1",i)),
}

def one(job):
    study,rep=job
    family,rho,seed=STUDIES[study]
    rng=np.random.default_rng(seed(rep))
    arms=ds.allocate(rng,rho)
    noise=np.exp(SIGMA*rng.standard_normal(2*ds.N))
    perm=int(rng.integers(0,2**31-1))
    if study!="negative":
        arms["outlet"]=np.vstack([arms["repeat"][:ds.N],np.tile(ds.targets()[1],(ds.N,1))])
    K={s:ds.strength_to_K(d,*ds.RANGES[s]) for s,d in zip(ds.SPECIES,WEAK) if d>0}
    test=ds.mapping(ds.targets())
    true=family.rate(test,ds.A_TRUE,K)
    rows=[]
    for arm,X in arms.items():
        p=ds.mapping(X)
        fits,choices,beta=ds.supports(p,family.rate(p,ds.A_TRUE,K)*noise,perm,tuple(K),family)
        for method in ("FL_BY","BIC","AIC","full"):
            s=choices[method]
            ratio=true/fits[s].predict(family,test)
            rows.append(dict(study=study,rep=rep,design=arm,method=method,terms="".join(x[-1] for x in s),
                             FDP=len(set(s)-set(K))/max(1,len(s)),selected_C=int("P_C" in s),
                             positive_C=int("P_C" in s and beta["P_C"]>0),ratio50=ratio[0],ratio80=ratio[1]))
    return rows

def check_paired(d):
    """The designs shared with the earlier studies reproduce their saved decisions."""
    a=pd.read_csv(ds.OUT/"design_records.csv.gz",keep_default_na=False)
    a=a[(a.sigma==SIGMA)&(a.delta_C==.25)].assign(study="dual_site")
    b=pd.read_csv(ds.OUT/"scenario_records.csv.gz",keep_default_na=False,low_memory=False)
    b=b[b.case=="single_site_0.25"].assign(study="single_site")
    keys=["study","rep","design","method"]
    old=pd.concat([a,b])[keys+["terms","ratio80"]]
    m=d.merge(old,on=keys,suffixes=("","_old"))
    assert len(m)==2*4*4*REPS and (m.terms==m.terms_old).all()
    np.testing.assert_allclose(m.ratio80,m.ratio80_old.astype(float),rtol=1e-8)

def summarize(g):
    e=100*(g.ratio80-1)
    low,high=median_interval(e.abs())
    return pd.Series(dict(n=len(g),FDP=g.FDP.mean(),selected_C=g.selected_C.mean(),positive_C=g.positive_C.mean(),
                          median_pct50=100*(g.ratio50-1).abs().median(),median_pct80=e.abs().median(),
                          median_low=low,median_high=high,p90_pct80=e.abs().quantile(.9),too_small=(e<0).mean()))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    jobs=[(s,i) for s in STUDIES for i in range(REPS)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        d=pd.DataFrame([r for rows in pool.map(one,jobs,chunksize=20) for r in rows])
    check_paired(d)
    d.to_csv(ds.OUT/"operating_point_records.csv.gz",index=False)
    t=d.groupby(["study","design","method"],sort=False)[d.columns[4:].tolist()].apply(summarize).reset_index()
    t.astype({"n":int}).to_csv(ds.OUT/"operating_point.csv",index=False)
    print(t.round(4).to_string(index=False))

if __name__=="__main__":
    main()
