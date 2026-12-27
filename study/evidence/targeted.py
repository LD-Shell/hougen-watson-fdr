"""Compare designs aimed at the product term with the sequential D-optimal design.

The first 12 runs, rate errors and permutation seeds are those of design.py and
scenarios.py, so every result is paired with the saved records. The candidates
for the next 12 runs are the 16 combinations of the pressure limits.

Ds            maximizes the precision of the slope for C, assuming equal variances
weighted_D    maximizes the determinant with weights 1/H^2
weighted_Ds   maximizes the precision of the slope for C with weights 1/H^2
weighted_Ds_170   as weighted_Ds, but at a total pressure of 170 kPa

H is the denominator of the rate equation. Its adsorption constants are estimated
by fitting all four terms to the first 12 rates. With multiplicative errors,
weighting by 1/H^2 gives the local D-optimal and Ds-optimal criteria for the
nonlinear model of the log rate. The comparison was added after design.py and
scenarios.py had been run.
"""
import argparse
import csv
import gzip
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor

import design as ds
from design import np
import scenarios as sc
from pressure_check import VERTICES
from summarize_design import ci
import pandas as pd

ARMS=("Ds","weighted_D","weighted_Ds","weighted_Ds_170")
MAIN={f"dual_site_{d:g}_{s:g}":(d,s) for d in ds.DELTAS for s in ds.SIGMAS}
CASES=(*MAIN,*sc.CASES)
KEYS=["case","design","method"]
PARTS=ds.OUT/"targeted_parts"
C=1+ds.SPECIES.index("P_C")

def add_runs(first,candidates,target=None,K=None,count=ds.N):
    """Add runs one at a time. K holds the constants used in the weights."""
    def rows(X):
        Z=np.column_stack((np.ones(len(X)),X))
        return Z if K is None else Z/(1+X@K)[:,None]
    Z,Q=rows(first),rows(candidates)
    info=Z.T@Z
    chosen=[]
    for _ in range(count):
        V=np.linalg.inv(info)
        QV=Q@V
        gain=np.sum(QV*Q,axis=1)
        if target is not None:
            # Decrease in the variance of the target slope.
            gain=QV[:,target]**2/(1+gain)
        j=np.flatnonzero(gain>=gain.max()*(1-1.e-12))[0]
        chosen.append(j)
        info+=np.outer(Q[j],Q[j])
    return candidates[chosen]

def setting(case,rep):
    if case in MAIN:
        delta,sigma=MAIN[case]
        return ds.FAMILY,ds.RHO,(1,1,delta,0),sigma,ds.cell_seed(ds.SEEDLABEL,delta,sigma,rep)
    family,rho,strengths=sc.CASES[case]
    return family,rho,strengths,sc.SIGMA,ds.cell_seed(sc.SEEDLABEL,case,rep)

def designs(first,rates,family):
    fit=ds.fit_hw(ds.mapping(first),rates,family,ds.SPECIES)
    K=np.array([fit.K[s] for s in ds.SPECIES])
    return {"Ds":add_runs(first,ds.CORNERS,C),
            "weighted_D":add_runs(first,ds.CORNERS,None,K),
            "weighted_Ds":add_runs(first,ds.CORNERS,C,K),
            "weighted_Ds_170":add_runs(first,VERTICES,C,K)}

def one(case,rep):
    family,rho,strengths,sigma,seed=setting(case,rep)
    rng=np.random.default_rng(seed)
    first=ds.allocate(rng,rho)["coupled"][:ds.N]
    noise=np.exp(sigma*rng.standard_normal(2*ds.N))
    perm_seed=int(rng.integers(0,2**31-1))
    K={s:ds.strength_to_K(d,*ds.RANGES[s]) for s,d in zip(ds.SPECIES,strengths) if d>0}
    truth=tuple(K)
    test=ds.mapping(ds.targets())
    true_rates=family.rate(test,ds.A_TRUE,K)
    start=family.rate(ds.mapping(first),ds.A_TRUE,K)*noise[:ds.N]
    rows=[]
    for arm,extra in designs(first,start,family).items():
        p=ds.mapping(np.vstack((first,extra)))
        r=family.rate(p,ds.A_TRUE,K)*noise
        fits,choices,_=ds.supports(p,r,perm_seed,truth,family)
        failures=sum(int(not f.converged) for f in fits.values())
        for method,selected in choices.items():
            ratio=true_rates/fits[selected].predict(family,test)
            assert np.all(np.isfinite(ratio)) and min(ratio)>0
            false=len(set(selected)-set(truth))
            rows.append(dict(case=case,rep=rep,design=arm,method=method,
                             terms="".join(s[-1] for s in selected),
                             FDP=false/max(1,len(selected)),any_false=int(false>0),
                             exact=int(set(selected)==set(truth)),selected_C=int("P_C" in selected),
                             failures=failures,ratio50=ratio[0],ratio80=ratio[1]))
    return rows

def chunk(job):
    case,start,stop=job
    return [r for i in range(start,stop) for r in one(case,i)]

def simulate(case,pool,reps):
    begin=time.monotonic()
    tmp=PARTS/(case+".tmp")
    count=failed=0
    with gzip.open(tmp,"wt",newline="") as f:
        for rows in pool.map(chunk,[(case,i,min(i+10,reps)) for i in range(0,reps,10)]):
            if not count:
                w=csv.DictWriter(f,fieldnames=rows[0])
                w.writeheader()
            w.writerows(rows)
            count+=len(rows)
            failed+=sum(r["failures"] for r in rows if r["method"]=="full")
    assert count==len(ARMS)*len(ds.METHODS)*reps and not failed
    tmp.replace(PARTS/(case+".csv.gz"))
    print(f"{case}: {reps} simulations in {time.monotonic()-begin:.0f} s",flush=True)

def errors(d):
    d=d.copy()
    for x in ("50","80"):
        d["abs_log"+x]=np.abs(np.log(d["ratio"+x]))
        d["abs_pct"+x]=100*np.abs(d["ratio"+x]-1)
    return d

def summarize(d):
    metrics=["FDP","any_false","exact","selected_C","abs_log50","abs_log80"]
    g=d.groupby(KEYS,sort=False)
    t=g[metrics].mean().join(g[metrics].sem().add_suffix("_se"))
    for x in ("50","80"):
        t["median_pct"+x]=g["abs_pct"+x].median()
        ends=g["abs_pct"+x].apply(sc.median_interval)
        t["median_low"+x]=[v[0] for v in ends]
        t["median_high"+x]=[v[1] for v in ends]
    t["n"]=g.size()
    return t.reset_index()

def saved():
    """Records of the sequential D-optimal design from the two earlier studies."""
    a=pd.read_csv(ds.OUT/"design_records.csv.gz",keep_default_na=False)
    a=a[a.design=="greedy_D"].copy()
    names={v:k for k,v in MAIN.items()}
    a["case"]=[names[k] for k in zip(a.delta_C,a.sigma)]
    b=pd.read_csv(ds.OUT/"scenario_records.csv.gz",keep_default_na=False)
    b=b[b.design=="greedy_D"]
    keep=["case","rep","method","terms","FDP","exact","selected_C","ratio50","ratio80"]
    d=pd.concat([a[keep],b[keep]],ignore_index=True)
    adsorb={**{k:"ABC" if v[0]>0 else "AB" for k,v in MAIN.items()},
            **{k:"".join(s[-1] for s,v in zip(ds.SPECIES,x[2]) if v>0) for k,x in sc.CASES.items()}}
    d["any_false"]=[int(bool(set(t)-set(adsorb[c]))) for t,c in zip(d.terms,d.case)]
    return errors(d)

def median_change(x,y,draws=2000,seed=20261226):
    """Paired percentile bootstrap for a difference between two medians."""
    rng=np.random.default_rng(seed)
    n=len(x)
    out=np.empty(draws)
    for b in range(draws):
        i=rng.integers(0,n,n)
        out[b]=np.median(x[i])-np.median(y[i])
    return np.median(x)-np.median(y),*np.quantile(out,[.025,.975])

def compare(job):
    (case,arm,method),a,b=job
    label=dict(case=case,design=arm,method=method)
    rows=[dict(label,metric=k,**ci((a[k]-b[k]).to_numpy()))
          for k in ("FDP","any_false","exact","selected_C","abs_log80")]
    if method in ("FL_BY","BIC","AIC","full"):
        m,low,high=median_change(a.abs_pct80.to_numpy(),b.abs_pct80.to_numpy())
        rows.append(dict(label,metric="median_pct80",mean=m,mc95_low=low,mc95_high=high))
    return rows

def pairs(d,workers):
    ref=saved().set_index(["case","method","rep"]).sort_index()
    jobs=[]
    for key,g in d.groupby(KEYS,sort=False):
        a=g.set_index("rep").sort_index()
        jobs.append((key,a,ref.loc[(key[0],key[2])].loc[a.index]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame([r for rows in pool.map(compare,jobs) for r in rows])

def corner_counts(reps):
    """Mean number of the 12 runs placed at each combination under weak inhibition."""
    total={}
    for rep in range(reps):
        family,rho,strengths,sigma,seed=setting("dual_site_0.25_0.1",rep)
        rng=np.random.default_rng(seed)
        arms=ds.allocate(rng,rho)
        first=arms["coupled"][:ds.N]
        noise=np.exp(sigma*rng.standard_normal(2*ds.N))
        K={s:ds.strength_to_K(d,*ds.RANGES[s]) for s,d in zip(ds.SPECIES,strengths) if d>0}
        rates=family.rate(ds.mapping(first),ds.A_TRUE,K)*noise[:ds.N]
        for arm,X in {"greedy_D":arms["greedy_D"][ds.N:],**designs(first,rates,family)}.items():
            for row in X:
                key=(arm,*np.round(100*row).astype(int))
                total[key]=total.get(key,0)+1
    names=["design",*(f"{s}_kPa" for s in ds.SPECIES)]
    return pd.DataFrame([dict(zip(names,k),mean_runs=v/reps) for k,v in sorted(total.items())])

def combine(reps,workers):
    d=pd.concat([sc_load(PARTS/(c+".csv.gz")) for c in CASES],ignore_index=True)
    assert len(d)==len(CASES)*len(ARMS)*len(ds.METHODS)*reps
    d.to_csv(ds.OUT/"targeted_records.csv.gz",index=False)
    d=errors(d)
    t=summarize(d)
    t.to_csv(ds.OUT/"targeted_summary.csv",index=False)
    pairs(d,workers).to_csv(ds.OUT/"targeted_differences.csv",index=False)
    corner_counts(1000).to_csv(ds.OUT/"targeted_runs.csv",index=False)
    info=dict(environment=ds.environment(),reps=reps,permutations=ds.B,arms=ARMS,cases=CASES,
              methods=ds.METHODS,records=len(d),failed_fits=0,
              script_sha256={f:hashlib.sha256((ds.HERE/f).read_bytes()).hexdigest()
                             for f in ("design.py","scenarios.py","targeted.py")})
    (ds.OUT/"targeted_config.json").write_text(json.dumps(info,indent=2)+"\n")
    for c in CASES:
        (PARTS/(c+".csv.gz")).unlink()
    PARTS.rmdir()
    print(t[t.method.isin(["FL_BY","BIC","AIC","full"])][["case","design","method","FDP","any_false",
          "selected_C","median_pct80"]].round(4).to_string(index=False))

def sc_load(path):
    return pd.read_csv(path,keep_default_na=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--smoke",action="store_true",help="Check the pairing and time a few simulations.")
    args=ap.parse_args()
    if args.smoke:
        begin=time.monotonic()
        for case in CASES:
            family,rho,strengths,sigma,seed=setting(case,0)
            rng=np.random.default_rng(seed)
            first=ds.allocate(rng,rho)["coupled"][:ds.N]
            # Without weights or a target the search must give the saved design.
            np.testing.assert_array_equal(add_runs(first,ds.CORNERS),ds.greedy(first))
            assert len(one(case,0))==len(ARMS)*len(ds.METHODS)
        print(f"Pairing checked. {(time.monotonic()-begin)/len(CASES):.2f} s per simulation.")
        return
    PARTS.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for case in CASES:
            if not (PARTS/(case+".csv.gz")).is_file():
                simulate(case,pool,ds.REPS)
    combine(ds.REPS,args.workers)

if __name__=="__main__":
    main()
