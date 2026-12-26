"""Repeat the design comparison for other rate laws, correlations and strengths.

Each case uses the four designs, seven rules, fits and reactor of design.py, with
new seeds and a standard deviation of 0.10 in log rate. The cases were added
after seeing the results of the first version of the design study.

The second rate law is r = a pA pB / (1 + K_A pA + K_B pB + K_C pC), as when
adsorbed A reacts with B from the gas. A known driving force cancels from the
linearized rate, the errors in log rate and the ratio of catalyst masses, so the
results also hold for r = a pA / (1 + K_A pA + K_B pB + K_C pC).
check_driving_force() confirms this.
"""
import argparse
import csv
import gzip
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import design as ds
from design import np
from hwscreen.families import eley_rideal, single_site
import pandas as pd
from scipy.stats import binom

REPS=10_000
SIGMA=0.10
SEEDLABEL="hw-cace-scenarios-v1"
ONE_SITE=eley_rideal("P_A","P_B",ds.SPECIES)
CASES={
    # case: (rate law, correlation of pA and pC, strengths of A, B, C and D)
    "no_adsorption":(ds.FAMILY,.95,(0,0,0,0)),
    "correlation_0.80":(ds.FAMILY,.80,(1,1,.25,0)),
    "correlation_0.50":(ds.FAMILY,.50,(1,1,.25,0)),
    "single_site_0":(ONE_SITE,.95,(1,1,0,0)),
    "single_site_0.25":(ONE_SITE,.95,(1,1,.25,0)),
    "single_site_1":(ONE_SITE,.95,(1,1,1,0)),
}
KEYS=["case","design","method"]
PARTS=ds.OUT/"scenario_parts"

def one(case,rep):
    family,rho,strengths=CASES[case]
    rng=np.random.default_rng(ds.cell_seed(SEEDLABEL,case,rep))
    return [dict(case=case,rep=rep,**row) for row in ds.paired(rng,strengths,SIGMA,family,rho)]

def chunk(job):
    case,start,stop=job
    return [r for i in range(start,stop) for r in one(case,i)]

def check_driving_force(reps=3):
    """The numerator of the rate law does not affect any reported result."""
    other=single_site("P_A",ds.SPECIES)
    for strengths in ((1,1,0,0),(1,1,.25,0),(1,1,1,0)):
        for rep in range(reps):
            a,b=(pd.DataFrame(ds.paired(np.random.default_rng(rep),strengths,SIGMA,f)) for f in (ONE_SITE,other))
            assert (a.terms==b.terms).all()
            np.testing.assert_allclose(a[["ratio50","ratio80"]],b[["ratio50","ratio80"]],rtol=1e-6)

def median_interval(x):
    """Order statistics that cover the median with a probability of at least 95%."""
    x=np.sort(np.asarray(x,float))
    n=len(x)
    low=max(1,int(binom.ppf(.025,n,.5)))
    return x[low-1],x[n-low]

def summarize(d):
    d=d.copy()
    adsorb=d.case.map({k:"".join(s[-1] for s,v in zip(ds.SPECIES,x[2]) if v>0) for k,x in CASES.items()})
    false=np.array([len(set(a)-set(b)) for a,b in zip(d.terms,adsorb)])
    hits=np.array([len(set(a)&set(b)) for a,b in zip(d.terms,adsorb)])
    np.testing.assert_allclose(d.FDP,false/np.maximum(d.terms.str.len(),1))
    assert (d.exact==(d.terms==adsorb)).all() and (d.selected_C==d.terms.str.contains("C")).all()
    some=adsorb.str.len()>0
    np.testing.assert_allclose(d.power[some],(hits/adsorb.str.len().clip(lower=1))[some])
    d["any_false"]=(false>0).astype(int)
    d["abs_pct80"]=100*np.abs(d.ratio80-1)
    d["abs_log80"]=np.abs(np.log(d.ratio80))
    metrics=["FDP","any_false","exact","selected_C","abs_log80"]
    g=d.groupby(KEYS,sort=False)
    t=g[metrics].mean().join(g[metrics].sem().add_suffix("_se"))
    t["median_pct80"]=g.abs_pct80.median()
    ends=g.abs_pct80.apply(median_interval)
    t["median_low"]=[v[0] for v in ends]
    t["median_high"]=[v[1] for v in ends]
    t["n"]=g.size()
    return t.reset_index()

def simulate(case,workers):
    """Write the records of one case and return their number and any failed fits."""
    start=time.monotonic()
    jobs=[(case,i,min(i+10,REPS)) for i in range(0,REPS,10)]
    part=PARTS/(case+".csv.gz")
    tmp=PARTS/(case+".tmp")
    count=failed=0
    with ProcessPoolExecutor(max_workers=workers) as pool, gzip.open(tmp,"wt",newline="") as f:
        for i,rows in enumerate(pool.map(chunk,jobs),1):
            if not count:
                w=csv.DictWriter(f,fieldnames=rows[0])
                w.writeheader()
            w.writerows(rows)
            count+=len(rows)
            failed+=sum(r["failures"] for r in rows if r["method"]=="full")
            if i%200==0:
                print(f"{case} {i}/{len(jobs)} chunks in {time.monotonic()-start:.0f} s, {failed} failed fits",flush=True)
    assert count==len(ds.ARMS)*len(ds.METHODS)*REPS and not failed
    tmp.replace(part)

def combine():
    """Join the six parts, summarize them and record the settings."""
    d=pd.concat([load(PARTS/(c+".csv.gz")) for c in CASES],ignore_index=True)
    d.to_csv(ds.OUT/"scenario_records.csv.gz",index=False)
    table=summarize(d)
    table.to_csv(ds.OUT/"scenario_summary.csv",index=False)
    info=dict(environment=ds.environment(),seed=SEEDLABEL,reps=REPS,noise=SIGMA,records=len(d),
              failed_fits=int(d[d.method=="full"].failures.sum()),
              cases={k:dict(rate_law=v[0].name,exponent=v[0].exponent,correlation=v[1],strengths=v[2])
                     for k,v in CASES.items()},
              script_sha256={f:hashlib.sha256((ds.HERE/f).read_bytes()).hexdigest() for f in ("design.py","scenarios.py")})
    (ds.OUT/"scenario_config.json").write_text(json.dumps(info,indent=2)+"\n")
    for c in CASES:(PARTS/(c+".csv.gz")).unlink()
    PARTS.rmdir()
    print(table[table.method.isin(["FL_BY","BIC","AIC"])][KEYS+["FDP","any_false","selected_C","median_pct80"]]
          .round(4).to_string(index=False))

def load(path):
    """Read records. Keep empty selections as empty strings and undefined power as NaN."""
    return pd.read_csv(path,keep_default_na=False,converters={"power":lambda v:float(v or "nan")})

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES),
                    help="Run only these cases. The results are combined once all six are present.")
    args=ap.parse_args()
    check_driving_force()
    print("The driving force does not affect the single-site results.",flush=True)
    PARTS.mkdir(parents=True,exist_ok=True)
    for case in args.cases:
        simulate(case,args.workers)
    if all((PARTS/(c+".csv.gz")).is_file() for c in CASES):
        combine()

if __name__=="__main__":
    main()
