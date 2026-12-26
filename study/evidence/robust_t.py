"""Compare two reference distributions for the same HC3 statistic.

Regenerate the 128,000 data sets of the original 320 settings from their seeds.
The statistic, the candidate terms and the corrections for multiple testing are
those of the conditional permutation test. Only the reference distribution
changes, from permuted residuals to Student's t with n - 5 degrees of freedom.
The saved Wald selections confirm that each data set is the original one. This
comparison was added after seeing the original results.
"""
import argparse
import csv
import gzip
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get("HW_BASE",HERE.parents[1])).resolve()
OUT=HERE/"results"
sys.path[:0]=[str(BASE),str(BASE/"experiments")]

from common import cell_seed
from exp_calibration import (A_TRUE, DESIGNS, FAMILY, RANGES, REDUCED_SIGMAS, SCENARIOS,
                             SIGMAS, SIZES, SPECIES, make_design)
from beamfeat.selection import _hc3_weights, _orthonormal_basis, _residual, _standardise, _studentised
from hwscreen.estimate import fit_hw
from hwscreen.selectors import bh_select, by_select
from hwscreen.simulate import simulate_rates, strength_to_K
import json
import numpy as np
import pandas as pd
from scipy import stats

REPS=400
KEYS=["scenario","design","n","sigma"]
RULES={"BY":by_select,"BH":bh_select}
NAMES={"BY":"HC3 t (BY)","BH":"HC3 t (BH)"}
SETTINGS=[(sc,d,n,s) for sc in SCENARIOS for d in DESIGNS for n in SIZES for s in SIGMAS
          if sc=="main" or s in REDUCED_SIGMAS]

def t_values(G,y):
    """HC3 statistic of each term, or NaN when the other terms determine it."""
    n=len(y)
    X=_standardise(G)
    out=np.full(X.shape[1],np.nan)
    for j in range(X.shape[1]):
        basis=_orthonormal_basis(np.hstack([np.ones((n,1)),np.delete(X,j,axis=1)]))
        rest=_residual(basis,X[:,j])
        norm=np.linalg.norm(rest)
        if norm<=1e-10*np.linalg.norm(X[:,j]) or basis.shape[1]+1>=n:
            continue
        u=rest/norm
        out[j]=_studentised(_residual(basis,y)[None,:],basis,u,_hc3_weights(basis,u))[0]
    return out

def p_values(G,y):
    t=t_values(G,y)
    p=2*stats.t.sf(t,len(y)-G.shape[1]-1)
    return np.where(np.isnan(t),1.,p)

def datasets(scenario,design,n,sigma):
    """Yield the original data sets of one setting in order."""
    K={s:strength_to_K(v,*RANGES[s]) for s,v in SCENARIOS[scenario].items()}
    seq=np.random.SeedSequence(cell_seed("calibration",scenario,design,n,sigma))
    for child in seq.spawn(REPS):
        rng=np.random.default_rng(child)
        X=make_design(design,n,rng)
        r=simulate_rates(X,FAMILY,A_TRUE,K,sigma,rng)
        yield {c:X[c].to_numpy() for c in X.columns},r

def wald(P,r):
    """The original Wald rule, used here to confirm the regenerated data."""
    full=fit_hw(P,r,FAMILY,SPECIES)
    cut=stats.t.ppf(.975,max(full.n-full.n_params,1))
    return "+".join(s for s in SPECIES if full.K[s]>0 and not full.at_bound[s]
                    and full.se_K[s]>0 and full.K[s]/full.se_K[s]>cut)

def cell(key):
    rows=[]
    for rep,(P,r) in enumerate(datasets(*key)):
        p=p_values(FAMILY.terms(P),FAMILY.transform(P,r))
        chosen={k:"".join(SPECIES[j][-1] for j in f(p,.10)) for k,f in RULES.items()}
        rows.append(dict(zip(KEYS,key),rep=rep,**chosen,wald=wald(P,r)))
    return rows

def summarize(d):
    """FDR and power in each setting and the row for Table 1."""
    truth=d.scenario.map({k:"".join(s[-1] for s in v) for k,v in SCENARIOS.items()})
    parts=[]
    for rule in RULES:
        v=[len(set(a)-set(b)) for a,b in zip(d[rule],truth)]
        hits=[len(set(a)&set(b)) for a,b in zip(d[rule],truth)]
        e=d[KEYS].assign(FDP=np.array(v)/np.maximum(d[rule].str.len(),1),
                         power=np.where(truth.str.len()>0,np.array(hits)/truth.str.len().clip(lower=1),np.nan))
        g=e.groupby(KEYS,sort=False)
        q=g[["FDP","power"]].mean().join(g[["FDP","power"]].sem().add_suffix("_se")).reset_index()
        q.insert(0,"method",NAMES[rule])
        parts.append(q)
    table=pd.concat(parts,ignore_index=True)
    audit=[]
    for method,a in table.groupby("method",sort=False):
        w=a.loc[a.FDP.idxmax()]
        peak={s:a[a.scenario==s].FDP for s in SCENARIOS}
        audit.append(dict(method=method,settings=len(a),over_10pct=int((a.FDP>.1+1e-12).sum()),
                          worst_FDR=w.FDP,worst_scenario=w.scenario,design=w.design,n=int(w.n),sigma=w.sigma,
                          main_peak=peak["main"].max(),product_peak=peak["product_inhibition"].max(),
                          null_min=peak["global_null"].min(),null_max=peak["global_null"].max()))
    return table,pd.DataFrame(audit)

def saved_wald():
    """Selections of the Wald rule in the original records."""
    out={}
    with gzip.open(BASE/"results/calibration_records.jsonl.gz","rt") as f:
        for line in f:
            if '"Wald t-test"' in line:
                r=json.loads(line)
                out[(*[r[k] for k in KEYS],r["rep"])]=r["selected"]
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    start=time.monotonic()
    assert len(SETTINGS)==320
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for rs in pool.map(cell,SETTINGS,chunksize=2) for r in rs]
    old=saved_wald()
    assert len(old)==len(rows)==128_000
    differ=sum(old[(*[r[k] for k in KEYS],r["rep"])]!=r["wald"] for r in rows)
    print("Regenerated data sets:",len(rows),"Wald selections that differ from the saved ones:",differ)
    assert not differ
    for r in rows:del r["wald"]
    OUT.mkdir(exist_ok=True,parents=True)
    with gzip.open(OUT/"robust_t_records.csv.gz","wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    table,audit=summarize(pd.DataFrame(rows))
    table.to_csv(OUT/"robust_t_settings.csv",index=False)
    audit.to_csv(OUT/"robust_t_audit.csv",index=False)
    print(audit.round(4).to_string(index=False))
    a=table[(table.method==NAMES["BY"])&(table.FDP>.1)]
    print(a.round(4).to_string(index=False))
    print(f"{time.monotonic()-start:.0f} s")

if __name__=="__main__":
    main()
