"""Post hoc matched negative control for the greedy D criterion.

Take a uniformly sampled subset of 12 distinct corners from 16. Reuse the
same first runs, measurement errors, and permutation seeds as the weak-product
example. This separates endpoint coverage from determinant optimization.
"""
from design import (OUT, N, B, REPS, CORNERS, SEEDLABEL, cell_seed, np, mapping,
                    allocate, A_TRUE, FAMILY, targets, supports)
from summarize_design import ci
from concurrent.futures import ProcessPoolExecutor
import argparse
import pandas as pd
import json

def one(i):
    delta,sigma=.25,.1
    rng=np.random.default_rng(cell_seed(SEEDLABEL,delta,sigma,i))
    original=allocate(rng)
    noise=np.exp(sigma*rng.standard_normal(2*N))
    seed=int(rng.integers(0,2**31-1))
    rg=np.random.default_rng(cell_seed("corner-control",i))
    corners=CORNERS[rg.choice(len(CORNERS),N,replace=False)]
    x=np.vstack([original["coupled"][:N],corners])
    p=mapping(x)
    k={"P_A":1/.9,"P_B":1/.9,"P_C":delta/.9}
    r=FAMILY.rate(p,A_TRUE,k)*noise
    fits,decisions,_=supports(p,r,seed,tuple(k))
    ref=mapping(targets())
    recs=[]
    for name,chosen in decisions.items():
        fit=fits[chosen]
        assert fit.converged
        true=FAMILY.rate(ref,A_TRUE,k)
        ratio=true/fit.predict(FAMILY,ref)
        recs.append(dict(rep=i,method=name,terms="".join(s[-1] for s in chosen),
                         selected_C=int("P_C" in chosen),FDP=len(set(chosen)-set(k))/max(1,len(chosen)),
                         exact=int(tuple(k)==chosen),ratio50=ratio[0],ratio80=ratio[1],
                         distinct_D=len(np.unique(original["greedy_D"][N:],axis=0))))
    return recs

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    d=pd.read_csv(OUT/"design_records.csv.gz",keep_default_na=False)
    ref=d.query('delta_C==0.25 and sigma==0.10 and design=="greedy_D"').set_index(["method","rep"])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=[item for batch in pool.map(one,range(REPS),chunksize=10) for item in batch]
    check=pd.DataFrame(results).set_index(["method","rep"]).sort_index()
    ref=ref.loc[check.index]
    assert len(ref)==len(check)
    for s in (ref,check):
        s["abs_log80"]=np.abs(np.log(s.ratio80))
        s["abs_pct80"]=np.abs(s.ratio80-1)*100
    cols=["selected_C","FDP","exact","abs_log80","abs_pct80"]
    paired=ref[cols]-check[cols]
    report={}
    for method,g in check.groupby(level=0):
        report[method]=dict(means=g[cols].mean().to_dict(),median_pct80=g.abs_pct80.median(),
                            min_distinct_D=int(g.distinct_D.min()),mean_distinct_D=g.distinct_D.mean(),
                            D_minus_random={k:ci(paired.loc[method,k].values) for k in cols})
    check.to_csv(OUT/"corner_check.csv.gz")
    (OUT/"corner_check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["FL_BY"])

if __name__=="__main__":
    main()
