"""Post hoc design sensitivity at fixed total pressure in the second block.

Use every vertex of {p in [0.1, 1]^4, sum p = 1.70} in bar, exactly once.
Keep the initial variable-pressure block, noise and permutations from design.py.
Repeat for all three product strengths at the higher noise level. The all-fixed
case is checked algebraically, not fitted as an identifiable regression.
"""
import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor

import design as ds
from summarize_design import ci
import numpy as np
import pandas as pd

PRESSURE=1.70
SIGMA=0.10
KEYS=["delta_C","sigma","method"]
METRICS=["selected_C","FDP","exact","abs_log50","abs_log80"]
VERTICES=np.array(sorted(set(itertools.permutations([.1,.1,.5,1.]))))

def rank(x):
    return np.linalg.matrix_rank(np.c_[np.ones(len(x)), x])

def check_pressure():
    # Enumerate by fixing three bounds, then solve for the fourth pressure.
    possible=set()
    for free in range(4):
        for row in itertools.product((10,100),repeat=3):
            other=170-sum(row)
            if 10<=other<=100:
                possible.add(row[:free]+(other,)+row[free:])
    np.testing.assert_allclose(np.array(sorted(possible))/100.,VERTICES)
    assert len(VERTICES)==ds.N and rank(VERTICES)==4
    p=ds.mapping(VERTICES)
    # The linearized columns are completely aliased under the fixed sum.
    # Changing all K and the prefactor can leave rates exactly unchanged.
    for delta in ds.DELTAS:
        K=dict(zip(ds.SPECIES,[1/.9,1/.9,delta/.9,0.]))
        r=ds.FAMILY.rate(p,ds.A_TRUE,K)
        for scale in (1.1,1.5,2.0):
            alt={k:scale*v+(scale-1)/PRESSURE for k,v in K.items()}
            assert min(alt.values())>0
            np.testing.assert_allclose(r,ds.FAMILY.rate(p,ds.A_TRUE*scale**2,alt),
                                       rtol=2.e-14,atol=0)
    # Structural nonidentifiability is visible even with noisy data.
    y=ds.FAMILY.transform(p,r*np.exp(SIGMA*np.random.default_rng(29).standard_normal(ds.N)))
    raw=ds.FreedmanLaneSelector(random_state=29,n_permutations=ds.B).select(
        ds.FAMILY.terms(p),y).p_values
    np.testing.assert_array_equal(raw,np.ones(4))

def one(job):
    delta,i=job
    rng=np.random.default_rng(ds.cell_seed(ds.SEEDLABEL,delta,SIGMA,i))
    first=ds.allocate(rng)["coupled"][:ds.N]
    noise=np.exp(SIGMA*rng.standard_normal(2*ds.N))
    seed=int(rng.integers(0,2**31-1))
    rgo=np.random.default_rng(ds.cell_seed("fixed-pressure-order",delta,SIGMA,i))
    x=np.vstack((first,rgo.permutation(VERTICES)))
    assert rank(first)==rank(x)==5
    p=ds.mapping(x)
    K={s:ds.strength_to_K(d,*ds.RANGES[s])
       for s,d in zip(ds.SPECIES,(1,1,delta,0)) if d>0}
    rates=ds.FAMILY.rate(p,ds.A_TRUE,K)*noise
    fits,decisions,_=ds.supports(p,rates,seed,tuple(K))
    assert all(f.converged for f in fits.values())
    ref=ds.mapping(ds.targets())
    true=ds.FAMILY.rate(ref,ds.A_TRUE,K)
    records=[]
    for method,selected in decisions.items():
        ratio=true/fits[selected].predict(ds.FAMILY,ref)
        records.append(dict(delta_C=delta,sigma=SIGMA,rep=i,method=method,
                            terms="".join(s[-1] for s in selected),
                            selected_C=int("P_C" in selected),
                            FDP=len(set(selected)-set(K))/max(1,len(selected)),
                            exact=int(tuple(K)==selected),
                            ratio50=ratio[0],ratio80=ratio[1]))
    return records

def summarize(d,ref):
    expected=pd.MultiIndex.from_product(
        [ds.DELTAS,[SIGMA],ds.METHODS,range(ds.REPS)],names=KEYS+["rep"])
    other=ref[(ref.sigma==SIGMA)&(ref.design=="coupled")]
    assert len(d)==len(other)==len(expected)
    data=[]
    for f in (d,other):
        s=f.set_index(KEYS+["rep"]).loc[expected].copy()
        assert s.index.is_unique and s.index.equals(expected)
        truth=np.where(s.index.get_level_values(0)>0,"ABC","AB")
        assert (s.selected_C==s.terms.str.contains("C")).all()
        assert (s.exact==(s.terms==truth)).all()
        np.testing.assert_allclose(s.FDP,[len(set(v)-set(t))/max(len(v),1)
                                         for v,t in zip(s.terms,truth)])
        for x in ("50","80"):
            ratio=s["ratio"+x]
            assert np.isfinite(ratio).all() and (ratio>0).all()
            s["abs_log"+x]=np.abs(np.log(ratio))
            s["abs_pct"+x]=100*np.abs(ratio-1)
        data.append(s)
    d,other=data
    groups=d.groupby(level=KEYS,sort=False)
    table=groups[METRICS].mean().join(groups[METRICS].sem().add_suffix("_se"))
    for x in ("50","80"):
        table["median_pct"+x]=groups["abs_pct"+x].median()
    table["n"]=groups.size()
    pairs=[]
    for key,v in (d[METRICS]-other[METRICS]).groupby(level=KEYS,sort=False):
        for metric in METRICS:
            pairs.append(dict(zip(KEYS,key),metric=metric,**ci(v[metric].to_numpy())))
    return table.reset_index(),pd.DataFrame(pairs)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    check_pressure()
    print("Fixed-pressure vertices, rank, coefficient invariance and four untestable terms checked.",flush=True)
    jobs=[(v,i) for v in ds.DELTAS for i in range(ds.REPS)]
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,rows in enumerate(pool.map(one,jobs,chunksize=10),1):
            records.extend(rows)
            if i%500==0:print(i,"of",len(jobs),"campaigns complete",flush=True)
    d=pd.DataFrame(records)
    ref=pd.read_csv(ds.OUT/"design_records.csv.gz",keep_default_na=False)
    summ,pairs=summarize(d,ref)
    d.to_csv(ds.OUT/"pressure_records.csv.gz",index=False)
    summ.to_csv(ds.OUT/"pressure_summary.csv",index=False)
    pairs.to_csv(ds.OUT/"pressure_vs_coupled.csv",index=False)
    print(summ[summ.method.isin(["FL_BY","BIC","AIC","full"])].round(5).to_string(index=False))

if __name__=="__main__":
    main()
