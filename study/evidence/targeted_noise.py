"""Effect of an additive rate error on the designs aimed at the product term.

Weak inhibition in the dual-site equation with a standard deviation of 0.10 in
log rate. The pressures, both sets of errors and the permutation seeds are those
of rate_error.py. An experiment with any nonpositive rate is unusable.

The designs ending in _error use the full error model for the weights. With an
additive standard deviation s, the relative variance of a rate r is sigma^2 +
(s/r)^2, and the variance of the transformed rate is proportional to H^2 times
that sum. The fitted rate replaces r. Both standard deviations are taken as known.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import rate_error as re_
from targeted import C, add_runs, ds, median_change, np, sc
from summarize_design import ci
import pandas as pd

LEVELS=(0.,.01,.05)
SIGMA=.10
ARMS=("greedy_D","weighted_D","weighted_Ds","weighted_D_error","weighted_Ds_error")
CASE="weak_sequential"
SPECIES=ds.SPECIES

def candidates(family,fit,extra):
    """Rows of the regression matrix divided by the standard deviation of the response."""
    def weight(X):
        p=ds.mapping(X)
        H=1+X@np.array([fit.K[s] for s in SPECIES])
        return H*np.sqrt(SIGMA**2+(extra/fit.predict(family,p))**2)
    return weight

def search(first,weight,target=None):
    """add_runs() with an arbitrary standard deviation for each candidate."""
    def rows(X):
        return np.column_stack((np.ones(len(X)),X))/weight(X)[:,None]
    Z,Q=rows(first),rows(ds.CORNERS)
    info=Z.T@Z
    chosen=[]
    for _ in range(ds.N):
        QV=Q@np.linalg.inv(info)
        gain=np.sum(QV*Q,axis=1)
        if target is not None:
            gain=QV[:,target]**2/(1+gain)
        j=np.flatnonzero(gain>=gain.max()*(1-1.e-12))[0]
        chosen.append(j)
        info+=np.outer(Q[j],Q[j])
    return ds.CORNERS[chosen]

def one(rep):
    delta=.25
    rng=np.random.default_rng(ds.cell_seed(ds.SEEDLABEL,delta,SIGMA,rep))
    arms=ds.allocate(rng)
    first=arms["coupled"][:ds.N]
    z=np.exp(SIGMA*rng.standard_normal(2*ds.N))
    shuffle=int(rng.integers(0,2**31-1))
    add=np.random.default_rng(ds.cell_seed("HW-mixed-noise-1","dual",delta,rep)).standard_normal(2*ds.N)
    family=ds.FAMILY
    K={s:a/.9 for s,a in zip(SPECIES,(1,1,delta,0)) if a>0}
    test=ds.mapping(ds.targets())
    true=family.rate(test,ds.A_TRUE,K)
    rows=[]
    for level in LEVELS:
        extra=level*true[0]
        start=family.rate(ds.mapping(first),ds.A_TRUE,K)*z[:ds.N]+extra*add[:ds.N]
        usable=start.min()>0
        plans={"greedy_D":arms["greedy_D"][ds.N:]}
        if usable:
            fit=ds.fit_hw(ds.mapping(first),start,family,SPECIES)
            k=np.array([fit.K[s] for s in SPECIES])
            plans["weighted_D"]=add_runs(first,ds.CORNERS,None,k)
            plans["weighted_Ds"]=add_runs(first,ds.CORNERS,C,k)
            w=candidates(family,fit,extra)
            plans["weighted_D_error"]=search(first,w)
            plans["weighted_Ds_error"]=search(first,w,C)
        for arm in ARMS:
            base=dict(level=level,rep=rep,design=arm)
            bad=dict(base,usable=0,terms="-",selected_C=np.nan,FDP=np.nan,test80=np.nan,full80=np.nan)
            if not usable:
                rows.append(bad)
                continue
            p=ds.mapping(np.vstack((first,plans[arm])))
            r=family.rate(p,ds.A_TRUE,K)*z+extra*add
            if r.min()<=0:
                rows.append(bad)
                continue
            fl=ds.FreedmanLaneSelector(random_state=shuffle,target_fdr=.1,correction="by",
                                       n_permutations=ds.B).select(family.terms(p),family.transform(p,r))
            chosen=tuple(SPECIES[j] for j in ds.by_select(fl.p_values,.10))
            errors=[]
            for terms in (chosen,SPECIES):
                f=ds.fit_hw(p,r,family,terms)
                assert f.converged
                errors.append(100*abs(true[1]/f.predict(family,test)[1]-1))
            rows.append(dict(base,usable=1,terms="".join(s[-1] for s in chosen),
                             selected_C=int("P_C" in chosen),
                             FDP=len(set(chosen)-set(K))/max(1,len(chosen)),
                             test80=errors[0],full80=errors[1]))
    return rows

def summarize(d,reps):
    rows=[]
    for (level,arm),g in d.groupby(["level","design"],sort=False):
        ok=g[g.usable==1]
        q=dict(level=level,design=arm,attempts=len(g),usable=len(ok),selected_C=ok.selected_C.mean(),
               selected_C_all=ok.selected_C.sum()/reps,FDP=ok.FDP.mean())
        for m in ("test80","full80"):
            q[m]=ok[m].median()
            q[m+"_low"],q[m+"_high"]=sc.median_interval(ok[m])
        rows.append(q)
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--reps",type=int,default=ds.REPS)
    args=ap.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        d=pd.DataFrame([r for rows in pool.map(one,range(args.reps),chunksize=10) for r in rows])
    t=summarize(d,args.reps)
    if args.reps==ds.REPS:
        # The D-optimal results must repeat those of rate_error.py.
        old=pd.read_csv(ds.OUT/"sensitivity/rate_error_summary.csv").set_index(["case","floor"])
        new=t[t.design=="greedy_D"].set_index("level")
        for level in LEVELS[1:]:
            ref=old.loc[(CASE,level)]
            assert new.loc[level,"usable"]==ref.valid
            np.testing.assert_allclose(new.loc[level,"selected_C"],ref.mixed_C)
        d.to_csv(ds.OUT/"sensitivity/targeted_noise_records.csv.gz",index=False)
        t.to_csv(ds.OUT/"sensitivity/targeted_noise.csv",index=False)
    print(t.round(4).to_string(index=False))

if __name__=="__main__":
    main()
