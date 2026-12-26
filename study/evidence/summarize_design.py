"""Check the paired design records and compute performance and paired MC errors."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from design import (BASE, HERE, OUT, SIGMAS, DELTAS, REPS, ARMS, METHODS, N,
                    SEEDLABEL, cell_seed, allocate, np, targets)
import pandas as pd

LABELS=["delta_C","sigma","design","method"]
METRICS=["FDP","exact","power","selected_C","neg","bound",
         "abs_log50","abs_log80","signed50","signed80","abs_pct50","abs_pct80"]

def ci(a):
    m=np.mean(a)
    e=np.std(a,ddof=1)/np.sqrt(len(a))
    return dict(mean=m,se=e,mc95_low=m-1.96*e,mc95_high=m+1.96*e)

def check(d,reps):
    dims=[DELTAS,SIGMAS,ARMS,METHODS,range(reps)]
    key=LABELS+["rep"]
    expected=pd.MultiIndex.from_product(dims,names=key)
    assert len(d)==len(expected) and not d.duplicated(key).any()
    assert expected.difference(pd.MultiIndex.from_frame(d[key])).empty
    assert d.ok.min()==1 and d.failures.max()==0
    assert d[d.method=="known"].exact.min()==1
    assert d[d.method=="full"].terms.eq("ABCD").all()
    assert d.ratio50.gt(0).all() and d.ratio80.gt(0).all()
    # Reconstruct all selection outcomes independently from the term strings.
    truth=np.where(d.delta_C>0,"ABC","AB")
    tp=np.array([len(set(k)&set(s)) for k,s in zip(truth,d.terms)])
    count=d.terms.str.len().to_numpy()
    np.testing.assert_allclose(d.FDP,(count-tp)/np.maximum(count,1))
    np.testing.assert_allclose(d.power,tp/np.where(d.delta_C>0,3,2))
    assert (d.exact==(d.terms==truth)).all()
    assert (d.selected_C==d.terms.str.contains("C")).all()
    assert d.groupby(["delta_C","sigma","rep","design","terms"]).ratio80.nunique().max()==1
    assert np.allclose(targets(),[[.425]*4,[.2,.2,.8,.5]])

def extract(d):
    d=d.copy()
    for x in ("50","80"):
        d["abs_log"+x]=np.abs(np.log(d["ratio"+x]))
        d["signed"+x]=100*(d["ratio"+x]-1)
        d["abs_pct"+x]=np.abs(d["signed"+x])
    groups=d.groupby(LABELS,sort=False)
    summary=groups[METRICS+["corr_AC"]].mean()
    summary=summary.join(groups[METRICS].sem().add_suffix("_se"))
    for x in ("50","80"):
        g=groups["abs_pct"+x]
        summary["median_pct"+x]=g.median()
        summary["p90_pct"+x]=g.quantile(.9)
    for k in ("C","A","B","D"):
        summary["selection_"+k]=d.terms.str.contains(k).groupby([d[c] for c in LABELS]).mean()
    summary["n"]=groups.size()
    rows=[]
    keys=["FDP","exact","selected_C","abs_log50","abs_log80","abs_pct80"]
    for (delta,sigma), block in d.groupby(LABELS[:2]):
        per={(a,b):g.set_index("rep").sort_index()[keys].to_numpy()
             for (a,b),g in block.groupby(["design","method"])}
        pairs=[((a,m),("coupled",m)) for a in ARMS if a!="coupled" for m in METHODS]
        pairs += [(("greedy_D",m),("independent",m)) for m in METHODS]
        pairs += [((a,"FL_BY"),(a,m)) for m in METHODS if m!="FL_BY" for a in ARMS]
        for left,right in pairs:
            for k,diff in zip(keys,(per[left]-per[right]).T):
                rows.append(dict(delta_C=delta,sigma=sigma,design1=left[0],method1=left[1],
                                 design2=right[0],method2=right[1],metric=k,**ci(diff)))
    return summary.reset_index(),pd.DataFrame(rows)

def matrices(job):
    """Conditional precision at every pressure matrix for one strength and noise level."""
    delta,sigma,saved=job
    rows=[]
    for rep in range(REPS):
        rng=np.random.default_rng(cell_seed(SEEDLABEL,delta,sigma,rep))
        for arm,X in allocate(rng).items():
            corr,hit=saved[rep,arm]
            assert abs(corr-np.corrcoef(X[:,0],X[:,2])[0,1])<1.e-10
            Z=np.column_stack([np.ones(len(X)),X])
            a=np.linalg.pinv(Z)[3,:]
            # FWL direction divided by squared residual norm.
            h=1.+X@np.asarray([1.,1.,delta,0.])/.9
            v=np.expm1((sigma/2)**2)
            sj=(delta/.9)/np.sqrt(v*np.sum((a*h)**2))
            rows.append((delta,sigma,arm,1./np.linalg.norm(a),sj,hit))
    return rows

def geometry(d,workers=3):
    """Exact conditional precision for the unbounded full OLS slope, given the design.

    This diagnostic was added after defining the allocation protocol. No responses
    are used. Calculate the dimensionless signal at all 240,000 pressure matrices.
    """
    jobs=[]
    for (delta,sigma),g in d[d.method=="FL_BY"].groupby(["delta_C","sigma"]):
        jobs.append((delta,sigma,{(rep,arm):(float(corr),hit) for rep,arm,corr,hit in
                                  zip(g.rep,g.design,g.corr_AC,g.selected_C)}))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[r for part in pool.map(matrices,jobs) for r in part]
    t=pd.DataFrame(rows,columns=["delta_C","sigma","design","residual_norm_bar","signal","hit"])
    return t.groupby(["delta_C","sigma","design"],sort=False).agg(
        median_norm_bar=("residual_norm_bar","median"),median_signal=("signal","median"),
        q25_signal=("signal",lambda a:a.quantile(.25)),q75_signal=("signal",lambda a:a.quantile(.75)),
        product_selection=("hit","mean")).reset_index()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=type(HERE),default=OUT)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    folder=args.output
    meta=json.loads((folder/"design_config.json").read_text())
    assert meta["script_sha256"]==hashlib.sha256((HERE/"design.py").read_bytes()).hexdigest()
    d=pd.read_csv(folder/"design_records.csv.gz",keep_default_na=False)
    check(d,REPS)
    table,paired=extract(d)
    table.to_csv(folder/"design_summary.csv",index=False)
    paired.to_csv(folder/"paired_differences.csv",index=False)
    geometry(d,args.workers).to_csv(folder/"design_geometry.csv",index=False)
    print(f"Verified {len(d)} rows in {len(table)} groups and {len(paired)} paired summaries.")
    print(table[table.method.eq("FL_BY") & table.sigma.eq(.1)][LABELS+
          ["FDP","exact","selected_C","abs_log80","median_pct80","p90_pct80"]].round(4).to_string(index=False))

if __name__=="__main__":
    main()
