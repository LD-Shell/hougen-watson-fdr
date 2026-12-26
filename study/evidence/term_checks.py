"""Run-count sensitivity and coefficient signs for the measured pentane example.

The trial-size refit is exploratory. The archived 360 randomized settings
include two sizes below 24. The restricted curve uses 280 of the same cells.
Read the archived records only. The pentane table is part of the archive.
"""
import json
import os
from pathlib import Path
import sys
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[v]="1"
HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get("HW_BASE",HERE.parents[1])).resolve()
OUT=HERE/"results"
sys.path[:0]=[str(BASE),str(BASE/"experiments")]
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import expit
from scipy.stats import false_discovery_control
from exp_case_carr import FAMILIES, CANDIDATES
from hwscreen.io import load_dataset
from hwscreen.screen import species_screen

def result(key):
    return json.loads((BASE/"results"/(key+".json")).read_text())

def atlas():
    d=result("design_atlas")
    assert d["config"]["delta_A"]==1.0 and d["config"]["reps"]==200
    rows=[(c["n"],c["sigma"],c["delta"],c["power"]["conditional"])
          for c in d["cells"] if c["design"]=="randomized"]
    q=pd.DataFrame(rows,columns=["n","sigma","delta","power"])
    assert len(q)==360 and not q.duplicated(["n","sigma","delta"]).any()
    assert q.groupby("n").size().eq(40).all()
    q["z"]=q.delta*np.sqrt(q.n)/q.sigma
    return q.sort_values(["z","power","delta","sigma","n"]).reset_index(drop=True)

def logistic(x,a,b):
    return 1/(1+np.exp(-(x-a)/b))

def fits():
    q=atlas()
    rows=[]
    for first in [12,24]:
        sel=q[q.n>=first]
        z=sel.z.to_numpy()
        p=sel.power.to_numpy()
        (a,b),_=curve_fit(logistic,np.log(z),p,p0=[np.log(10.),.3])
        crossing=np.exp(a+b*np.log(4.))
        np.testing.assert_allclose(expit((np.log(crossing)-a)/b),.8,atol=1e-12)
        rows.append(dict(n_min=first,n_max=192,cells=len(z),reps=200,a=a,b=b,
                         z80=crossing,residual_sd=np.std(p-logistic(np.log(z),a,b)),
                         at_least_12_6=int((z>=12.6).sum()),
                         reached_80=int(((z>=12.6)&(p>=.80)).sum())))
    res=pd.DataFrame(rows)
    ref=result("atlas_collapse")["gates"]["conditional"]
    np.testing.assert_allclose(res.loc[0,["z80","residual_sd"]].to_numpy(),
                               [ref["z80_fit"],ref["residual_sd"]],rtol=5e-8)
    np.testing.assert_allclose(res.z80,[12.56998488,10.48681245],rtol=1e-6)
    assert res.cells.tolist()==[360,280]
    assert res.at[1,"at_least_12_6"]==res.at[1,"reached_80"]==231
    pair=q[(q.n==24)&(np.isclose(q.delta/q.sigma,2.5))].sort_values("sigma")
    np.testing.assert_allclose(pair[["sigma","delta","power"]].to_numpy(),
                               [[.02,.05,.91],[.20,.50,.735]])
    return res

def pentane():
    d,_=load_dataset("carr1960_isomerization")
    assert len(d)==24
    p={v:d[v].to_numpy(float) for v in CANDIDATES}
    r=d.rate.to_numpy(float)
    ref=result("case_carr")
    rank={s["family"]:s for s in ref["report"]["ranking"]}
    rows=[]
    for f in FAMILIES:
        full=f.terms(p)
        y=f.transform(p,r)
        scr=species_screen(p,r,f,gate="conditional").to_dict()
        saved=ref["species_screens"][f.name+" | conditional"]
        cols=list(f.species)
        assert list(scr["certified"])==saved["certified"]==["P_H2","P_iC5"]
        pv=[scr["p_values"][j] for j in cols]
        adj=false_discovery_control(pv,method="by")
        np.testing.assert_allclose(adj,[saved["q_values"][j] for j in cols])
        X=np.c_[np.ones(len(d)),full]
        # Coefficients in the archived pressure and rate units.
        # Only signs are compared between models with different exponents.
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        reduced=X[:,[0,1,3]]
        sub=np.linalg.lstsq(reduced,y,rcond=None)[0]
        # Cross-check independently by solving the centered normal equations.
        for z,b in ((X,beta),(reduced,sub)):
            centered=z[:,1:]-z[:,1:].mean(axis=0)
            v=np.linalg.solve(centered.T@centered,centered.T@(y-y.mean()))
            np.testing.assert_allclose(np.r_[y.mean()-z[:,1:].mean(axis=0)@v,v],b,rtol=5e-11)
        assert np.all(beta[[1,3]]>0) and np.all(sub[1:]>0)
        assert (sub[0]>0)==rank[f.name]["signs_ok"]==(f.exponent==2)
        assert (beta[0]>0)==(f.exponent==2)
        rows.append(dict(family=f.name,m=f.exponent,n=len(y),
                         full_intercept=beta[0],full_H2=beta[1],full_nC5=beta[2],full_iC5=beta[3],
                         selected_intercept=sub[0],selected_H2=sub[1],selected_iC5=sub[2],
                         q_H2=adj[0],q_nC5=adj[1],q_iC5=adj[2],
                         cv_rmse_log=rank[f.name]["cv_rmse_log"]))
    table=pd.DataFrame(rows)
    np.testing.assert_allclose(table.cv_rmse_log,[.21856938445,.22416650219,.21441564575])
    return table

def main():
    for name,func in [("run_count_fits",fits),("pentane_terms",pentane)]:
        df=func()
        df.to_csv(OUT/(name+".csv"),index=False)
        print(df.round(6).to_string(index=False))
if __name__=="__main__":
    main()
