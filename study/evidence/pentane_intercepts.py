"""Intercepts of the linearized rate equations for n-pentane isomerization.

The transformed rate has mean c a^(-1/m) H, so the intercept is positive for a
correctly specified equation. The intervals use HC3 standard errors and Student's
t with n-k degrees of freedom, where k counts the intercept and slopes.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("HW_BASE", HERE.parents[1])).resolve()
KEQ = 1.632

def hc3(X, y):
    XX = np.linalg.inv(X.T@X)
    beta = XX@X.T@y
    e = y - X@beta
    h = np.sum(X@XX*X,axis=1)
    cov = XX@(X.T*(e/(1-h))**2)@X@XX
    return beta, np.sqrt(np.diag(cov))

def main():
    d = pd.read_csv(BASE/"data/processed/carr1960_isomerization.csv",comment="#")
    h2, n5, i5, r = (d[k].to_numpy(float) for k in ("P_H2","P_nC5","P_iC5","rate"))
    force = n5 - i5/KEQ
    rows = []
    for name, m, g in (("single-site, molecular hydrogen",1,h2),
                       ("single-site, dissociative hydrogen",1,np.sqrt(h2)),
                       ("dual-site, molecular hydrogen",2,h2)):
        y = (force/r)**(1/m)
        for fit, cols in (("all",[g,n5,i5]),("selected",[g,i5])):
            X = np.column_stack([np.ones(len(y)),*cols])
            b, se = hc3(X,y)
            df = len(y)-X.shape[1]
            half = stats.t.ppf(.975,df)*se[0]
            rows.append(dict(equation=name,m=m,terms=fit,n=len(y),df=df,intercept=b[0],se=se[0],
                             low=b[0]-half,high=b[0]+half,smallest_slope=b[1:].min()))
    t = pd.DataFrame(rows)
    t.to_csv(HERE/"results/pentane_intercepts.csv",index=False)
    print(t.round(3).to_string(index=False))

if __name__=="__main__":
    main()
