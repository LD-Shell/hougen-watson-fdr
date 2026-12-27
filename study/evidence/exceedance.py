"""Settings of Table 1 in which the empirical FDR is above 0.10 beyond simulation error.

A setting counts when its pointwise 95% interval lies above 0.10. The interval is
the Wilson interval when no species adsorbs, where the false discovery proportion
is 0 or 1, and 1.96 Monte Carlo standard errors on either side of the mean otherwise.
"""
import json
import os
from pathlib import Path

import pandas as pd
from check_calibration import wilson

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("HW_BASE", HERE.parents[1])).resolve()
OUT = HERE / "results"
GRID = ["scenario", "design", "n", "sigma"]
LIMIT = .10 + 1.e-12

def lower(scenario, mean, se, n):
    return wilson(round(mean*n), n)[0] if scenario=="global_null" else mean - 1.96*se

def main():
    cells = pd.DataFrame(json.loads((BASE/"results/calibration.json").read_text())["cells"])
    cells = cells[["method",*GRID,"FDP","FDP_se","n_reps"]]
    t = pd.read_csv(OUT/"robust_t_settings.csv").query("method=='HC3 t (BY)'")
    t = t[["method",*GRID,"FDP","FDP_se"]].assign(n_reps=400)
    tails = pd.read_csv(OUT/"sensitivity/direction_settings.csv")
    tails = tails[[*GRID,"upper_FDP","upper_FDP_se"]].rename(
        columns={"upper_FDP":"FDP","upper_FDP_se":"FDP_se"}).assign(method="Upper-tail BY",n_reps=400)
    d = pd.concat([cells,t,tails],ignore_index=True)
    d["low"] = [lower(*v) for v in d[["scenario","FDP","FDP_se","n_reps"]].itertuples(index=False)]
    d["above"] = d.FDP > LIMIT
    d["clear"] = d.low > LIMIT
    out = d.groupby("method",sort=False).agg(settings=("FDP","size"),above=("above","sum"),
                                             clear=("clear","sum")).reset_index()
    null = d[d.scenario=="global_null"].groupby("method").FDP
    out["null_mean"] = out.method.map(null.mean())
    assert (out.settings==320).all()
    out.to_csv(OUT/"calibration_exceedance.csv",index=False)
    print(out.round(4).to_string(index=False))

if __name__=="__main__":
    main()
