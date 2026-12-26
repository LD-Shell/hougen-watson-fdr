"""Exploratory reanalysis of the Slotboom et al. micro-Berty runs.

Use the original selection algorithm. Within each model specification report
BY separately for each isotherm, then BY across *the same raw p-values* over
all four isotherms. The latter is a different reporting family. The 3- and
6-term analyses and time adjustment are sensitivity analyses, not primary
tests or independent confirmations. The ratio is a term involving two species.
"""
import os
import sys
from pathlib import Path
import json
import csv
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("HW_BASE", HERE.parents[1])).resolve()
sys.path[:0] = [str(BASE), str(BASE / "experiments")]

import numpy as np
from scipy.stats import false_discovery_control
from hwscreen.io import load_dataset
from hwscreen.selectors import FreedmanLaneSelector, adjusted_p_values
from exp_case_methanol_measured import BETA_MAIN, ISOTHERMS, families_at, subset

B = 100_000
OUT = HERE / "results"
NAMES = ["sqrt_H2", "H2O", "CO", "CO2", "MeOH", "H2O_over_H2"]
SPECS = {"original_5": [0,1,2,3,4], "expanded_6": [0,1,2,3,4,5],
         "published_basis_3": [0,1,5], "original_5_time": [0,1,2,3,4],
         "expanded_6_time": [0,1,2,3,4,5]}

def by(p):
    a = false_discovery_control(p, method="by")
    np.testing.assert_allclose(a, adjusted_p_values(p, "by"), atol=1e-12)
    return a

def calculate():
    data, _ = load_dataset("methanol_seidel2018_cstr")
    archive = json.loads((BASE / "results/case_methanol_measured.json").read_text())
    results = []
    assert sum(data.beta_CO2 < BETA_MAIN) == 100
    for name, indices in SPECS.items():
        group = []
        for t in ISOTHERMS:
            g, p, r = subset(data, t, BETA_MAIN)
            fam = families_at(t)[0]
            y = fam.transform(p, r)
            X = np.column_stack([fam.terms(p), p["P_H2O"] / p["P_H2"]])[:, indices]
            # When time is included, keep it in every reduced and full regression
            # but exclude it from the list of hypotheses in both BY adjustments.
            if name.endswith("_time"):
                X = np.column_stack([X, g.tos_d.to_numpy()])
            z = (X - X.mean(axis=0)) / X.std(axis=0)
            assert np.linalg.matrix_rank(z) == X.shape[1]
            coef = np.linalg.lstsq(np.column_stack([np.ones(len(r)), X]), y, rcond=None)[0]
            sel = FreedmanLaneSelector(random_state=0, n_permutations=B).select(X, y)
            p_raw = sel.p_values[:len(indices)]
            local = by(p_raw)
            if name == "original_5":
                record = archive["isotherms"][str(t)]["sensitivity_beta_100k"][str(BETA_MAIN)]
                expected = [record["q_values_conditional_exp3"][s] for s in fam.species]
                np.testing.assert_allclose(local, expected, rtol=1e-12)
            for j, index in enumerate(indices):
                group.append(dict(specification=name, temperature_C=int(t), n=len(r),
                                  term=NAMES[index], permutations=B, seed=0,
                                  slope=coef[j+1], p=p_raw[j], by_T=local[j],
                                  design_condition=np.linalg.cond(z),
                                  max_leverage=np.max(np.sum(np.linalg.qr(
                                      np.column_stack([np.ones(len(r)),z]))[0]**2, axis=1))))
        pooled = by(np.array([x["p"] for x in group]))
        for row, q_adj in zip(group, pooled):
            row["by_across_T"] = q_adj
        results.extend(group)
        print(name, "min across T", round(min(pooled), 6), "locally selected",
              [(x["temperature_C"], x["term"], round(x["by_T"],6), np.sign(x["slope"]).item())
               for x in group if x["by_T"] <= 0.1], flush=True)
    return results

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = calculate()
    with (OUT / "methanol_sensitivity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
