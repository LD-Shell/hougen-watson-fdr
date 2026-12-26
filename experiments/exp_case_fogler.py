"""Case study: the twelve methylcyclohexane runs of Fogler (2016), Table P10-16B.

The textbook asks which of four rate laws describes the data. Three are
Hougen–Watson families (laws 2-4); law 1 is a power law. For each family the
species screen is run with hydrogen and methylcyclohexane as candidates for
the adsorption term, with both gates; the conventional practices are run on
the same candidates; the family layer ranks the laws; the power law is
fitted by least squares on log r for comparison; and the verdict says how
many runs a hydrogen adsorption term would need. Finally, beamfeat's
estimator pipeline is run on the same rows to show what it does with twelve
runs: it cannot split them for a holdout and so reports no FDR guarantee.

Usage: python experiments/exp_case_fogler.py
"""

from __future__ import annotations

from common import ROOT, run_all_methods, write_result  # first: pins BLAS to one thread before numpy loads

import warnings

import numpy as np
import pandas as pd
from beamfeat import BeamFeatRegressor

from hwscreen.families import custom, single_site
from hwscreen.io import load_dataset
from hwscreen.screen import cv_log_errors, screen_rate_forms, species_screen

FAMILIES = [
    single_site("P_M", ["P_M", "P_H2"], name="law 2: k P_M / (1 + K_M P_M + K_H2 P_H2)"),
    custom("law 3: k P_M P_H2 / (1 + K_M P_M + K_H2 P_H2)^2", lambda P: P["P_M"] * P["P_H2"], 2,
           {"P_M": "molecular", "P_H2": "molecular"}, ("P_M", "P_H2")),
    custom("law 4: k P_M P_H2 / (1 + K_M P_M + K_H2 P_H2)", lambda P: P["P_M"] * P["P_H2"], 1,
           {"P_M": "molecular", "P_H2": "molecular"}, ("P_M", "P_H2")),
]


def power_law_cv(P, r, folds=None):
    """Law 1, k P_M^a P_H2^b, by least squares on log r, with the same out-of-fold errors."""
    X = np.column_stack([np.ones(len(r)), np.log(P["P_M"]), np.log(P["P_H2"])])
    y = np.log(r)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    errs = np.empty(len(r))
    for i in range(len(r)):
        keep = np.arange(len(r)) != i
        c, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        errs[i] = y[i] - X[i] @ c
    return {"k": float(np.exp(coef[0])), "alpha_M": float(coef[1]), "beta_H2": float(coef[2]),
            "cv_rmse_log": float(np.sqrt(np.mean(errs**2))), "cv_errors": errs.tolist()}


def main():
    table, prov = load_dataset("fogler_p10_16b")
    P = {"P_M": table["P_M"].to_numpy(float), "P_H2": table["P_H2"].to_numpy(float)}
    r = table["rate"].to_numpy(float)
    screens = {}
    for fam in FAMILIES:
        for gate in ("marginal", "conditional"):
            s = species_screen(P, r, fam, gate=gate)
            screens[f"{fam.name} | {gate}"] = s.to_dict()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = screen_rate_forms(P, r, FAMILIES, q=0.1, gate="conditional", verdict=True, verdict_reps=400)
        baselines = {fam.name: run_all_methods(P, r, fam, q=0.1, seed=0) for fam in FAMILIES}
    # Verdicts for hydrogen under law 2:
    #   (a) conditional HC3 at K_H2 = 0.106 (above, in report.runs_needed)
    #   (b) conditional classical (homoscedastic) at K_H2 = 0.106
    #   (c) marginal gate at K_H2 = 0.106 (invalid under r = 0.31 correlation)
    #   (d) null check at K_H2 = 0.0 for all three gates: shows that the marginal
    #       gate's rising curve is false-positive leakage from P_M, and that classical
    #       studentisation inflates false certifications under the 25-fold denominator
    #       heteroscedasticity while HC3 controls them.
    from hwscreen.verdict import power_curve, runs_needed
    law2_full = report.families[0].fit_full
    k_plan = law2_full["ci95_K"]["P_H2"][1]
    sizes = report.runs_needed[FAMILIES[0].name]["P_H2"]["sizes"]
    verdict_marginal = runs_needed(P, r, FAMILIES[0], {"P_H2": k_plan},
                                   {"P_H2": "upper 95% confidence limit (largest term these data allow)"},
                                   gate="marginal", q=0.1, reps=400, random_state=0)
    verdict_classical = runs_needed(P, r, FAMILIES[0], {"P_H2": k_plan},
                                    {"P_H2": "upper 95% confidence limit (largest term these data allow)"},
                                    gate="conditional", studentize="classical", q=0.1, reps=400, random_state=0)
    K_null = {"P_M": law2_full["K"]["P_M"], "P_H2": 0.0}
    null_check = {}
    for label, g_name, stud in (("conditional_hc3", "conditional", "hc3"),
                                ("conditional_classical", "conditional", "classical"),
                                ("marginal", "marginal", "hc3")):
        pc = power_curve(P, r, FAMILIES[0], ["P_H2"], g_name, 0.1, "by", sizes, 400,
                         random_state=0, A=law2_full["A"], K=K_null, sigma=law2_full["sigma_log"],
                         studentize=stud)
        null_check[label] = {"sizes": pc["sizes"], "false_cert_rate": pc["power"]["P_H2"], "reps": pc["reps"]}
    leverage = None
    X = np.column_stack([np.ones(len(r)), P["P_M"], P["P_H2"]])
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    leverage = {"max": float(np.max(np.diag(H))), "run_of_max": int(np.argmax(np.diag(H)) + 1),
                "P_M_of_max": float(P["P_M"][np.argmax(np.diag(H))]), "mean": float(np.mean(np.diag(H)))}
    law1 = power_law_cv(P, r)
    best_errs = np.asarray(report.families[[fr.family for fr in report.families].index(report.ranking[0]["family"])].cv_errors)
    from scipy import stats
    d = np.asarray(law1["cv_errors"]) ** 2 - best_errs**2
    law1["wilcoxon_p_vs_best_HW"] = float(stats.wilcoxon(d, alternative="greater").pvalue)

    # beamfeat's estimator pipeline on the same twelve rows, law-2 target
    y = FAMILIES[0].transform(P, r)
    X = pd.DataFrame({"P_M": P["P_M"], "P_H2": P["P_H2"]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = BeamFeatRegressor(max_depth=1, unary_ops=("sqrt",), binary_ops=(), fitted_ops=(),
                                  units={"P_M": "atm", "P_H2": "atm"}, random_state=0).fit(X, y)
    estimator = {"fdr_controlled": model.fdr_controlled_, "fdr_scope": model.fdr_scope_,
                 "equation": model.equation(precision=4),
                 "warnings": sorted({str(w.message)[:220] for w in caught})}

    write_result("case_fogler", {
        "dataset": {"name": "fogler_p10_16b", "n_runs": len(r), "source": prov["source"]["citation"],
                    "original_doi": prov["source"]["original_data"]["doi"],
                    "corr_PM_PH2": float(np.corrcoef(P["P_M"], P["P_H2"])[0, 1])},
        "species_screens": screens,
        "report": {"verdict": report.verdict, "ranking": report.ranking,
                   "table": report.table.to_dict(orient="records"), "runs_needed": report.runs_needed,
                   "fits": {fr.family: {"certified": fr.fit_certified, "full": fr.fit_full,
                                        "reset_p": fr.reset_p, "signs_ok": fr.signs_ok,
                                        "cv_rmse_log": fr.cv_rmse} for fr in report.families}},
        "baselines": baselines, "law1_power_law": law1, "beamfeat_estimator_path": estimator,
        "verdict_law2_hydrogen_marginal_gate": verdict_marginal,
        "verdict_law2_hydrogen_classical_gate": verdict_classical,
        "verdict_law2_hydrogen_null_check": null_check,
        "design_leverage": leverage}, __file__)
    print("\n".join(report.verdict))


if __name__ == "__main__":
    main()
