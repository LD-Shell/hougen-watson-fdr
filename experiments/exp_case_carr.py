"""Case study: n-pentane isomerization, the 24 runs of Carr (1960).

The rate law Bates and Watts (1988) fit to these data is the single-site,
reversible Hougen–Watson form
    r = A (p_nC5 - p_iC5 / 1.632) / (1 + K_H p_H2 + K_n p_nC5 + K_i p_iC5).
Three families are screened with hydrogen, n-pentane and isopentane as
candidates: that form; the same with hydrogen adsorbing dissociatively; and a
dual-site form with the same driving force. For each: both gates, all
conventional practices, the family layer, the verdict for open species, and
the unweighted least-squares fit on r that Bates and Watts used, for
reference. The screen is repeated with the run-15 hydrogen pressure of the
IPEC copy (305.0 instead of 305.7 psia).

Usage: python experiments/exp_case_carr.py
"""

from __future__ import annotations

from common import run_all_methods, write_result  # first: pins BLAS to one thread before numpy loads

import warnings

import numpy as np
from beamfeat import BeamFeatRegressor  # noqa: F401  (discovery mode below goes through hwscreen)

from hwscreen.estimate import fit_hw
from hwscreen.families import custom
from hwscreen.io import load_dataset
from hwscreen.screen import discover_terms, screen_rate_forms, species_screen

K_EQ = 1.632
CANDIDATES = ("P_H2", "P_nC5", "P_iC5")


def driving_force(P):
    return P["P_nC5"] - P["P_iC5"] / K_EQ


FAMILIES = [
    custom("single-site, molecular H2", driving_force, 1, {s: "molecular" for s in CANDIDATES},
           ("P_nC5", "P_iC5"), "Bates and Watts form"),
    custom("single-site, dissociative H2", driving_force, 1,
           {"P_H2": "dissociative", "P_nC5": "molecular", "P_iC5": "molecular"}, ("P_nC5", "P_iC5")),
    custom("dual-site", driving_force, 2, {s: "molecular" for s in CANDIDATES}, ("P_nC5", "P_iC5")),
]


def analyse(P, r, verdict_reps=400):
    screens = {f"{fam.name} | {gate}": species_screen(P, r, fam, gate=gate).to_dict()
               for fam in FAMILIES for gate in ("marginal", "conditional")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = screen_rate_forms(P, r, FAMILIES, q=0.1, gate="conditional", verdict=True, verdict_reps=verdict_reps)
        baselines = {fam.name: run_all_methods(P, r, fam, q=0.1, seed=0) for fam in FAMILIES}
    return screens, report, baselines


def main():
    table, prov = load_dataset("carr1960_isomerization")
    P = {c: table[c].to_numpy(float) for c in CANDIDATES}
    r = table["rate"].to_numpy(float)
    screens, report, baselines = analyse(P, r)

    # Bates and Watts' fit: unweighted least squares on r, all three constants
    bw = fit_hw(P, r, FAMILIES[0], loss="raw")
    corr = bw.cov / np.sqrt(np.outer(np.diag(bw.cov), np.diag(bw.cov)))
    # theta1 of the Bates-Watts parameterisation is A / K_nC5; its standard error by the delta method
    theta1 = bw.A / bw.K["P_nC5"]
    grad = np.zeros(len(bw.cov))
    grad[0] = theta1                                   # d theta1 / d log A
    grad[1 + CANDIDATES.index("P_nC5")] = -theta1 / bw.K["P_nC5"]
    se_theta1 = float(np.sqrt(grad @ bw.cov @ grad))
    bates_watts = {"A": bw.A, "K": bw.K, "se_K": bw.se_K, "rss": bw.rss, "sigma_raw": bw.sigma,
                   "theta1": theta1, "se_theta1": se_theta1,
                   "correlation_of_estimates": corr.tolist(), "parameter_order": ["log A"] + list(CANDIDATES),
                   "reference": {"source": "Sulieman (2021), arXiv:2101.08608, Table 2 (fit of the same model to the "
                                           "24 runs of Bates and Watts 1988)",
                                 "theta": [35.92, 0.071, 0.038, 0.167], "se": [8.21, 0.178, 0.099, 0.415],
                                 "corr_theta2_theta3": 0.998, "corr_theta2_theta4": 0.998, "corr_theta3_theta4": 0.995}}

    # Sensitivity: IPEC's run-15 hydrogen value
    P_alt = {k: v.copy() for k, v in P.items()}
    P_alt["P_H2"][14] = 305.0
    alt_screens = {f"{fam.name} | {gate}": species_screen(P_alt, r, fam, gate=gate).certified
                   for fam in FAMILIES for gate in ("marginal", "conditional")}
    same = all(tuple(screens[k]["certified"]) == tuple(v) for k, v in alt_screens.items())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        discovery = discover_terms(P, r, FAMILIES[0], gate="conditional", q=0.1, random_state=0)
    discovery = {k: discovery[k] for k in ("certified", "printed", "equation", "fdr_controlled", "fdr_scope", "warnings")}

    write_result("case_carr", {
        "dataset": {"name": "carr1960_isomerization", "n_runs": len(r), "source": prov["source"]["original"]["citation"],
                    "doi": prov["source"]["original"]["doi"],
                    "corr": np.corrcoef(np.column_stack([P[c] for c in CANDIDATES]), rowvar=False).tolist()},
        "species_screens": screens,
        "report": {"verdict": report.verdict, "ranking": report.ranking,
                   "table": report.table.to_dict(orient="records"), "runs_needed": report.runs_needed,
                   "fits": {fr.family: {"certified": fr.fit_certified, "full": fr.fit_full, "reset_p": fr.reset_p,
                                        "signs_ok": fr.signs_ok, "cv_rmse_log": fr.cv_rmse,
                                        "gate": fr.screen.gate} for fr in report.families}},
        "baselines": baselines, "bates_watts_unweighted_fit": bates_watts,
        "sensitivity_run15_h2_305.0": {"certified": alt_screens, "unchanged": same,
                                        "run15_hydrogen_used_psia": float(P["P_H2"][14]),
                                        "run15_hydrogen_alternative_psia": 305.0, "run": 15},
        "discovery_mode": discovery}, __file__)
    print("\n".join(report.verdict))
    print("sensitivity unchanged:", same)


if __name__ == "__main__":
    main()
