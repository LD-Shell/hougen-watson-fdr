"""Measured case: methanol synthesis on BASF S3-86, the 140 CSTR runs that Seidel et al. (2018)
took from Vollbrecht's doctoral thesis, as published by Slotboom et al. (2020).

Question: within the CO2-hydrogenation family of Vanden Bussche and Froment
(1996), which species does the adsorption term of the methanol rate contain?

Selection rule, fixed before screening: a run is screened only where the
CO2-route driving force is well defined, beta_CO2 < 0.8 (runs at or beyond the
CO2-route equilibrium by the measured gas composition cannot be described by
a CO2-only numerator; near-equilibrium runs amplify errors in the driving
force). Sensitivity at 0.5 and 0.9. Screening is per isotherm.

Families (same numerator p_CO2 p_H2 (1 - beta_CO2), adsorption-term exponent
3, 2 or 1); candidates H2 (square-root form), H2O, CO, CO2, MeOH. The report
uses the default conditional HC3 gate (and both gates are recorded per family
and isotherm). Rates are F_in gamma y_MeOH (rate x catalyst mass); a constant
catalyst mass cancels in the screen.

Run order: the feeds were changed in blocks over the campaign, so time on
stream is confounded with feed composition. The script records the sequence
of feed types, the rank correlation of the feed's CO fraction with time on
stream in each isotherm, and every pair of runs made at identical
temperature, pressure, flow and feed (all 140 runs), whose change in rate
measures a change of the catalyst directly.

Usage: python experiments/exp_case_methanol_measured.py
"""

from __future__ import annotations

from common import run_all_methods, write_result  # first: pins BLAS to one thread before numpy loads

import itertools
import warnings

import numpy as np
from scipy import stats

from hwscreen.designs import design_diagnostics
from hwscreen.families import custom
from hwscreen.io import load_dataset
from hwscreen.screen import discover_terms, screen_rate_forms, species_screen
from hwscreen.verdict import runs_needed

CANDIDATES = ("P_H2", "P_H2O", "P_CO", "P_CO2", "P_MeOH")
FORMS = {"P_H2": "dissociative", "P_H2O": "molecular", "P_CO": "molecular", "P_CO2": "molecular", "P_MeOH": "molecular"}
ISOTHERMS = (230.0, 240.0, 250.0, 260.0)
BETA_MAIN, BETA_SENS = 0.8, (0.5, 0.9)
FEED_KEY = ("T_C", "P_bar", "phiV_mL_min", "CO2_in_molpct", "CO_in_molpct", "H2_in_molpct")


def families_at(T_C: float):
    TK = T_C + 273.15
    K1 = 10.0 ** (3066.0 / TK - 10.592)

    def D(P, K1=K1):
        return P["P_CO2"] * P["P_H2"] * (1.0 - P["P_H2O"] * P["P_MeOH"] / (K1 * P["P_H2"] ** 3 * P["P_CO2"]))

    return [custom(f"CO2 route, exponent {m}", D, m, FORMS, ("P_CO2", "P_H2", "P_H2O", "P_MeOH"),
                   "numerator of Vanden Bussche and Froment (1996)") for m in (3, 2, 1)]


def feed_type(co_in: float, co2_in: float) -> str:
    """Feeds carry traces (0.005 mol%) of the carbon oxide they omit."""
    if co2_in < 0.5:
        return "CO only"
    if co_in < 0.5:
        return "CO2 only"
    return "CO + CO2"


def feed_sequence(table):
    """Consecutive runs with the same feed type, in order of time on stream."""
    t = table.sort_values("tos_d").copy()
    t["feed"] = [feed_type(a, b) for a, b in zip(t["CO_in_molpct"], t["CO2_in_molpct"])]
    t["segment"] = (t["feed"] != t["feed"].shift()).cumsum()
    return [{"feed": g["feed"].iloc[0], "n_runs": int(len(g)),
             "time_on_stream_d": [float(g["tos_d"].min()), float(g["tos_d"].max())],
             "CO_in_molpct": [float(g["CO_in_molpct"].min()), float(g["CO_in_molpct"].max())],
             "CO2_in_molpct": [float(g["CO2_in_molpct"].min()), float(g["CO2_in_molpct"].max())],
             "T_C": sorted(float(x) for x in g["T_C"].unique())}
            for _, g in t.groupby("segment", sort=True)]


def repeated_conditions(table):
    """Every pair of runs at identical temperature, pressure, flow and feed; change in rate, later run over earlier."""
    pairs = []
    for key, g in table.groupby(list(FEED_KEY)):
        g = g.sort_values("tos_d")
        for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
            pairs.append({"runs": [int(a["run"]), int(b["run"])], "T_C": float(key[0]),
                          "feed": feed_type(key[4], key[3]), "days_apart": float(b["tos_d"] - a["tos_d"]),
                          "change_pct": float(100.0 * (b["rW_MeOH_mol_min"] / a["rW_MeOH_mol_min"] - 1.0))})

    def summary(sel):
        ch, dt = [p["change_pct"] for p in sel], [p["days_apart"] for p in sel]
        return {"n_pairs": len(sel), "n_fell": sum(c < 0 for c in ch),
                "change_pct": [min(ch), max(ch)], "days_apart": [min(dt), max(dt)]}

    co_hot = [p for p in pairs if p["feed"] == "CO only" and p["T_C"] >= 240.0]
    other = [p for p in pairs if not (p["feed"] == "CO only" and p["T_C"] >= 240.0)]
    return {"grouped_by": list(FEED_KEY), "pairs": pairs, "all": summary(pairs),
            "co_only_240_to_260": summary(co_hot), "other": summary(other)}


def subset(table, T_C, beta_max):
    g = table[(table["T_C"] == T_C) & (table["beta_CO2"] < beta_max)]
    P = {c: g[c].to_numpy(float) for c in CANDIDATES}
    return g, P, g["rW_MeOH_mol_min"].to_numpy(float)


def main():
    table, prov = load_dataset("methanol_seidel2018_cstr")
    out = {"selection": {"beta_main": BETA_MAIN, "beta_sensitivity": BETA_SENS}, "isotherms": {}}
    for T_C in ISOTHERMS:
        g, P, r = subset(table, T_C, BETA_MAIN)
        fams = families_at(T_C)
        rec = {"n_runs": int(len(r)), "design": design_diagnostics(fams[0].terms(P), list(CANDIDATES))}
        rec["screens"] = {f"{f.name} | {gate}": species_screen(P, r, f, gate=gate).to_dict()
                          for f in fams for gate in ("marginal", "conditional")}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = screen_rate_forms(P, r, fams, q=0.1, gate="conditional", verdict=False)
            rec["baselines_exponent3"] = run_all_methods(P, r, fams[0], q=0.1, seed=0)
            # Verdict for the published (exponent 3) family only, 100 simulated campaigns per run count
            fr3 = [fr for fr in rep.families if fr.family == fams[0].name][0]
            plan, basis = {}, {}
            for sp in fams[0].species:
                if sp in fr3.screen.certified:
                    continue
                k_hat, upper = fr3.fit_full["K"].get(sp, 0.0), fr3.fit_full["ci95_K"].get(sp, [0.0, 0.0])[1]
                if k_hat > 1e-10:
                    plan[sp], basis[sp] = k_hat, "fitted constant"
                elif upper > 1e-10:
                    plan[sp], basis[sp] = upper, "upper 95% confidence limit (largest term these data allow)"
            rec["verdict_exponent3"] = (runs_needed(P, r, fams[0], plan, basis, gate=fr3.screen.gate, q=0.1,
                                                    reps=100, grid=(1, 2, 4, 8, 16), random_state=0) if plan else {})
        rec["report"] = {"verdict": rep.verdict, "ranking": rep.ranking, "table": rep.table.to_dict(orient="records"),
                         "fits": {fr.family: {"certified": fr.fit_certified, "full": fr.fit_full, "reset_p": fr.reset_p,
                                              "signs_ok": fr.signs_ok, "cv_rmse_log": fr.cv_rmse, "gate": fr.screen.gate}
                                  for fr in rep.families}}
        best = [fr for fr in rep.families if fr.family == rep.ranking[0]["family"]][0]
        rho, p_rho = stats.spearmanr(g["tos_d"].to_numpy(), np.asarray(best.cv_errors))
        rec["residual_vs_time_on_stream"] = {"spearman_rho": float(rho), "p": float(p_rho)}
        x_co = (g["CO_in_molpct"] / (g["CO_in_molpct"] + g["CO2_in_molpct"])).to_numpy()
        rho_x, p_x = stats.spearmanr(g["tos_d"].to_numpy(), x_co)
        rec["feed_co_fraction_vs_time_on_stream"] = {"spearman_rho": float(rho_x), "p": float(p_x)}
        for beta in BETA_SENS:
            gs, Ps, rs = subset(table, T_C, beta)
            if len(rs) >= 8:
                sc_c = species_screen(Ps, rs, fams[0], gate="conditional")
                sc_m = species_screen(Ps, rs, fams[0], gate="marginal")
                rec[f"sensitivity_beta_{beta}"] = {
                    "n_runs": int(len(rs)),
                    "n_permutations": int(sc_c.n_permutations),
                    "certified_conditional_exp3": list(sc_c.certified),
                    "q_values_conditional_exp3": sc_c.q_values,
                    "certified_marginal_exp3": list(sc_m.certified)}
            else:
                rec[f"sensitivity_beta_{beta}"] = {"n_runs": int(len(rs)), "skipped": True}
        # High-budget (100,000 permutations) sensitivity check across all three equilibrium cutoffs (m = 3)
        rec["sensitivity_beta_100k"] = {}
        for beta in (0.5, BETA_MAIN, 0.9):
            gs, Ps, rs = subset(table, T_C, beta)
            if len(rs) >= 8:
                sc_hi = species_screen(Ps, rs, fams[0], gate="conditional", n_permutations=100_000, random_state=0)
                rec["sensitivity_beta_100k"][str(beta)] = {
                    "n_runs": int(len(rs)),
                    "n_permutations": int(sc_hi.n_permutations),
                    "certified_conditional_exp3": list(sc_hi.certified),
                    "q_values_conditional_exp3": sc_hi.q_values,
                }
            else:
                rec["sensitivity_beta_100k"][str(beta)] = {"n_runs": int(len(rs)), "skipped": True}
        out["isotherms"][str(T_C)] = rec
        print(f"T = {T_C}: n = {len(r)}; " + " | ".join(rep.verdict[1:]))
    g, P, r = subset(table, 230.0, BETA_MAIN)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        disc = discover_terms(P, r, families_at(230.0)[0], gate="conditional", q=0.1,
                              species=["P_H2", "P_H2O", "P_CO2"], random_state=0, fitted_ops=())
        disc_eq = discover_terms(P, r, families_at(230.0)[0], gate="conditional", q=0.1,
                                 species=["P_H2", "P_H2O", "P_CO2"], random_state=0,
                                 fitted_ops=(), input_test="equation")
    out["discovery_230C"] = {k: disc[k] for k in ("certified", "printed", "equation", "fdr_controlled", "fdr_scope", "warnings")}
    ratio = P["P_H2O"] / P["P_H2"]
    out["discovery_230C"]["ratio_correlations"] = {sp: float(np.corrcoef(ratio, P[sp])[0, 1]) for sp in CANDIDATES}
    out["discovery_230C"]["selection_report"] = [{k: row[k] for k in ("formula", "p_value", "q_value", "screened")}
                                                 for row in disc["selection_report"] or []]
    out["discovery_230C_equation_test"] = {
        k: disc_eq[k] for k in ("certified", "printed", "equation", "fdr_controlled", "fdr_scope",
                                "input_report", "input_test_equation", "warnings")
    }
    out["dataset"] = {"name": "methanol_seidel2018_cstr", "doi": prov["source"]["dataset"]["doi"],
                      "article_doi": prov["source"]["article"]["doi"], "original_doi": prov["source"]["original_experiments"]["doi"],
                      "published_conclusion": prov["source"]["article"]["published_conclusion_quoted"],
                      "n_cstr_runs": int(len(table)), "n_beta_ge_1": int((table["beta_CO2"] >= 1).sum()),
                      "n_selected": int((table["beta_CO2"] < BETA_MAIN).sum()),
                      "time_on_stream_max_d": float(table["tos_d"].max())}
    out["feed_sequence"] = feed_sequence(table)
    out["repeated_conditions"] = rep = repeated_conditions(table)
    for seg in out["feed_sequence"]:
        print(f"  {seg['time_on_stream_d'][0]:6.2f}-{seg['time_on_stream_d'][1]:6.2f} d  {seg['feed']:9s} {seg['n_runs']:3d} runs")
    for grp in ("co_only_240_to_260", "other"):
        sm = rep[grp]
        print(f"  repeats, {grp}: {sm['n_pairs']} pairs ({sm['n_fell']} fell), change {sm['change_pct'][0]:+.2f} to "
              f"{sm['change_pct'][1]:+.2f}%, {sm['days_apart'][0]:.2f}-{sm['days_apart'][1]:.2f} d apart")
    write_result("case_methanol_measured", out, __file__)


if __name__ == "__main__":
    main()
