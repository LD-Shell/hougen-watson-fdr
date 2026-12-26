"""Targeted statistical robustness checks addressing three inference boundaries:

  A. Statistical baselines (part='stat_baselines'):
     Compares three HC3-studentized tests with identical Benjamini-Yekutieli (q=0.1)
     multiplicity control on the same linearized Hougen-Watson target:
       1. HC3 Freedman-Lane permutation + BY (default in hwscreen / beamfeat 0.9.0; 2,000 permutations)
       2. HC3 parametric t-test + BY (Student-t with df = n - M - 1)
       3. HC3 restricted Rademacher wild bootstrap + BY (1,000 Rademacher draws, add-one p-value)
  B. End-to-end family-selection FDR (part='family_fdr'):
     Measures species FDR (i) within the true family, (ii) within the CV-selected
     leading family when the true family is in the library, and (iii) within the
     CV-selected family when the true family is omitted from the library (alongside
     Ramsey RESET detection rates).
  C. Post-selection confidence-interval coverage (part='post_selection_ci'):
     Compares 95% Jacobian CI coverage of bounded log-rate NLS under known support
     {A, B} versus after actual HC3 conditional screening (both at strong signal
     delta_B = 1.0 and near the ~80% detection boundary delta_B = 0.28, 0.14, 0.08).

Usage: python experiments/exp_robustness_checks.py [--workers W]
"""

from __future__ import annotations

from common import cell_seed, run_cells, score, summarise, write_result  # first: pins BLAS

import argparse
import time
import warnings

import numpy as np
from beamfeat.selection import _orthonormal_basis, _residual, _standardise
from scipy import stats

from exp_calibration import A_TRUE, FAMILY, RANGES, SCENARIOS, SPECIES, make_design
from exp_family_layer import CANDIDATES, FAMILIES, TRUTH_K
from hwscreen.designs import randomized_uniform
from hwscreen.estimate import fit_hw
from hwscreen.families import dual_site
from hwscreen.screen import screen_rate_forms
from hwscreen.selectors import FreedmanLaneSelector, by_select, required_permutations
from hwscreen.simulate import simulate_rates, strength_to_K

LEVERAGE_FLOOR = 1e-12
COL_TOL = 1e-10
TIE_TOL = 1e-12


def _hc3_stat_and_wildboot_p(G: np.ndarray, y: np.ndarray, q: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute parametric HC3 t-test p-values and restricted Rademacher wild-bootstrap p-values.

    Uses the exact same column standardization, rank-revealing SVD basis, double
    orthogonalization, and leverage floor as beamfeat 0.9.0's HC3 Freedman-Lane
    selector, with B = max(1000, required_permutations(m, q, "by")) = 1,000
    Rademacher sign draws for the wild bootstrap.
    """
    n, m = G.shape
    df = n - m - 1
    if df < 2:
        ones = np.ones(m, dtype=float)
        return ones, ones.copy()

    Xs = _standardise(G)
    yc = y - float(np.mean(y))
    y_norm = float(np.linalg.norm(yc))
    if y_norm == 0.0:
        ones = np.ones(m, dtype=float)
        return ones, ones.copy()

    B = max(1000, required_permutations(m, q, "by"))
    rng = np.random.default_rng(seed)
    # Shared Rademacher signs (+1 / -1) across candidates for this dataset
    signs = rng.choice(np.array([-1.0, 1.0]), size=(B, n))

    p_ttest = np.ones(m, dtype=float)
    p_wild = np.ones(m, dtype=float)
    ones_col = np.ones((n, 1), dtype=float)

    for j in range(m):
        other = np.delete(Xs, j, axis=1)
        Z = np.hstack([ones_col, other])
        Q = _orthonormal_basis(Z)
        g_res = _residual(Q, Xs[:, j])
        g_norm = float(np.linalg.norm(g_res))
        col_norm = float(np.linalg.norm(Xs[:, j]))
        if col_norm == 0.0 or g_norm <= COL_TOL * col_norm:
            continue
        u = g_res / g_norm
        e_red = _residual(Q, y)
        if float(np.linalg.norm(e_red)) <= COL_TOL * y_norm:
            continue

        h = np.sum(Q * Q, axis=1) + u * u
        w = (u * u) / np.maximum(1.0 - h, LEVERAGE_FLOOR) ** 2

        # Observed HC3 statistic
        proj0 = float(e_red @ u)
        rem0 = e_red - proj0 * u
        se0 = float(np.sqrt(np.sum(w * rem0 * rem0)))
        t0 = np.inf if (abs(proj0) > 0.0 and se0 == 0.0) else (abs(proj0) / se0 if se0 > 0.0 else 0.0)
        p_ttest[j] = float(2.0 * stats.t.sf(t0, df)) if np.isfinite(t0) else 0.0

        # Restricted Rademacher wild bootstrap: M_{-j} (s_b * e_{-j})
        star = _residual(Q, signs * e_red[None, :])
        proj_b = star @ u
        along_b = np.abs(proj_b)
        rem_b = star - proj_b[:, None] * u[None, :]
        se_b = np.sqrt(np.sum((rem_b * rem_b) * w[None, :], axis=1))
        t_b = np.where(along_b > 0.0, np.inf, 0.0)
        np.divide(along_b, se_b, out=t_b, where=se_b > 0.0)
        thresh = t0 * (1.0 - TIE_TOL) if np.isfinite(t0) else np.inf
        exceed = int(np.sum(t_b >= thresh))
        p_wild[j] = (1.0 + exceed) / (B + 1.0)

    return p_ttest, p_wild


def run_stat_baseline_cell(args):
    scenario, design, n, sigma, reps = args
    strengths = SCENARIOS[scenario]
    truth = set(strengths)
    K = {s: strength_to_K(v, *RANGES[s]) for s, v in strengths.items()}
    seq = np.random.SeedSequence(cell_seed("robust_stat_baselines", scenario, design, n, sigma))
    recs = {"HC3 FL + BY": [], "HC3 t-test + BY": [], "HC3 wildboot + BY": []}
    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        D = make_design(design, n, rng)
        r = simulate_rates(D, FAMILY, A_TRUE, K, sigma, rng)
        P = {c: D[c].to_numpy() for c in D.columns}
        y, G = FAMILY.transform(P, r), FAMILY.terms(P)
        seed = int(rng.integers(0, 2**31 - 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_fl = FreedmanLaneSelector(target_fdr=0.1, random_state=seed, correction="by").select(G, y).p_values
        p_tt, p_wb = _hc3_stat_and_wildboot_p(G, y, 0.1, seed)
        for name, pvals in (("HC3 FL + BY", p_fl), ("HC3 t-test + BY", p_tt), ("HC3 wildboot + BY", p_wb)):
            sel = tuple(SPECIES[i] for i in by_select(pvals, 0.1))
            recs[name].append(score(sel, truth, SPECIES))
    return [
        {"scenario": scenario, "design": design, "n": n, "sigma": sigma, "method": name, **summarise(recs[name])}
        for name in ("HC3 FL + BY", "HC3 t-test + BY", "HC3 wildboot + BY")
    ]


def run_family_fdr_cell(args):
    true_name, n, sigma, reps = args
    fam = FAMILIES[true_name]
    K = {s: strength_to_K(v, *RANGES[s]) for s, v in TRUTH_K[true_name].items()}
    truth = set(TRUTH_K[true_name])
    wrong_fams = [f for name, f in FAMILIES.items() if name != true_name]
    all_fams = list(FAMILIES.values())
    seq = np.random.SeedSequence(cell_seed("robust_family_fdr", true_name, n, sigma))

    rec_true, rec_cv, rec_sep, rec_omit = [], [], [], []
    reset_omit_flags = 0
    cv_picked_true = 0
    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        D = randomized_uniform(n, RANGES, rng)
        r = simulate_rates(D, fam, 1.0, K, sigma, rng)
        seed = int(rng.integers(0, 2**31 - 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep_all = screen_rate_forms(D, r, all_fams, q=0.1, gate="conditional", verdict=False, random_state=seed)
            rep_omit = screen_rate_forms(D, r, wrong_fams, q=0.1, gate="conditional", verdict=False, random_state=seed)

        by_name = {fr.family: fr for fr in rep_all.families}
        # 1. Within true family
        rec_true.append(score(by_name[true_name].screen.certified, truth, CANDIDATES))
        # 2. Within CV-selected winning family (library complete)
        win = rep_all.ranking[0]["family"]
        cv_picked_true += int(win == true_name)
        rec_cv.append(score(by_name[win].screen.certified, truth, CANDIDATES))
        if all(rk["separable_from_best"] for rk in rep_all.ranking[1:]):
            rec_sep.append(score(by_name[win].screen.certified, truth, CANDIDATES))
        # 3. Library misspecified: true family omitted
        by_name_o = {fr.family: fr for fr in rep_omit.families}
        win_o = rep_omit.ranking[0]["family"]
        rec_omit.append(score(by_name_o[win_o].screen.certified, truth, CANDIDATES))
        if np.isfinite(by_name_o[win_o].reset_p) and by_name_o[win_o].reset_p < 0.05:
            reset_omit_flags += 1

    s_true = summarise(rec_true)
    s_cv = summarise(rec_cv)
    s_sep = summarise(rec_sep) if rec_sep else None
    s_omit = summarise(rec_omit)
    return {
        "true_family": true_name, "n": n, "sigma": sigma, "reps": reps,
        "cv_ranked_true": cv_picked_true / reps,
        "true_family_fdr": s_true["FDP"], "true_family_power": s_true["power"], "true_family_exact": s_true["exact"],
        "cv_selected_fdr": s_cv["FDP"], "cv_selected_power": s_cv["power"], "cv_selected_exact": s_cv["exact"],
        "cv_selected_any_false": s_cv["any_false"],
        "separable_frac": len(rec_sep) / reps,
        "separable_fdr": None if s_sep is None else s_sep["FDP"],
        "omitted_cv_fdr": s_omit["FDP"], "omitted_cv_power": s_omit["power"],
        "omitted_cv_any_false": s_omit["any_false"], "omitted_reset_flag": reset_omit_flags / reps,
    }


def _check_ci(fit, A_true: float, K_true: dict[str, float]) -> dict[str, bool]:
    t = float(stats.t.ppf(0.975, max(fit.n - fit.n_params, 1)))
    out = {"A": (np.log(fit.A) - t * fit.se_logA) <= np.log(A_true) <= (np.log(fit.A) + t * fit.se_logA)}
    for s, kt in K_true.items():
        if s in fit.K:
            out[s] = (fit.K[s] - t * fit.se_K[s]) <= kt <= (fit.K[s] + t * fit.se_K[s])
    return out


def run_post_selection_ci_cell(args):
    regime, n, sigma, delta_b, reps = args
    K_true = {"P_A": strength_to_K(1.0, *RANGES["P_A"]), "P_B": strength_to_K(delta_b, *RANGES["P_B"])}
    fam_known = dual_site("P_A", "P_B", ["P_A", "P_B"])
    seq = np.random.SeedSequence(cell_seed("robust_post_ci", regime, n, sigma, delta_b))

    cov_known = {"A": 0, "P_A": 0, "P_B": 0}
    cov_sel_B = 0
    cov_exact = {"A": 0, "P_A": 0, "P_B": 0}
    rel_bias_sel_B = []
    rel_bias_known_B = []
    n_sel_B = 0
    n_exact = 0
    n_any_false = 0

    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        D = randomized_uniform(n, RANGES, rng)
        P = {c: D[c].to_numpy() for c in D.columns}
        r = simulate_rates(D, FAMILY, A_TRUE, K_true, sigma, rng)
        y, G = FAMILY.transform(P, r), FAMILY.terms(P)
        seed = int(rng.integers(0, 2**31 - 1))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # 1. Known support {P_A, P_B}
            f_known = fit_hw(P, r, fam_known, loss="log")
            ck = _check_ci(f_known, A_TRUE, K_true)
            for k in cov_known:
                cov_known[k] += int(ck[k])
            rel_bias_known_B.append(f_known.K["P_B"] / K_true["P_B"] - 1.0)

            # 2. Actual HC3 conditional screening over all 4 candidates, then NLS on certified support
            sel_res = FreedmanLaneSelector(target_fdr=0.1, random_state=seed, correction="by").select(G, y)
            certified = [SPECIES[i] for i in sel_res.selected]
            if any(s not in ("P_A", "P_B") for s in certified):
                n_any_false += 1
            if "P_B" in certified:
                n_sel_B += 1
                fam_sel = dual_site("P_A", "P_B", certified)
                f_sel = fit_hw(P, r, fam_sel, loss="log")
                cs = _check_ci(f_sel, A_TRUE, K_true)
                cov_sel_B += int(cs["P_B"])
                rel_bias_sel_B.append(f_sel.K["P_B"] / K_true["P_B"] - 1.0)
                if set(certified) == {"P_A", "P_B"}:
                    n_exact += 1
                    for k in cov_exact:
                        cov_exact[k] += int(cs[k])

    return {
        "regime": regime, "n": n, "sigma": sigma, "delta_B": delta_b, "reps": reps,
        "select_rate_B": n_sel_B / reps,
        "exact_support_rate": n_exact / reps,
        "any_false_rate": n_any_false / reps,
        "cov_known": {k: cov_known[k] / reps for k in cov_known},
        "cov_post_B_when_selected": (cov_sel_B / n_sel_B) if n_sel_B else None,
        "cov_post_exact_support": ({k: cov_exact[k] / n_exact for k in cov_exact} if n_exact else None),
        "rel_bias_known_B": float(np.mean(rel_bias_known_B)),
        "rel_bias_post_B_when_selected": (float(np.mean(rel_bias_sel_B)) if rel_bias_sel_B else None),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    started = time.perf_counter()

    # Part A: Statistical baselines (400 reps/cell)
    jobs_a = []
    for des in ("randomized", "coupled_0.95", "integral"):
        for n in (12, 24, 48, 96):
            for scen, sig in (("main", 0.05), ("main", 0.20), ("global_null", 0.05)):
                jobs_a.append((scen, des, n, sig, 400))
    outs_a = run_cells("robust_stat_baselines", jobs_a, run_stat_baseline_cell, args.workers)
    cells_a = [row for out in outs_a for row in out]

    # Part B: Family-selection end-to-end FDR (200 reps/cell)
    jobs_b = [(t, n, 0.05, 200) for t in FAMILIES for n in (12, 24, 48, 96)]
    cells_b = run_cells("robust_family_fdr", jobs_b, run_family_fdr_cell, args.workers)

    # Part C: Post-selection vs known-support CI coverage (400 reps/cell)
    jobs_c = [
        ("strong", 12, 0.05, 1.0, 400),
        ("strong", 24, 0.05, 1.0, 400),
        ("strong", 48, 0.05, 1.0, 400),
        ("strong", 96, 0.05, 1.0, 400),
        ("boundary", 12, 0.05, 0.28, 400),
        ("boundary", 24, 0.05, 0.14, 400),
        ("boundary", 48, 0.05, 0.08, 400),
    ]
    cells_c = run_cells("robust_post_ci", jobs_c, run_post_selection_ci_cell, args.workers)

    elapsed = time.perf_counter() - started
    write_result("robustness_checks", {
        "config": {
            "q": 0.1,
            "part_a": "HC3 Freedman-Lane + BY (2,000 permutations) vs HC3 parametric t-test + BY vs HC3 restricted Rademacher wild bootstrap + BY (1,000 draws; 400 reps/cell)",
            "part_b": "End-to-end species FDR after foldwise-CV family selection, with true family present and omitted (200 reps/cell, 5% noise)",
            "part_c": "95% Jacobian CI coverage under known support {A,B} vs after actual HC3 conditional screening at strong signal and near the 80% detection boundary (400 reps/cell, 5% noise)",
        },
        "seconds": elapsed,
        "stat_baselines": cells_a,
        "family_fdr": cells_b,
        "post_selection_ci": cells_c,
    }, __file__)
    print(f"Done robustness_checks in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
