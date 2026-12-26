"""What the linearising transform does to estimation, and why constants are fitted on the rate.

Truth: the dual-site law with K_A = K_B (denominator swing 1.0 each), A = 1,
randomised designs. Three estimators of (A, K_A, K_B) given the correct terms:
  linearised  ordinary least squares on y = sqrt(P_A P_B / r), K_i = c_i / c_0, A = c_0^-2
  nls_log     nonlinear least squares on log r with K_i >= 0 (the harness default)
  nls_raw     nonlinear least squares on r itself (unweighted)
Reported: relative bias and RMSE of each constant, and the coverage of the
nls_log 95% confidence intervals.

Usage: python experiments/exp_transform_noise.py [--reps N] [--workers W]
"""

from __future__ import annotations

from common import cell_seed, run_cells, write_result  # first: pins BLAS to one thread before numpy loads

import argparse
import time
import warnings

import numpy as np
from scipy import stats

from exp_calibration import RANGES
from hwscreen.designs import randomized_uniform
from hwscreen.estimate import fit_hw, linearised_constants
from hwscreen.families import dual_site
from hwscreen.simulate import simulate_rates, strength_to_K

FAMILY = dual_site("P_A", "P_B", ["P_A", "P_B"])
SIZES = [12, 24, 48, 96, 192]
SIGMAS = [0.02, 0.05, 0.10, 0.20]
A_TRUE = 1.0
K_TRUE = {"P_A": strength_to_K(1.0, 0.1, 1.0), "P_B": strength_to_K(1.0, 0.1, 1.0)}


def run_cell(args):
    n, sigma, reps = args
    seq = np.random.SeedSequence(cell_seed("transform_noise", n, sigma))
    est = {m: {"A": [], "P_A": [], "P_B": []} for m in ("linearised", "nls_log", "nls_raw")}
    covered = {"A": 0, "P_A": 0, "P_B": 0}
    failures = {"linearised": 0}
    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        D = randomized_uniform(n, {s: RANGES[s] for s in ("P_A", "P_B")}, rng)
        P = {c: D[c].to_numpy() for c in D.columns}
        r = simulate_rates(D, FAMILY, A_TRUE, K_TRUE, sigma, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lin = linearised_constants(P, r, FAMILY)
            fl = fit_hw(P, r, FAMILY, loss="log")
            fr = fit_hw(P, r, FAMILY, loss="raw")
        if not np.isfinite(lin["A"]):
            failures["linearised"] += 1
        est["linearised"]["A"].append(lin["A"])
        est["nls_log"]["A"].append(fl.A)
        est["nls_raw"]["A"].append(fr.A)
        for s in ("P_A", "P_B"):
            est["linearised"][s].append(lin["K"][s])
            est["nls_log"][s].append(fl.K[s])
            est["nls_raw"][s].append(fr.K[s])
        # Wald intervals: A on the log scale, K on the natural scale
        t = stats.t.ppf(0.975, max(fl.n - fl.n_params, 1))
        lo, hi = np.log(fl.A) - t * fl.se_logA, np.log(fl.A) + t * fl.se_logA
        covered["A"] += lo <= np.log(A_TRUE) <= hi
        for s in ("P_A", "P_B"):
            lo, hi = fl.K[s] - t * fl.se_K[s], fl.K[s] + t * fl.se_K[s]
            covered[s] += lo <= K_TRUE[s] <= hi
    truth = {"A": A_TRUE, **K_TRUE}
    metrics = {}
    for m, by in est.items():
        metrics[m] = {}
        for p, vals in by.items():
            v = np.asarray(vals, float)
            v = v[np.isfinite(v)]
            rel = v / truth[p] - 1.0
            metrics[m][p] = {"rel_bias": float(np.mean(rel)), "rel_median_bias": float(np.median(rel)),
                             "rel_rmse": float(np.sqrt(np.mean(rel**2))), "n_finite": int(v.size)}
    return {"n": n, "sigma": sigma, "reps": reps, "metrics": metrics,
            "coverage_nls_log": {p: covered[p] / reps for p in covered}, "failures": failures}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    jobs = [(n, s, args.reps) for n in SIZES for s in SIGMAS]
    started = time.perf_counter()
    cells = run_cells("transform_noise", jobs, run_cell, args.workers)
    write_result("transform_noise", {
        "config": {"family": FAMILY.name, "A_true": A_TRUE, "K_true": K_TRUE, "sizes": SIZES,
                   "sigmas": SIGMAS, "reps": args.reps, "design": "randomized", "noise": "lognormal"},
        "seconds": time.perf_counter() - started, "cells": cells}, __file__)
    print(f"{len(jobs)} cells in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
