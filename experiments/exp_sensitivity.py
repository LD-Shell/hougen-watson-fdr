"""Sensitivity studies under beamfeat 0.9.0's HC3 conditional gate:

  A. Multiplicity choice for M = 4 species: Benjamini-Yekutieli (FDR, default)
     versus Holm step-down (FWER) on the same conditional HC3 permutation p-values.
  B. Errors in variables: lognormal measurement noise on the partial pressures
     (sigma_p in {0, 0.02, 0.05}) in addition to 5% rate noise, in randomised
     and coupled designs.

Uses the exact same dual-site truth, ranges and designs as exp_calibration.py.

Usage: python experiments/exp_sensitivity.py [--reps N] [--workers W]
"""

from __future__ import annotations

from common import cell_seed, run_cells, score, summarise, write_result  # first: pins BLAS

import argparse
import time
import warnings

import numpy as np

from exp_calibration import A_TRUE, FAMILY, RANGES, SCENARIOS, SPECIES, make_design
from hwscreen.selectors import FreedmanLaneSelector, by_select, holm_select
from hwscreen.simulate import simulate_rates, strength_to_K


def run_cell(args):
    part, scenario, design, n, sigma_r, sigma_p, reps = args
    strengths = SCENARIOS[scenario]
    truth = set(strengths)
    K = {s: strength_to_K(v, *RANGES[s]) for s, v in strengths.items()}
    seq = np.random.SeedSequence(cell_seed("sensitivity", part, scenario, design, n, sigma_r, sigma_p))
    recs = {"BY": [], "Holm": []}
    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        D = make_design(design, n, rng)
        r = simulate_rates(D, FAMILY, A_TRUE, K, sigma_r, rng)
        P = {c: D[c].to_numpy() for c in D.columns}
        if sigma_p > 0.0:
            # Analyst observes noisy pressures; true rate came from true pressures
            P = {c: v * np.exp(sigma_p * rng.standard_normal(v.size)) for c, v in P.items()}
        y, G = FAMILY.transform(P, r), FAMILY.terms(P)
        seed = int(rng.integers(0, 2**31 - 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = FreedmanLaneSelector(target_fdr=0.1, random_state=seed, correction="by").select(G, y).p_values
        sel_by = tuple(SPECIES[i] for i in by_select(p, 0.1))
        sel_holm = tuple(SPECIES[i] for i in holm_select(p, 0.1))
        recs["BY"].append(score(sel_by, truth, SPECIES))
        recs["Holm"].append(score(sel_holm, truth, SPECIES))
    return [
        {"part": part, "scenario": scenario, "design": design, "n": n, "sigma_r": sigma_r,
         "sigma_p": sigma_p, "correction": corr, **summarise(recs[corr])}
        for corr in ("BY", "Holm")
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    jobs = []
    # Part A: BY vs Holm at q = 0.1 across randomised, coupled_0.95, integral
    for d in ("randomized", "coupled_0.95", "integral"):
        for n in (12, 24, 96):
            for s in (0.05, 0.20):
                jobs.append(("holm", "main", d, n, s, 0.0, args.reps))
            jobs.append(("holm", "global_null", d, n, 0.05, 0.0, args.reps))
    # Part B: Errors in variables (pressure noise) at 5% rate noise
    for d in ("randomized", "coupled_0.8", "coupled_0.95"):
        for n in (48, 96, 192):
            for sp in (0.0, 0.02, 0.05):
                jobs.append(("eiv", "main", d, n, 0.05, sp, args.reps))
    started = time.perf_counter()
    outs = run_cells("sensitivity", jobs, run_cell, args.workers)
    cells = [row for out in outs for row in out]
    write_result("sensitivity", {
        "config": {"family": FAMILY.name, "species": SPECIES, "ranges": RANGES, "reps": args.reps,
                   "q": 0.1, "gate": "conditional (HC3 via beamfeat 0.9.0)",
                   "parts": {"holm": "BY vs Holm multiplicity control at level 0.1",
                             "eiv": "lognormal pressure measurement noise sigma_p at 5% rate noise"}},
        "seconds": time.perf_counter() - started, "cells": cells}, __file__)
    print(f"{len(jobs)} cells in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
