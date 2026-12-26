"""The family layer: is the right Hougen–Watson family ranked first, and separably?

Three true families on the species A, B, C, D (partial pressures 0.1-1 bar,
randomised design; denominator swing 1.0 for each adsorbing species):

  dual-site      r = A P_A P_B / (1 + K_A P_A + K_B P_B)^2
  single-site    r = A P_A / (1 + K_A P_A + K_B P_B)        (B adsorbs, does not react)
  Eley-Rideal    r = A P_A P_B / (1 + K_A P_A)              (B reacts from the gas)

Each dataset is screened under all three families with candidates A, B, C, D
(screen_rate_forms, default conditional gate). Reported: how often the true family ranks
first by cross-validated prediction of log r with screening inside each fold; how often it is separable from
both rivals (one-sided Wilcoxon (SciPy auto), p < 0.05); how often RESET flags each
wrong family; and how often the certified species under the true family are
exactly the true adsorbing species.

Usage: python experiments/exp_family_layer.py [--reps N] [--workers W]
"""

from __future__ import annotations

from common import cell_seed, run_cells, write_result  # first: pins BLAS to one thread before numpy loads

import argparse
import time
import warnings

import numpy as np

from exp_calibration import RANGES, SPECIES
from hwscreen.designs import randomized_uniform
from hwscreen.families import dual_site, eley_rideal, single_site
from hwscreen.screen import screen_rate_forms
from hwscreen.simulate import simulate_rates, strength_to_K

CANDIDATES = list(SPECIES)
FAMILIES = {
    "dual-site": dual_site("P_A", "P_B", CANDIDATES, name="dual-site"),
    "single-site": single_site("P_A", CANDIDATES, name="single-site"),
    "Eley-Rideal": eley_rideal("P_A", "P_B", CANDIDATES, name="Eley-Rideal"),
}
TRUTH_K = {
    "dual-site": {"P_A": 1.0, "P_B": 1.0},
    "single-site": {"P_A": 1.0, "P_B": 1.0},
    "Eley-Rideal": {"P_A": 1.0},
}
SIZES = [12, 24, 48, 96]
SIGMAS = [0.05, 0.10]


def run_cell(args):
    true_name, n, sigma, reps = args
    fam = FAMILIES[true_name]
    K = {s: strength_to_K(v, *RANGES[s]) for s, v in TRUTH_K[true_name].items()}
    truth = set(TRUTH_K[true_name])
    seq = np.random.SeedSequence(cell_seed("family_layer", true_name, n, sigma))
    counts = {"ranked_first": 0, "separable_from_all": 0, "species_exact_true_family": 0}
    reset_flag = {name: 0 for name in FAMILIES}
    rank_first = {name: 0 for name in FAMILIES}
    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        D = randomized_uniform(n, RANGES, rng)
        r = simulate_rates(D, fam, 1.0, K, sigma, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = screen_rate_forms(D, r, list(FAMILIES.values()), q=0.1, gate="conditional", verdict=False,
                                    random_state=int(rng.integers(0, 2**31 - 1)))
        first = rep.ranking[0]["family"]
        rank_first[first] += 1
        counts["ranked_first"] += first == true_name
        if first == true_name and all(rk["separable_from_best"] for rk in rep.ranking[1:]):
            counts["separable_from_all"] += 1
        for fr in rep.families:
            if np.isfinite(fr.reset_p) and fr.reset_p < 0.05:
                reset_flag[fr.family] += 1
            if fr.family == true_name and set(fr.screen.certified) == truth:
                counts["species_exact_true_family"] += 1
    return {"true_family": true_name, "n": n, "sigma": sigma, "reps": reps,
            **{k: v / reps for k, v in counts.items()},
            "reset_flag_rate": {k: v / reps for k, v in reset_flag.items()},
            "ranked_first_rate": {k: v / reps for k, v in rank_first.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    jobs = [(t, n, s, args.reps) for t in FAMILIES for n in SIZES for s in SIGMAS]
    started = time.perf_counter()
    cells = run_cells("family_layer", jobs, run_cell, args.workers)
    write_result("family_layer", {
        "config": {"families": list(FAMILIES), "truth_strengths": TRUTH_K, "candidates": CANDIDATES,
                   "sizes": SIZES, "sigmas": SIGMAS, "reps": args.reps, "design": "randomized",
                   "q": 0.1, "gate": "conditional", "separability": "one-sided Wilcoxon (SciPy auto) p < 0.05 vs best"},
        "seconds": time.perf_counter() - started, "cells": cells}, __file__)
    print(f"{len(jobs)} cells in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
