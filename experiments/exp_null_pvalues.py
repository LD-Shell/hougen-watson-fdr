"""Direct check of Proposition 1: are the null species' p-values uniform?

Same truth as the calibration study (A and B adsorb; C and D do not). For
each design, run count and noise level, the marginal and conditional p-values
of C and D are collected over many replicates and compared with the uniform
distribution: the share below 0.05 and 0.10, and a one-sample
Kolmogorov-Smirnov test. Under randomised designs Proposition 1 says the
marginal p-values are valid; under coupling of C with A it says nothing,
and they are expected to pile up near zero for C (the false friend) but not
for D.

Usage: python experiments/exp_null_pvalues.py [--reps N] [--workers W]
"""

from __future__ import annotations

from common import cell_seed, run_cells, write_result  # first: pins BLAS to one thread before numpy loads

import argparse
import time
import warnings

import numpy as np
from beamfeat.selection import PermutationSelector
from scipy import stats

from exp_calibration import A_TRUE, FAMILY, RANGES, make_design
from hwscreen.selectors import FreedmanLaneSelector
from hwscreen.simulate import simulate_rates, strength_to_K

DESIGNS = ["randomized", "lhs", "factorial", "coupled_0.8", "integral"]
SIZES = [12, 24, 96]
SIGMAS = [0.05, 0.20]


def run_cell(args):
    design, n, sigma, reps = args
    K = {s: strength_to_K(1.0, *RANGES[s]) for s in ("P_A", "P_B")}
    seq = np.random.SeedSequence(cell_seed("null_pvalues", design, n, sigma))
    pv = {g: {"P_C": [], "P_D": []} for g in ("marginal", "conditional")}
    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        D = make_design(design, n, rng)
        P = {c: D[c].to_numpy() for c in D.columns}
        r = simulate_rates(D, FAMILY, A_TRUE, K, sigma, rng)
        y, G = FAMILY.transform(P, r), FAMILY.terms(P)
        seed = int(rng.integers(0, 2**31 - 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm = PermutationSelector(target_fdr=0.1, random_state=seed, n_permutations=999, auto_permutations=False,
                                     correction="bh").select(G, y).p_values
            pc = FreedmanLaneSelector(target_fdr=0.1, random_state=seed, n_permutations=999,
                                      max_permutations=999).select(G, y).p_values
        for gate, p in (("marginal", pm), ("conditional", pc)):
            pv[gate]["P_C"].append(float(p[2]))
            pv[gate]["P_D"].append(float(p[3]))
    out = {"design": design, "n": n, "sigma": sigma, "reps": reps, "summary": {}}
    for gate in pv:
        for sp in ("P_C", "P_D"):
            arr = np.asarray(pv[gate][sp])
            # p-values of a 999-permutation test live on the grid k/1000; compare with that discrete uniform
            ks = stats.kstest(arr, "uniform")
            out["summary"][f"{gate}|{sp}"] = {"share_le_0.05": float(np.mean(arr <= 0.05)),
                                              "share_le_0.10": float(np.mean(arr <= 0.10)),
                                              "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                                              "mean": float(arr.mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    jobs = [(d, n, s, args.reps) for d in DESIGNS for n in SIZES for s in SIGMAS]
    started = time.perf_counter()
    cells = run_cells("null_pvalues", jobs, run_cell, args.workers)
    write_result("null_pvalues", {"config": {"designs": DESIGNS, "sizes": SIZES, "sigmas": SIGMAS, "reps": args.reps,
                                             "n_permutations": 999, "truth": "A, B adsorb (strength 1.0); C, D do not"},
                                  "cells": cells, "seconds": time.perf_counter() - started}, __file__)
    print(f"{len(jobs)} cells in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
