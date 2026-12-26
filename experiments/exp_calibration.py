"""Calibration on simulated truth: false adsorption terms and power, by design, runs and noise.

Truth: a Langmuir–Hinshelwood dual-site reaction A + B -> C on a catalyst where
A and B adsorb and neither the product C nor the diluent D does:

    r = A_true P_A P_B / (1 + K_A P_A + K_B P_B)^2,

with every partial pressure between 0.1 and 1 bar. All four species are
candidates for the adsorption term. A reported C or D term is a false
adsorption term. The global-null scenario sets K_A = K_B = 0 (pure power-law
kinetics), where every reported term is false. The product-inhibition
scenario lets C adsorb as strongly as A and B, so only a D term is false and
the power to find C is measured where C moves with A. The integral design
couples the outlet pressures of A, B and C through conversion.

Usage: python experiments/exp_calibration.py [--reps N] [--workers W] [--fast]
"""

from __future__ import annotations

from common import METHODS, RESULTS, cell_seed, run_all_methods, run_cells, score, summarise, write_result  # first: pins BLAS to one thread before numpy loads

import argparse
import gzip
import itertools
import json
import time

import numpy as np

from hwscreen.designs import (coupled, factorial, integral_reactor, latin_hypercube,
                              one_factor_at_a_time, randomized_uniform)
from hwscreen.families import dual_site
from hwscreen.simulate import simulate_rates, strength_to_K

SPECIES = ("P_A", "P_B", "P_C", "P_D")
RANGES = {s: (0.1, 1.0) for s in SPECIES}
FAMILY = dual_site("P_A", "P_B", SPECIES)
A_TRUE = 1.0
SCENARIOS = {
    "main": {"P_A": 1.0, "P_B": 1.0},      # denominator swing K * (1.0 - 0.1) = 1.0 per adsorbing species
    "global_null": {},                    # no adsorption term at all
    "product_inhibition": {"P_A": 1.0, "P_B": 1.0, "P_C": 1.0},  # the product adsorbs too
}
DESIGNS = ["randomized", "lhs", "factorial", "ofat", "coupled_0.5", "coupled_0.8", "coupled_0.95",
           "integral"]
REDUCED_SIGMAS = (0.05, 0.10)  # noise levels run for the two secondary scenarios
SIZES = [12, 24, 48, 96, 192]
SIGMAS = [0.02, 0.05, 0.10, 0.20]


def make_design(name: str, n: int, rng: np.random.Generator):
    if name == "randomized":
        return randomized_uniform(n, RANGES, rng)
    if name == "lhs":
        return latin_hypercube(n, RANGES, rng)
    if name == "factorial":
        return factorial(n, RANGES, rng)
    if name == "ofat":
        return one_factor_at_a_time(n, RANGES, rng)
    if name.startswith("coupled_"):
        return coupled(n, RANGES, rng, [("P_C", "P_A", float(name.split("_")[1]))])
    if name == "integral":
        return integral_reactor(n, rng)
    raise ValueError(name)


def run_cell(args):
    """Selections of every method on every replicate of one cell (compact strings)."""
    scenario, design, n, sigma, reps = args
    strengths = SCENARIOS[scenario]
    K = {s: strength_to_K(v, *RANGES[s]) for s, v in strengths.items()}
    seq = np.random.SeedSequence(cell_seed("calibration", scenario, design, n, sigma))
    selections = []
    max_corr = []
    started = time.perf_counter()
    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        D = make_design(design, n, rng)
        P = {c: D[c].to_numpy() for c in D.columns}
        r = simulate_rates(D, FAMILY, A_TRUE, K, sigma, rng)
        seed = int(rng.integers(0, 2**31 - 1))
        sel = run_all_methods(P, r, FAMILY, q=0.1, seed=seed)
        selections.append(["+".join(sel[m]) for m in METHODS])
        c = np.corrcoef(FAMILY.terms(P), rowvar=False)
        np.fill_diagonal(c, 0.0)
        max_corr.append(float(np.max(np.abs(c))))
    return {"key": [scenario, design, n, sigma], "methods": METHODS, "selections": selections,
            "mean_max_abs_corr": float(np.mean(max_corr)), "seconds": time.perf_counter() - started}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--fast", action="store_true", help="12 reps, randomized + coupled_0.8 only")
    ap.add_argument("--name", default="calibration")
    args = ap.parse_args()
    designs, sizes, sigmas, reps = DESIGNS, SIZES, SIGMAS, args.reps
    if args.fast:
        designs, sizes, sigmas, reps = ["randomized", "coupled_0.8"], [24, 96], [0.05], 12
    cells = [(sc, d, n, s, reps) for sc in SCENARIOS for d in designs for n in sizes for s in sigmas
             if sc == "main" or s in REDUCED_SIGMAS]
    started = time.perf_counter()
    outs = run_cells(args.name, cells, run_cell, args.workers)
    summaries = []
    RESULTS.mkdir(exist_ok=True)
    with gzip.open(RESULTS / f"{args.name}_records.jsonl.gz", "wt") as fh:
        for out in outs:
            scenario, design, n, sigma = out["key"]
            truth = set(SCENARIOS[scenario])
            per_method = {m: [] for m in METHODS}
            for rep, row in enumerate(out["selections"]):
                for m, sel in zip(out["methods"], row):
                    chosen = tuple(s for s in sel.split("+") if s)
                    rec = score(chosen, truth, SPECIES)
                    per_method[m].append(rec)
                    fh.write(json.dumps({"scenario": scenario, "design": design, "n": n, "sigma": sigma,
                                         "rep": rep, "method": m, "selected": sel, **rec}) + "\n")
            for m in METHODS:
                summaries.append({"scenario": scenario, "design": design, "n": n, "sigma": sigma,
                                  "method": m, "mean_max_abs_corr": out["mean_max_abs_corr"],
                                  **summarise(per_method[m])})
    write_result(args.name, {
        "config": {"species": SPECIES, "ranges": RANGES, "family": FAMILY.name, "A_true": A_TRUE,
                   "scenarios": SCENARIOS, "designs": designs, "sizes": sizes, "sigmas": sigmas,
                   "reps": reps, "q": 0.1, "n_permutations_min": 2000,
                   "strength_definition": "K_i * (P_i,max - P_i,min)", "noise": "lognormal",
                   "methods": METHODS},
        "seconds_this_run": time.perf_counter() - started,
        "cell_seconds_total": float(sum(o["seconds"] for o in outs)), "cells": summaries,
        "records_file": f"results/{args.name}_records.jsonl.gz"}, __file__)
    print(f"{len(cells)} cells, {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
