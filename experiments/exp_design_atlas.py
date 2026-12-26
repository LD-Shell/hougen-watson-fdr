"""Design atlas: the smallest adsorption term the screen certifies, by run count and noise.

Truth: the dual-site law of the calibration study with K_A fixed (denominator
swing 1.0) and the strength of the B term, delta_B = K_B (P_B,max - P_B,min),
varied over a grid. C and D do not adsorb. For each design, noise level, run
count and strength, the probability that the screen certifies B (power) and
the false-term rate are estimated. delta*_80 is the smallest strength with
power >= 0.8, interpolated on log strength.

Usage: python experiments/exp_design_atlas.py [--reps N] [--workers W] [--fast]
"""

from __future__ import annotations

from common import cell_seed, run_cells, write_result  # first: pins BLAS to one thread before numpy loads

import argparse
import time
import warnings

import numpy as np

from beamfeat.selection import PermutationSelector
from exp_calibration import FAMILY, RANGES, SPECIES, make_design
from hwscreen.selectors import FreedmanLaneSelector, by_select
from hwscreen.simulate import simulate_rates, strength_to_K

STRENGTHS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
SIZES = [12, 16, 24, 32, 48, 64, 96, 128, 192]
SIGMAS = [0.02, 0.05, 0.10, 0.20]
DESIGNS = ["randomized", "integral"]
DELTA_A = 1.0


def run_cell(args):
    design, n, sigma, delta, reps = args
    K = {"P_A": strength_to_K(DELTA_A, *RANGES["P_A"]), "P_B": strength_to_K(delta, *RANGES["P_B"])}
    seq = np.random.SeedSequence(cell_seed("atlas", design, n, sigma, delta))
    hits = {"marginal": 0, "conditional": 0}
    false_terms = {"marginal": 0, "conditional": 0}
    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        D = make_design(design, n, rng)
        P = {c: D[c].to_numpy() for c in D.columns}
        r = simulate_rates(D, FAMILY, 1.0, K, sigma, rng)
        y, G = FAMILY.transform(P, r), FAMILY.terms(P)
        seed = int(rng.integers(0, 2**31 - 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm = PermutationSelector(target_fdr=0.1, random_state=seed, correction="by").select(G, y).p_values
            pc = FreedmanLaneSelector(target_fdr=0.1, random_state=seed, correction="by").select(G, y).p_values
        for gate, p in (("marginal", pm), ("conditional", pc)):
            sel = {SPECIES[i] for i in by_select(p, 0.1)}
            hits[gate] += "P_B" in sel
            false_terms[gate] += len(sel & {"P_C", "P_D"})
    return {"design": design, "n": n, "sigma": sigma, "delta": delta, "reps": reps,
            "power": {g: hits[g] / reps for g in hits},
            "false_terms_per_fit": {g: false_terms[g] / reps for g in false_terms}}


def delta_star(cells, design, gate, sigma, n, target=0.8):
    pts = sorted((c["delta"], c["power"][gate]) for c in cells
                 if c["design"] == design and c["sigma"] == sigma and c["n"] == n)
    for (d0, p0), (d1, p1) in zip(pts, pts[1:]):
        if p0 < target <= p1:
            w = (target - p0) / (p1 - p0) if p1 > p0 else 1.0
            return float(np.exp(np.log(d0) + w * (np.log(d1) - np.log(d0))))
    if pts and pts[0][1] >= target:
        return float(pts[0][0])  # already reached at the smallest strength tested
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    designs, sizes, sigmas, strengths, reps = DESIGNS, SIZES, SIGMAS, STRENGTHS, args.reps
    if args.fast:
        designs, sizes, sigmas, strengths, reps = ["randomized"], [24, 96], [0.05], [0.3, 1.0], 20
    jobs = [(d, n, s, dl, reps) for d in designs for n in sizes for s in sigmas for dl in strengths]
    started = time.perf_counter()
    cells = run_cells("design_atlas", jobs, run_cell, args.workers)
    summary = []
    for d in designs:
        for g in ("marginal", "conditional"):
            for s in sigmas:
                for n in sizes:
                    summary.append({"design": d, "gate": g, "sigma": s, "n": n,
                                    "delta_star_80": delta_star(cells, d, g, s, n)})
    write_result("design_atlas", {
        "config": {"family": FAMILY.name, "species": SPECIES, "ranges": RANGES, "delta_A": DELTA_A,
                   "strengths": strengths, "sizes": sizes, "sigmas": sigmas, "designs": designs,
                   "reps": reps, "q": 0.1, "correction": "by", "power_target": 0.8,
                   "strength_definition": "delta_B = K_B * (P_B,max - P_B,min)"},
        "seconds": time.perf_counter() - started, "cells": cells, "delta_star": summary}, __file__)
    print(f"{len(jobs)} cells in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
