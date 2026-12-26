"""The other two case studies of ADoK, regenerated as rate data.

Source: de Carvalho Servia et al. (2024), Digital Discovery 3, 954-968
(case studies 2 and 3, with the stoichiometry of the authors' code).

N2O decomposition:
    r = 2 C^2 / (1 + 5 C),  dC_N2O/dt = -r, dC_N2/dt = r, dC_O2/dt = r/2;
    initial (N2O, N2, O2) in {(5,0,0), (10,0,0), (5,2,0), (5,0,3), (0,2,3)} M.
    The last experiment contains no N2O, so its rate is zero throughout and it
    carries no rate information; it is excluded. Family: numerator C_N2O^2,
    exponent 1; candidates N2O, N2, O2; truth: N2O only.
Isomerization A = B:
    r = (7 C_A - 3 C_B) / (4 C_A + 2 C_B + 6) = (7/6)(C_A - 3/7 C_B) / (1 + 2/3 C_A + 1/3 C_B);
    initial (A, B) in {(2,0), (10,0), (2,2), (10,2), (10,1)} M. Family: numerator
    C_A - 3 C_B / 7, exponent 1; candidates A, B; truth: A and B.
Designs (both new, labelled as such): "states", the states the published batch
experiments pass through (30 samples on [0, 10] h), observed as rates with
relative noise; "box", independent steady-state Latin-hypercube runs over the
ranges specified in CASES below (N2O: 0.2-10, N2: 0-10, O2: 0-5 M; A: 2-10,
B: 0-2 M). Same procedures and metrics as the calibration study.

Usage: python experiments/exp_case_adok_more.py [--reps N] [--workers W]
"""

from __future__ import annotations

from common import METHODS, cell_seed, run_all_methods, run_cells, score, summarise, write_result  # first

import argparse
import time

import numpy as np
from scipy.integrate import solve_ivp

from hwscreen.designs import latin_hypercube
from hwscreen.families import custom

CASES = {
    "N2O": {
        "species": ("C_N2O", "C_N2", "C_O2"), "truth": {"C_N2O"},
        "ics": [(5, 0, 0), (10, 0, 0), (5, 2, 0), (5, 0, 3)],
        "excluded_ics": [(0, 2, 3)],
        "box": {"C_N2O": (0.2, 10.0), "C_N2": (0.0, 10.0), "C_O2": (0.0, 5.0)},
    },
    "isomerization": {
        "species": ("C_A", "C_B"), "truth": {"C_A", "C_B"},
        "ics": [(2, 0), (10, 0), (2, 2), (10, 2), (10, 1)], "excluded_ics": [],
        "box": {"C_A": (2.0, 10.0), "C_B": (0.0, 2.0)},
    },
}


def rate(case, P):
    if case == "N2O":
        c = P["C_N2O"]
        return 2.0 * c**2 / (1.0 + 5.0 * c)
    return (7.0 * P["C_A"] - 3.0 * P["C_B"]) / (4.0 * P["C_A"] + 2.0 * P["C_B"] + 6.0)


def family(case):
    if case == "N2O":
        return custom("N2O, numerator C_N2O^2", lambda P: np.asarray(P["C_N2O"]) ** 2, 1,
                      {s: "molecular" for s in CASES[case]["species"]}, ("C_N2O",))
    return custom("A=B, numerator C_A - 3 C_B/7", lambda P: np.asarray(P["C_A"]) - 3.0 * np.asarray(P["C_B"]) / 7.0, 1,
                  {s: "molecular" for s in CASES[case]["species"]}, ("C_A", "C_B"))


def states(case):
    sp = CASES[case]["species"]
    t_eval = np.linspace(0.0, 10.0, 30)
    rows = []
    for ic in CASES[case]["ics"]:
        def rhs(t, c):
            P = dict(zip(sp, c))
            r = rate(case, P)
            if case == "N2O":
                return [-r, r, r / 2.0]
            return [-r, r]
        sol = solve_ivp(rhs, (0.0, 10.0), [float(v) for v in ic], t_eval=t_eval, rtol=1e-10, atol=1e-12, method="LSODA")
        rows.append(sol.y.T)
    X = np.vstack(rows)
    P = {s: X[:, i] for i, s in enumerate(sp)}
    keep = rate(case, P) > 1e-6          # rates that vanish (equilibrium or no reactant) carry no information
    return {s: v[keep] for s, v in P.items()}, int((~keep).sum())


def run_cell(args):
    case, design, n, sigma, reps = args
    fam = family(case)
    sp = CASES[case]["species"]
    truth = CASES[case]["truth"]
    seq = np.random.SeedSequence(cell_seed("adok_more", case, design, n, sigma))
    base = states(case)[0] if design == "states" else None
    recs = {m: [] for m in METHODS}
    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        if design == "states":
            P = {k: v.copy() for k, v in base.items()}
        else:
            D = latin_hypercube(n, CASES[case]["box"], rng)
            P = {c: D[c].to_numpy() for c in D.columns}
            if case == "isomerization":       # keep the forward direction of the reversible reaction
                P["C_B"] = np.minimum(P["C_B"], 0.9 * 7.0 / 3.0 * P["C_A"])
        r = rate(case, P) * np.exp(sigma * rng.standard_normal(len(P[sp[0]])))
        sel = run_all_methods(P, r, fam, q=0.1, seed=int(rng.integers(0, 2**31 - 1)))
        for m in METHODS:
            recs[m].append(score(sel[m], truth, sp))
    return [{"case": case, "design": design, "n": n, "sigma": sigma, "method": m, **summarise(recs[m])} for m in METHODS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    jobs = []
    for case in CASES:
        n_states = len(states(case)[0][CASES[case]["species"][0]])
        for s in (0.05, 0.10):
            jobs.append((case, "states", n_states, s, args.reps))
            for n in (12, 48):
                jobs.append((case, "box", n, s, args.reps))
    started = time.perf_counter()
    outs = run_cells("case_adok_more", jobs, run_cell, args.workers)
    excluded = {case: states(case)[1] for case in CASES}
    write_result("case_adok_more", {
        "config": {"source": "de Carvalho Servia et al. (2024) Digital Discovery 3, 954-968, case studies 2 and 3",
                   "cases": {k: {kk: (list(vv) if isinstance(vv, (set, tuple)) else vv) for kk, vv in v.items()} for k, v in CASES.items()},
                   "reps": args.reps, "q": 0.1, "noise": "lognormal relative noise on the rate",
                   "states_dropped_zero_rate": excluded,
                   "reported_by_source": {
                       "N2O": "ADoK-S 2 iterations (6 experiments): 1.937 C^2/(1 + 4.803 C); ADoK-W 3 iterations (7 experiments): 1.584 C^2/(1 + 3.798 C)",
                       "isomerization": "ADoK-S 2 iterations (6 experiments): (8.666 C_A - 3.642 C_B)/(4.976 C_A + 2.525 C_B + 7.003); ADoK-W 2 iterations (6 experiments): (9.998 C_A - 4.496 C_B + 0.386)/(6.038 C_A + 2.137 C_B + 7.892)",
                       "note": "as reported in Table 1 of the source"}},
        "cells": [c for o in outs for c in o], "seconds": time.perf_counter() - started}, __file__)
    print(f"{len(jobs)} cells in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
