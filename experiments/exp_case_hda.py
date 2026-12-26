"""The toluene hydrodealkylation case of ADoK, regenerated as rate data.

Source: de Carvalho Servia et al. (2024), Digital Discovery 3, 954-968, case
study 1 (toluene hydrodealkylation): r = k_A C_T C_H / (1 + K_B C_B + K_C C_T), with
k_A = 2 M^-1 h^-1, K_B = 9 M^-1, K_C = 5 M^-1, and five batch experiments
with initial concentrations (C_T, C_H, C_B, C_M) in M of
(1,8,2,3), (5,8,0,0.5), (5,3,0,0.5), (1,3,0,3), (1,8,2,0.5), sampled 30 times
on [0, 10] h.

ADoK observes concentrations; the screen needs rates. Two rate designs are
built from the published law, and both are new designs, not the published one:
  states   the 150 states the five published batch experiments pass through
           (ODE solution at the 30 sampling times), each observed as a rate with
           relative noise. Within a batch all four concentrations move by the
           same extent, so benzene and methane are coupled.
  box      steady-state runs with every concentration drawn independently
           (Latin hypercube) over the box spanned by the published initial
           conditions.
Candidates: T, H, B, M. Truth: B and T adsorb; H and M do not.

Usage: python experiments/exp_case_hda.py [--reps N] [--workers W]
"""

from __future__ import annotations

from common import METHODS, cell_seed, run_all_methods, run_cells, score, summarise, write_result  # first

import argparse
import time

import numpy as np
from scipy.integrate import solve_ivp

from hwscreen.designs import design_diagnostics, latin_hypercube
from hwscreen.families import eley_rideal

K_A, K_B, K_C = 2.0, 9.0, 5.0
ICS = [(1, 8, 2, 3), (5, 8, 0, 0.5), (5, 3, 0, 0.5), (1, 3, 0, 3), (1, 8, 2, 0.5)]
SPECIES = ("C_T", "C_H", "C_B", "C_M")
TRUTH = {"C_T", "C_B"}
FAMILY = eley_rideal("C_T", "C_H", SPECIES, name="single-site, numerator C_T C_H")
BOX = {"C_T": (1.0, 5.0), "C_H": (3.0, 8.0), "C_B": (0.0, 2.0), "C_M": (0.5, 3.0)}
SIGMAS = [0.05, 0.10, 0.20]
BOX_SIZES = [12, 24, 48, 150]


def true_rate(P):
    return K_A * P["C_T"] * P["C_H"] / (1.0 + K_B * P["C_B"] + K_C * P["C_T"])


def batch_states() -> dict:
    """Concentrations at the 30 published sampling times of the 5 published experiments."""
    t_eval = np.linspace(0.0, 10.0, 30)
    rows = []
    for ic in ICS:
        def rhs(t, c):
            r = K_A * c[0] * c[1] / (1.0 + K_B * c[2] + K_C * c[0])
            return [-r, -r, r, r]
        sol = solve_ivp(rhs, (0.0, 10.0), ic, t_eval=t_eval, rtol=1e-10, atol=1e-12, method="LSODA")
        rows.append(sol.y.T)
    states = np.vstack(rows)
    return {s: states[:, i] for i, s in enumerate(SPECIES)}


def run_cell(args):
    design, n, sigma, reps = args
    seq = np.random.SeedSequence(cell_seed("hda", design, n, sigma))
    base = batch_states() if design == "states" else None
    per_method = {m: [] for m in METHODS}
    for child in seq.spawn(reps):
        rng = np.random.default_rng(child)
        if design == "states":
            P = {k: v.copy() for k, v in base.items()}
        else:
            D = latin_hypercube(n, BOX, rng)
            P = {c: D[c].to_numpy() for c in D.columns}
        r = true_rate(P) * np.exp(sigma * rng.standard_normal(len(P["C_T"])))
        sel = run_all_methods(P, r, FAMILY, q=0.1, seed=int(rng.integers(0, 2**31 - 1)))
        for m in METHODS:
            rec = score(sel[m], TRUTH, SPECIES)
            rec["methane"] = "C_M" in sel[m]
            rec["hydrogen"] = "C_H" in sel[m]
            per_method[m].append(rec)
    out = []
    for m in METHODS:
        s = summarise(per_method[m])
        s["methane_reported_rate"] = float(np.mean([x["methane"] for x in per_method[m]]))
        s["hydrogen_reported_rate"] = float(np.mean([x["hydrogen"] for x in per_method[m]]))
        out.append({"design": design, "n": n, "sigma": sigma, "method": m, **s})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    jobs = [("states", 150, s, args.reps) for s in SIGMAS] + \
           [("box", n, s, args.reps) for n in BOX_SIZES for s in SIGMAS]
    started = time.perf_counter()
    outs = run_cells("case_hda", jobs, run_cell, args.workers)
    st = batch_states()
    rng = np.random.default_rng(0)
    Dbox = latin_hypercube(2000, BOX, rng)
    write_result("case_hda", {
        "config": {"source": "de Carvalho Servia et al. (2024) Digital Discovery 3, 954-968, eqn (12), case study 1",
                   "k_A": K_A, "K_B": K_B, "K_C": K_C, "initial_conditions_M": ICS, "sampling": "30 times on [0, 10] h",
                   "species": SPECIES, "truth": sorted(TRUTH), "box_M": BOX, "sigmas": SIGMAS,
                   "box_sizes": BOX_SIZES, "reps": args.reps, "q": 0.1, "noise": "lognormal relative noise on the rate",
                   "reported_by_source": {
                       "ADoK-S": "3 iterations (7 experiments): 1.669 C_T C_H/(1 + 7.347 C_B + 4.439 C_T)",
                       "ADoK-W": "1 iteration (5 experiments): 1.124 C_T C_H/(1 + 4.932 C_B + 2.928 C_T)",
                       "note": "as reported in Table 1 of the source; concentration data with Gaussian noise SD 0.2 M"}},
        "design_diagnostics": {
            "states": design_diagnostics(FAMILY.terms(st), list(SPECIES)),
            "box": design_diagnostics(FAMILY.terms({c: Dbox[c].to_numpy() for c in Dbox}), list(SPECIES))},
        "strengths": {"delta_B_states": K_B * float(np.ptp(st["C_B"])), "delta_T_states": K_C * float(np.ptp(st["C_T"])),
                      "delta_B_box": K_B * (BOX["C_B"][1] - BOX["C_B"][0]), "delta_T_box": K_C * (BOX["C_T"][1] - BOX["C_T"][0])},
        "cells": [c for o in outs for c in o], "seconds": time.perf_counter() - started}, __file__)
    print(f"{len(jobs)} cells in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
