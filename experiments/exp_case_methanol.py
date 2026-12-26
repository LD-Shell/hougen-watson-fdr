"""Methanol synthesis on Cu/ZnO/Al2O3, simulated from the published model of
Vanden Bussche and Froment (1996): which species does the adsorption term contain?

Truth (Eq. [3] and Table 2 of the source, T = 503.15 K): the denominator
contains hydrogen (dissociatively, and through the H2O/H2 ratio term) and
water; carbon dioxide, carbon monoxide and methanol do not appear in it.
Candidates screened: H2 (square-root form), H2O, CO2, CO, MeOH.

Two designs:
  cofed     every partial pressure varied independently (products co-fed),
            Latin hypercube over the ranges below;
  coupled   methanol and water both made in the reactor: p_MeOH = u and
            p_H2O = u + w, where w is water from the reverse water-gas shift,
            so water and methanol rise together (correlation ~0.8).

Run counts include 276, the number of experiments of the source study.
A methanol term reported in the coupled design is the realistic false friend:
methanol appears to inhibit because it rises with water.

Usage: python experiments/exp_case_methanol.py [--reps N] [--workers W]
"""

from __future__ import annotations

from common import METHODS, cell_seed, run_all_methods, run_cells, score, summarise, write_result  # first: pins BLAS to one thread before numpy loads

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from hwscreen.designs import design_diagnostics, latin_hypercube
from hwscreen.models import VBF_SOURCE, vbf_constants, vbf_family, vbf_rate
from hwscreen.screen import discover_terms

T = 503.15
SPECIES = ("P_H2", "P_H2O", "P_CO2", "P_CO", "P_MeOH")
TRUTH = {"P_H2", "P_H2O"}
RANGES = {"P_H2": (20.0, 40.0), "P_CO2": (3.0, 8.0), "P_CO": (0.5, 10.0),
          "P_H2O": (0.02, 0.40), "P_MeOH": (0.02, 0.40)}
SIZES = [24, 48, 96, 192, 276]
SIGMAS = [0.05, 0.10]
FAMILY = vbf_family(T, candidates=SPECIES)


def make_design(name: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if name == "cofed":
        D = latin_hypercube(n, RANGES, rng)
    elif name == "coupled":
        base = latin_hypercube(n, {k: RANGES[k] for k in ("P_H2", "P_CO2", "P_CO")}, rng)
        u = rng.uniform(0.02, 0.30, n)          # methanol formed
        w = rng.uniform(0.0, 0.10, n)           # extra water from reverse water-gas shift
        D = base.assign(P_MeOH=u, P_H2O=u + w)
    else:
        raise ValueError(name)
    return D[list(SPECIES)]


def run_cell(args):
    design, n, sigma, reps = args
    seq = np.random.SeedSequence(cell_seed("methanol", design, n, sigma))
    records, corr = [], []
    for rep, child in enumerate(seq.spawn(reps)):
        rng = np.random.default_rng(child)
        D = make_design(design, n, rng)
        P = {c: D[c].to_numpy() for c in D.columns}
        r = vbf_rate(P, T) * np.exp(sigma * rng.standard_normal(n))
        corr.append(np.corrcoef(P["P_H2O"], P["P_MeOH"])[0, 1])
        sel = run_all_methods(P, r, FAMILY, q=0.1, seed=int(rng.integers(0, 2**31 - 1)))
        for method in METHODS:
            rec = score(sel[method], TRUTH, SPECIES)
            rec.update({"design": design, "n": n, "sigma": sigma, "rep": rep, "method": method,
                        "selected": "+".join(sel[method]), "methanol_reported": "P_MeOH" in sel[method]})
            records.append(rec)
    out = []
    for method in METHODS:
        recs = [x for x in records if x["method"] == method]
        s = summarise(recs)
        s["methanol_reported_rate"] = float(np.mean([x["methanol_reported"] for x in recs]))
        out.append({"design": design, "n": n, "sigma": sigma, "method": method, **s})
    return {"cells": out, "corr_H2O_MeOH_mean": float(np.mean(corr))}


def discovery_demo(seed: int = 7) -> dict:
    """276-run discovery demo: plain conditional gate vs beamfeat 0.9.0's input_test.

    In the co-fed design, plain discovery certifies expressions containing CO2 (a
    rider variable); beamfeat 0.9.0's input_test='equation' (and input_test=True)
    drops every expression containing CO2, leaving only H2 and H2O terms. In the
    coupled design (corr(H2O, MeOH) ~ 0.94), input_test's marginal-input null is
    violated by the correlation, so correlated riders can survive.
    """
    out = {}
    species = ["P_H2", "P_H2O", "P_CO2", "P_MeOH"]
    configs = [
        ("cofed", "conditional", "conditional", False, None),
        ("cofed", "conditional_input_test", "conditional", True, None),
        ("cofed", "conditional_equation_test", "conditional", "equation", "forward"),
        ("cofed", "marginal", "marginal", False, None),
        ("coupled", "coupled_conditional", "conditional", False, None),
        ("coupled", "coupled_input_test", "conditional", True, None),
        ("coupled", "coupled_equation_test", "conditional", "equation", "forward"),
    ]
    datasets = {}
    for des in ("cofed", "coupled"):
        rng = np.random.default_rng(seed)
        D = make_design(des, 276, rng)
        P = {c: D[c].to_numpy() for c in D.columns}
        r = vbf_rate(P, T) * np.exp(0.05 * rng.standard_normal(276))
        datasets[des] = (P, r)
    for des, key, gate, itest, pars in configs:
        P, r = datasets[des]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = discover_terms(P, r, FAMILY, gate=gate, q=0.1, species=species,
                                 max_features=8, random_state=seed, parsimony=pars,
                                 fitted_ops=(), input_test=itest)
        out[key] = {k: res[k] for k in ("certified", "printed", "equation", "fdr_controlled",
                                        "fdr_scope", "input_test", "input_report", "input_test_equation")}
        out[key]["report"] = [{k: row[k] for k in ("formula", "p_value", "q_value", "screened", "kept")}
                              for row in res["selection_report"] or []]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    jobs = [(d, n, s, args.reps) for d in ("cofed", "coupled") for n in SIZES for s in SIGMAS]
    started = time.perf_counter()
    outs = run_cells("case_methanol", jobs, run_cell, args.workers)
    cells = [c for o in outs for c in o["cells"]]
    corr = {f"{d}|{n}|{s}": o["corr_H2O_MeOH_mean"] for (d, n, s, _), o in zip(jobs, outs)}
    rng = np.random.default_rng(0)
    diag = {d: design_diagnostics(FAMILY.terms({c: v.to_numpy() for c, v in make_design(d, 2000, rng).items()}),
                                  list(SPECIES)) for d in ("cofed", "coupled")}
    write_result("case_methanol", {
        "config": {"source": VBF_SOURCE, "T_K": T, "constants_at_T": vbf_constants(T), "species": SPECIES,
                   "truth": sorted(TRUTH), "ranges_bar": RANGES, "sizes": SIZES, "sigmas": SIGMAS,
                   "reps": args.reps, "q": 0.1, "noise": "lognormal on the rate"},
        "design_diagnostics_n2000": diag, "corr_H2O_MeOH": corr, "cells": cells,
        "discovery_demo": discovery_demo(), "seconds": time.perf_counter() - started}, __file__)
    print(f"{len(jobs)} cells in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
