"""Does power depend on strength, runs and noise only through delta sqrt(n) / sigma?

Reads results/design_atlas.json (randomised design) and, for each gate, fits a
logistic curve of power against log(delta sqrt(n) / sigma) by least squares.
Reports the value at which the fitted power is 0.8, the residual standard
deviation of the fit (small = the cells collapse onto one curve), and the
smallest value above which every cell reached 0.8. Writes
results/atlas_collapse.json.

Usage: python experiments/post_atlas_collapse.py
"""

from __future__ import annotations

from common import RESULTS, write_result  # first: pins BLAS to one thread before numpy loads

import json

import numpy as np
from scipy.optimize import curve_fit


def logistic(x, a, b):
    return 1.0 / (1.0 + np.exp(-(x - a) / b))


def main():
    d = json.loads((RESULTS / "design_atlas.json").read_text())
    out = {}
    for gate in ("conditional", "marginal"):
        pts = sorted((c["delta"] * np.sqrt(c["n"]) / c["sigma"], c["power"][gate])
                     for c in d["cells"] if c["design"] == "randomized")
        z = np.array([p[0] for p in pts]); pw = np.array([p[1] for p in pts])
        (a, b), _ = curve_fit(logistic, np.log(z), pw, p0=[np.log(10.0), 0.3])
        out[gate] = {"z80_fit": float(np.exp(a + b * np.log(4.0))),
                     "residual_sd": float(np.std(pw - logistic(np.log(z), a, b))),
                     "z_all_cells_reach_80": float(min(zz for zz in z if np.all(pw[z >= zz] >= 0.8))),
                     "min_z_reaching_80": float(z[pw >= 0.8].min()), "max_z_below_80": float(z[pw < 0.8].max()),
                     "n_cells": int(len(z)), "logistic_a": float(a), "logistic_b": float(b)}
    write_result("atlas_collapse", {"source": "results/design_atlas.json", "design": "randomized",
                                    "statistic": "delta * sqrt(n) / sigma", "family": d["config"]["family"],
                                    "gates": out}, __file__)
    for g, v in out.items():
        print(g, {k: round(x, 3) if isinstance(x, float) else x for k, x in v.items()})


if __name__ == "__main__":
    main()
