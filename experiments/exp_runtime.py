"""Wall-clock cost of the one-call screen, on the textbook data and on simulated campaigns.

The machine's load average is recorded with the timings: on a shared machine
the absolute numbers are upper bounds on what an idle one would show.

Usage: python experiments/exp_runtime.py
"""

from __future__ import annotations

from common import write_result  # first: pins BLAS to one thread before numpy loads

import os
import time
import warnings

import numpy as np

from exp_calibration import FAMILY, RANGES
from hwscreen.designs import latin_hypercube
from hwscreen.families import eley_rideal, single_site
from hwscreen.io import load_dataset
from hwscreen.screen import screen_rate_forms
from hwscreen.simulate import simulate_rates, strength_to_K


def timed(fn, repeats=3):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return {"median_s": float(np.median(times)), "min_s": float(np.min(times)), "repeats": repeats}


def main():
    load_before = os.getloadavg()
    out = {}
    table, _ = load_dataset("fogler_p10_16b")
    P = {"P_M": table["P_M"].to_numpy(float), "P_H2": table["P_H2"].to_numpy(float)}
    r = table["rate"].to_numpy(float)
    from exp_case_fogler import FAMILIES as FOGLER
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["fogler_3_families_no_verdict"] = timed(lambda: screen_rate_forms(P, r, FOGLER, verdict=False))
        out["fogler_3_families_verdict_100"] = timed(lambda: screen_rate_forms(P, r, FOGLER, verdict=True, verdict_reps=100), 1)
        species = list(RANGES)
        fams = [FAMILY, single_site("P_A", species, name="single-site"), eley_rideal("P_A", "P_B", species, name="ER")]
        K = {s: strength_to_K(1.0, *RANGES[s]) for s in ("P_A", "P_B")}
        for n in (48, 96, 276):
            rng = np.random.default_rng(n)
            D = latin_hypercube(n, RANGES, rng)
            rr = simulate_rates(D, FAMILY, 1.0, K, 0.05, rng)
            out[f"simulated_{n}_runs_3_families_no_verdict"] = timed(lambda: screen_rate_forms(D, rr, fams, verdict=False))
    write_result("runtime", {"timings": out, "loadavg_before": load_before, "loadavg_after": os.getloadavg(),
                             "cpu_count": os.cpu_count()}, __file__)
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
