"""Check that single-start subset fits give the same selections as multi-start fits.

Runs both settings of run_all_methods on the same simulated datasets (the
calibration's designs at its largest noise level, where local minima would
matter most) and records any disagreement and the time saved.
"""

from __future__ import annotations

from common import METHODS, cell_seed, run_all_methods, write_result  # first: pins BLAS

import time

import numpy as np

from exp_calibration import A_TRUE, DESIGNS, FAMILY, RANGES, make_design
from hwscreen.simulate import simulate_rates, strength_to_K


def main():
    K = {s: strength_to_K(1.0, *RANGES[s]) for s in ("P_A", "P_B")}
    disagreements, n_checked = [], 0
    t_multi = t_single = 0.0
    for design in DESIGNS:
        for n in (12, 24, 96):
            seq = np.random.SeedSequence(cell_seed("nls_starts_check", design, n))
            for rep_idx, child in enumerate(seq.spawn(15), start=1):
                rng = np.random.default_rng(child)
                D = make_design(design, n, rng)
                P = {c: D[c].to_numpy() for c in D.columns}
                r = simulate_rates(D, FAMILY, A_TRUE, K, 0.20, rng)
                t0 = time.perf_counter(); a = run_all_methods(P, r, FAMILY, seed=1, subset_starts="multi")
                t1 = time.perf_counter(); b = run_all_methods(P, r, FAMILY, seed=1, subset_starts="linearised")
                t2 = time.perf_counter()
                t_multi += t1 - t0; t_single += t2 - t1
                n_checked += 1
                for m in METHODS:
                    if set(a[m]) != set(b[m]):
                        disagreements.append({"design": design, "n": n, "rep": rep_idx, "method": m,
                                              "multi": a[m], "single": b[m]})
    affected_datasets = len({(d["design"], d["n"], d["rep"]) for d in disagreements})
    out = write_result("nls_starts_check", {"datasets": n_checked, "sigma": 0.20,
                                            "datasets_with_disagreement": affected_datasets,
                                            "disagreements": disagreements,
                                            "seconds_multi": t_multi, "seconds_single": t_single}, __file__)
    print(n_checked, "datasets;", affected_datasets, "affected datasets;",
          len(disagreements), "method disagreements;", f"multi {t_multi:.1f}s single {t_single:.1f}s")


if __name__ == "__main__":
    main()
