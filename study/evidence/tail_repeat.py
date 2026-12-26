"""Independent repeats of the three global-null settings with highest observed FDR.

The 24-run data sets are the existing follow-up from null_repeat.py. The other
two settings tied for the largest empirical FDR of the upper-tail test and use
new draws. All settings are follow-ups to the 400-replicate grid.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import direction as dr
import numpy as np
import pandas as pd
import null_repeat as old
from check_calibration import wilson

REPS = 5000
CASES = (("ofat", 24), ("factorial", 96), ("coupled_0.8", 48))
FIELDS = ["design", "n", "rep", *dr.LABELS]


def inputs(design, n, rep):
    if (design, n) == CASES[0]:
        seed = old.cell_seed(old.SEED, rep)
    else:
        seed = old.cell_seed("HW-upper-maximum-repeat-1", design, n, rep)
    rng = np.random.default_rng(seed)
    table = old.make_design(design, n, rng)
    p = {s: table[s].to_numpy() for s in old.SPECIES}
    rate = old.simulate_rates(table, old.FAMILY, old.A_TRUE, {}, 0.05, rng)
    return old.FAMILY.terms(p), old.FAMILY.transform(p, rate), int(rng.integers(0, 2**31 - 1))


def job(args):
    design, n, start = args
    return [
        (design, n, i, *dr.compare(*inputs(design, n, i)))
        for i in range(start, min(start + 25, REPS))
    ]


def generate(workers):
    jobs = [(d, n, start) for d, n in CASES for start in range(0, REPS, 25)]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, part in enumerate(pool.map(job, jobs), 1):
            rows.extend(part)
            if i % 100 == 0:
                print("Null follow-up batches", i, len(jobs), flush=True)
    d = pd.DataFrame(rows, columns=FIELDS)
    dr.store(d, "tail_repeat_records.csv.gz")
    dr.store(summary(d), "tail_repeat.csv")


def summary(d):
    grid = pd.read_csv(dr.OUT / "direction_settings.csv")
    peaks = set()
    for col in ("two_FDP", "upper_FDP"):
        group = grid[grid[col] == grid[col].max()]
        assert group.scenario.eq("global_null").all() and group.sigma.eq(0.05).all()
        peaks.update(group[["design", "n"]].itertuples(name=None, index=False))
    assert peaks == set(CASES)
    assert len(d) == REPS * len(CASES)
    dr.validate_rows(d)
    rows = []
    for design, n in CASES:
        sub = d[(d.design == design) & (d.n == n)].sort_values("rep")
        assert sub.rep.tolist() == list(range(REPS))
        if design == "ofat":
            archived = pd.read_csv(old.OUT / "null_repeat.csv.gz").sort_values("rep")
            np.testing.assert_array_equal(archived.rep, sub.rep)
            np.testing.assert_array_equal(archived.BY, sub.two.ne(""))
            np.testing.assert_allclose(
                archived[["p_" + s for s in dr.NAMES]],
                sub[["two_" + s for s in dr.NAMES]] / (dr.B + 1),
                rtol=0,
                atol=1e-14,
            )
        for test in dr.TESTS:
            count = int(sub[test].ne("").sum())
            rows.append((design, n, 0.05, test, REPS, count, count / REPS, *wilson(count, REPS)))
    return pd.DataFrame(
        rows, columns=["design", "n", "sigma", "tail", "reps", "hits", "FDR", "low", "high"]
    )


def verify():
    d = pd.read_csv(dr.OUT / "tail_repeat_records.csv.gz", keep_default_na=False)
    s = summary(d)
    pd.testing.assert_frame_equal(s, pd.read_csv(dr.OUT / "tail_repeat.csv"), rtol=1e-12, atol=1e-12)
    print(
        "Verified all 5,000 archived two-sided null repeats and both adjustments in all three settings."
    )
    print(s.to_string(index=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use ordinary Python.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.generate:
        generate(args.workers)
    verify()
