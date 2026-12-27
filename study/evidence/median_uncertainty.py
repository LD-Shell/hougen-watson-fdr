"""Monte Carlo uncertainty for Figure 2 and paired differences in medians.

Resample complete matched campaigns and recompute each marginal median in
every draw. All rules and designs at a given strength share the same indices.
For weak inhibition, compare the effect of changing the design with that of
changing the rule. The two changes are made in both orders.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from check_calibration import wilson
from design import REPS

R = Path(__file__).resolve().parent / "results"
B = 20_000
SEED = 143031
ARMS = ("repeat", "coupled", "independent", "greedy_D")
RULES = ("FL_BY", "BIC", "AIC")
REPORTED = (*RULES, "full")
TARGETED = ("weighted_Ds", "weighted_Ds_170")
GROUPS = [(d, m) for d in (*ARMS, "fixed", *TARGETED) for m in REPORTED]


def bootstrap(x, seed):
    """Exactly resample the paired rows, reusing each column's sorted order.

    Count how often each row occurs, then locate the two middle order
    statistics. Search a central range first to minimize memory traffic.
    Fall back to a full median for any draw outside this range.
    """
    rng = np.random.default_rng(seed)
    n, num_cols = x.shape
    boot = np.empty((B, num_cols))
    order = np.argsort(x, axis=0).T.copy()
    target = ((n - 1) // 2, n // 2)
    half_width = max(1, int(4 * np.sqrt(n)))
    low = max(0, target[0] - half_width)
    high = min(n, target[1] + half_width + 1)
    for i in range(0, B, 100):
        size = min(B - i, 100)
        idx = rng.integers(0, n, size=(size, n))
        flat = (idx + n * np.arange(size)[:, None]).ravel()
        counts = np.bincount(flat, minlength=size * n).reshape(size, n).T.astype(np.int32, order="C")
        for j, rows in enumerate(order):
            before = np.sum(counts[rows[:low]], axis=0, dtype=np.int32)
            cum = np.cumsum(counts[rows[low:high]], axis=0, dtype=np.int32)
            cum += before
            lo = np.argmax(cum > target[0], axis=0) + low
            hi = np.argmax(cum > target[1], axis=0) + low
            values = (x[rows[lo], j] + x[rows[hi], j]) * 0.5
            outside = (before > target[0]) | (cum[-1] <= target[1])
            if outside.any():
                values[outside] = np.median(x[idx[outside], j], axis=-1)
            boot[i : i + size, j] = values
    return boot


def contrasts(point, boot):
    rows = []

    def record(label, m, bs):
        lo, hi = np.quantile(bs, [0.025, 0.975])
        rows.append(
            {
                "metric": label,
                "estimate": m,
                "se": bs.std(ddof=1),
                "percentile_low": lo,
                "percentile_high": hi,
                "matched_campaigns": REPS,
                "draws": B,
                "seed": SEED,
            }
        )

    at = {g: (point[i], boot[:, i]) for i, g in enumerate(GROUPS)}

    def less(x, y):
        return x[0] - y[0], x[1] - y[1]

    def gain(first, second):
        return less(at[first], at[second])

    for arm, rule in GROUPS:
        record(f"{arm}__{rule}", *at[arm, rule])
    pairs = [(("coupled", r), (arm, r)) for arm in ("independent", "greedy_D") for r in RULES]
    pairs += [((arm, "FL_BY"), (arm, r)) for arm in ARMS[1:] for r in ("BIC", "AIC")]
    pairs += [(("coupled", r), ("fixed", r)) for r in REPORTED]
    pairs += [(("fixed", r), ("greedy_D", r)) for r in REPORTED]
    pairs += [((arm, "FL_BY"), (arm, "full")) for arm in (*ARMS, "fixed", *TARGETED)]
    pairs += [(("greedy_D", r), ("weighted_Ds", r)) for r in REPORTED]
    pairs += [(("fixed", r), ("weighted_Ds_170", r)) for r in REPORTED]
    pairs += [((arm, "FL_BY"), (arm, r)) for arm in TARGETED for r in ("BIC", "AIC")]
    for x, y in pairs:
        record("__".join(x) + " minus " + "__".join(y), *gain(x, y))
    # Change the design and then the rule, or the rule and then the design.
    start, both = ("coupled", "FL_BY"), ("independent", "BIC")
    design, rule = ("independent", "FL_BY"), ("coupled", "BIC")
    record(
        "design gain minus rule gain, design first", *less(gain(start, design), gain(design, both))
    )
    record("design gain minus rule gain, rule first", *less(gain(rule, both), gain(start, rule)))
    return pd.DataFrame(rows)


def strength(job):
    """Intervals for every combination of design and fitting method at one strength."""
    delta, seed, x, y = job
    assert x.shape == y.shape == (REPS, len(GROUPS)) and np.isfinite(x).all()
    assert np.isin(y, [0, 1]).all()
    p = np.median(x, axis=0)
    b = bootstrap(x, seed)
    lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
    estimates = []
    for i, (arm, method) in enumerate(GROUPS):
        hits = int(y[:, i].sum())
        if method == "full":
            # There is no selection step when the full model is fitted.
            hits = prop = lower = upper = np.nan
        else:
            prop = hits / len(x)
            lower, upper = wilson(hits, len(x))
            lower, upper = max(0.0, lower), min(1.0, upper)
        estimates.append(
            {
                "delta_C": delta,
                "sigma": 0.10,
                "design": arm,
                "method": method,
                "n": len(x),
                "hits": hits,
                "selected_C": prop,
                "selection_low": lower,
                "selection_high": upper,
                "median_pct80": p[i],
                "median_low": lo[i],
                "median_high": hi[i],
                "draws": B,
                "seed": seed,
            }
        )
    return estimates, contrasts(p, b) if delta == 0.25 else None


def targeted_records():
    """Records of targeted.py for the three dual-site cases at a standard deviation of 0.10."""
    d = pd.read_csv(
        R / "targeted_records.csv.gz",
        usecols=["case", "rep", "design", "method", "ratio80", "selected_C"],
    )
    strengths = {f"dual_site_{v:g}_0.1": v for v in (0.0, 0.25, 1.0)}
    d = d[d.case.isin(strengths) & d.design.isin(TARGETED)]
    return d.assign(delta_C=d.case.map(strengths), sigma=0.1).drop(columns="case")


def main(workers=3):
    cols = ["delta_C", "sigma", "rep", "method", "ratio80", "selected_C"]
    d = pd.read_csv(R / "design_records.csv.gz", usecols=cols + ["design"])
    fixed = pd.read_csv(R / "pressure_records.csv.gz", usecols=cols).assign(design="fixed")
    d = pd.concat([d, fixed, targeted_records()], ignore_index=True)
    d = d[(d.sigma == 0.1) & d.method.isin(REPORTED)].copy()
    d["err"] = np.abs(d.ratio80 - 1) * 100
    jobs = []
    for delta, seed in [(0.0, SEED + 1), (0.25, SEED), (1.0, SEED + 2)]:
        sub = d[d.delta_C == delta]
        wide = sub.pivot(index="rep", columns=["design", "method"], values=["err", "selected_C"])
        assert wide.index.tolist() == list(range(REPS))
        jobs.append(
            (
                delta,
                seed,
                wide["err"][GROUPS].to_numpy(float),
                wide["selected_C"][GROUPS].to_numpy(float),
            )
        )
    estimates = []
    with ProcessPoolExecutor(max_workers=min(workers, 3)) as pool:
        for rows, pairs in pool.map(strength, jobs):
            estimates.extend(rows)
            if pairs is not None:
                pairs.to_csv(R / "median_uncertainty.csv", index=False)
                print(pairs.iloc[:, :5].round(4).to_string(index=False))
    df = pd.DataFrame(estimates)
    df["hits"] = df.hits.astype("Int64")
    df.to_csv(R / "design_figure_intervals.csv", index=False)
    print(
        "Figure 2 intervals for", len(estimates), "matched design, rule and strength combinations."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
