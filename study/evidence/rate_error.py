"""Paired 24-run checks of tail choice and an absolute rate error component.

The original data, multiplicative errors and permutations are regenerated from
their seeds. The additive component is independent of the original draws and
shared across the two stress levels and matched follow-up designs. An invalid
rate invalidates the entire set for that analysis. See SENSITIVITY.md.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import design as ds
import direction as test
import numpy as np
import pandas as pd
import pressure_check
import scenarios

CASES = {
    "weak_correlated": ("dual", 0.25, "coupled"),
    "weak_sequential": ("dual", 0.25, "greedy_D"),
    "weak_fixed": ("dual", 0.25, "fixed"),
    "single_sequential": ("single_site_0.25", 0.25, "greedy_D"),
    "absent_sequential": ("dual", 0.0, "greedy_D"),
    "null_sequential": ("no_adsorption", 0.0, "greedy_D"),
}
TRUTH = {
    k: ("" if sc == "no_adsorption" else "ABC" if d > 0 else "AB") for k, (sc, d, _) in CASES.items()
}
FLOORS = (0.0, 0.01, 0.05)
REPS = ds.REPS
BASE = ds.OUT
FIELDS = ["case", "rep", "floor", "nonpositive", *test.LABELS, "ratio_two", "ratio_upper"]


def setup(case, rep):
    """Regenerate one campaign, with the original permutation seed."""
    sc, delta, arm = CASES[case]
    if sc == "dual":
        seed = ds.cell_seed(ds.SEEDLABEL, delta, 0.10, rep)
        family = ds.FAMILY
        strength = (1, 1, delta, 0)
    else:
        seed = ds.cell_seed(scenarios.SEEDLABEL, sc, rep)
        family, _, strength = scenarios.CASES[sc]
    rng = np.random.default_rng(seed)
    arms = ds.allocate(rng)
    if arm == "fixed":
        extra = np.random.default_rng(ds.cell_seed("fixed-pressure-order", delta, 0.10, rep))
        x = np.vstack((arms["coupled"][:12], extra.permutation(pressure_check.VERTICES)))
        np.testing.assert_allclose(x[12:].sum(axis=1), 1.70, rtol=0, atol=1e-12)
    else:
        x = arms[arm]
    k = {s: a / 0.9 for s, a in zip(ds.SPECIES, strength) if a > 0}
    p = ds.mapping(x)
    rate = family.rate(p, ds.A_TRUE, k) * np.exp(0.10 * rng.standard_normal(24))
    shuffle = int(rng.integers(0, 2**31 - 1))
    ref = ds.mapping(ds.targets())
    targets = family.rate(ref, ds.A_TRUE, k)
    add = np.random.default_rng(ds.cell_seed("HW-mixed-noise-1", sc, delta, rep))
    deviation = targets[0] * add.standard_normal(24)
    return family, p, rate, deviation, shuffle, ref, targets[1]


def experiment(case, rep):
    family, p, rate, deviation, shuffle, ref, true80 = setup(case, rep)
    g = family.terms(p)
    rows = []
    for fraction in FLOORS:
        rates = rate + fraction * deviation
        bad = int(np.sum(rates <= 0))
        two = upper = np.nan
        if bad:
            assert fraction > 0
            ans = ("-",) * 4 + (-1,) * 8
        else:
            ans = test.compare(g, family.transform(p, rates), shuffle)
            # The additional mass fits address the cost of using two tails in the
            # original study. The measurement error check concerns selection only.
            if fraction == 0:
                pred = {}
                for terms in dict.fromkeys(ans[:2]):
                    species = tuple(s for s in ds.SPECIES if s[-1] in terms)
                    fit = ds.fit_hw(p, rates, family, species)
                    assert fit.converged
                    pred[terms] = true80 / fit.predict(family, ref)[1]
                two, upper = pred[ans[0]], pred[ans[1]]
        rows.append((case, rep, fraction, bad, *ans, two, upper))
    return rows


def batch(args):
    case, start, end = args
    return [r for rep in range(start, end) for r in experiment(case, rep)]


def baseline():
    """Read the repeated-measurement, constant-pressure and new-case records."""
    keep = []
    for name in ("design", "scenario", "pressure"):
        for a in pd.read_csv(
            BASE / (name + "_records.csv.gz"),
            chunksize=90000,
            keep_default_na=False,
            usecols=lambda c: (
                c in {"case", "rep", "terms", "ratio80", "method", "sigma", "design", "delta_C"}
            ),
        ):
            a = a.loc[a.method == "FL_BY"].copy()
            for key, (sc, d, arm) in CASES.items():
                if name == "pressure" and arm == "fixed":
                    b = a.loc[a.delta_C == d]
                elif name == "design" and sc == "dual" and arm != "fixed":
                    b = a.loc[(a.sigma == 0.1) & (a.delta_C == d) & (a.design == arm)]
                elif name == "scenario" and sc != "dual":
                    b = a.loc[(a.case == sc) & (a.design == arm)]
                else:
                    continue
                keep.append(b[["rep", "terms", "ratio80"]].assign(case=key))
    original = pd.concat(keep, ignore_index=True).set_index(["case", "rep"])
    assert len(original) == REPS * len(CASES) and original.index.is_unique
    return original


def by_rep(d, case, level):
    z = d.loc[(d.case == case) & (d.floor == level)].set_index("rep").sort_index()
    assert z.index.tolist() == list(range(REPS))
    return z


def evaluate(df, case, tail):
    return test.metrics(df, tail, [TRUTH[case]] * len(df))


def contrast(a, b):
    """Mean of a minus b for matched replicates, and Monte Carlo SE."""
    assert a.index.equals(b.index)
    delta = a - b
    return {f"diff_{k}": v for k, v in delta.mean().items()} | {
        f"se_{k}": v for k, v in delta.sem().items()
    }


def summarize(d):
    assert len(d) == REPS * len(CASES) * len(FLOORS)
    assert d.nonpositive.between(0, 24).all()
    unusable = d.nonpositive > 0
    assert d.loc[unusable, test.RAW].eq(-1).all().all()
    assert d.loc[unusable, test.LABELS[:4]].eq("-").all().all()
    test.validate_rows(d.loc[~unusable])
    base = baseline()
    tails, mixed = [], []
    for case in CASES:
        zero = by_rep(d, case, 0.0)
        assert zero.nonpositive.eq(0).all()
        original = base.loc[case].sort_index()
        assert original.terms.tolist() == zero.two.tolist(), case
        np.testing.assert_allclose(zero.ratio_two, original.ratio80, rtol=1e-9, atol=1e-10)
        assert np.isfinite(zero[["ratio_two", "ratio_upper"]]).all().all()
        a, b = [evaluate(zero, case, m) for m in test.TESTS]
        result = {"case": case, "n": len(zero), "disagreement": int((zero.two != zero.upper).sum())}
        for tail, frame in zip(test.TESTS, (a, b)):
            result.update(frame.mean().add_prefix(tail + "_"))
            result[tail + "_median80"] = float(np.median(100 * abs(zero["ratio_" + tail] - 1)))
        result.update(contrast(b, a))
        tails.append(result)
        for level in FLOORS[1:]:
            trial = by_rep(d, case, level)
            assert trial[["ratio_two", "ratio_upper"]].isna().all().all()
            valid = trial.nonpositive == 0
            paired = a.loc[valid]
            current = evaluate(trial.loc[valid], case, "two")
            info = {
                "case": case,
                "floor": level,
                "attempts": len(trial),
                "valid": int(valid.sum()),
                "invalid": int((~valid).sum()),
                "nonpositive": int(trial.nonpositive.sum()),
            }
            info.update(current.mean().add_prefix("mixed_"))
            info.update(paired.mean().add_prefix("base_"))
            info.update(contrast(current, paired))
            mixed.append(info)
    return pd.DataFrame(tails), pd.DataFrame(mixed)


def generate(workers):
    jobs = [(case, i, min(REPS, i + 25)) for case in CASES for i in range(0, REPS, 25)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for i, part in enumerate(pool.map(batch, jobs), 1):
            rows.extend(part)
            if i % 100 == 0:
                print(f"Matched 24-run batches {i}/{len(jobs)}", flush=True)
    d = pd.DataFrame(rows, columns=FIELDS)
    test.store(d, "rate_error_records.csv.gz")
    for t, name in zip(summarize(d), ("tail_design.csv", "rate_error_summary.csv")):
        test.store(t, name)


def saved():
    return pd.read_csv(
        test.OUT / "rate_error_records.csv.gz",
        keep_default_na=False,
        na_values={"ratio_two": [""], "ratio_upper": [""]},
    )


def verify():
    d = saved()
    tail, noise = summarize(d)
    for t, name in zip((tail, noise), ("tail_design.csv", "rate_error_summary.csv")):
        pd.testing.assert_frame_equal(t, pd.read_csv(test.OUT / name), rtol=1e-12, atol=1e-12)
    print("Matched 60,000 multiplicative baselines with all archived selections and mass ratios.")
    print(
        tail[
            ["case", "two_C", "upper_C", "two_FDP", "upper_FDP", "two_median80", "upper_median80"]
        ].to_string(index=False)
    )
    print(
        noise[["case", "floor", "valid", "base_C", "mixed_C", "base_FDP", "mixed_FDP"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require ordinary Python.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.generate:
        generate(args.workers)
    verify()
