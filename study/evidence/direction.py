"""Compare upper-tail and two-sided HC3 tests on the original calibration runs.

Run with --generate to create the records. The default checks the saved records.
The study uses archived seeds. The two adjustments are separate, with no union
of rejections. See SENSITIVITY.md for the questions and the study design.
"""

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
import robust_t as rt
from beamfeat.selection import _hc3_weights, _orthonormal_basis, _residual, _standardise
from scipy.stats import false_discovery_control

OUT = Path(__file__).resolve().parent / "results" / "sensitivity"
B = 2000
NAMES = "ABCD"
TESTS = ("two", "upper")
RAW = [t + "_" + a for t in TESTS for a in NAMES]
LABELS = ["two", "upper", "negative", "aliased", *RAW]
KEYS = rt.KEYS
TRUTH = {k: "".join(s[-1] for s in v) for k, v in rt.SCENARIOS.items()}
assert TRUTH == {"main": "AB", "global_null": "", "product_inhibition": "ABC"}


def signed(rows, Q, u, w):
    """Signed HC3 statistic of the coefficient after partial regression."""
    rows = _residual(Q, rows)
    numerator = rows @ u
    residual = rows - numerator[:, None] * u
    scale = np.sqrt((residual * residual) @ w)
    values = np.sign(numerator)
    values[values != 0] *= np.inf
    return np.divide(numerator, scale, out=values, where=scale > 0.0)


def letters(keep):
    return "".join(NAMES[j] for j in np.flatnonzero(keep))


def compare(g, y, seed):
    """Calculate both p-value numerators on exactly the same permutations."""
    n, m = g.shape
    assert m == 4 and n >= 7 and np.isfinite(y).all()
    x = _standardise(g)
    norm_y = np.linalg.norm(y - y.mean())
    rng = np.random.default_rng(seed)
    order = rng.permuted(np.tile(np.arange(n), (B, 1)), axis=1)
    above = np.full((2, m), B + 1, dtype=int)
    negative = np.zeros(m, dtype=bool)
    aliased = np.zeros(m, dtype=bool)
    for j in range(m):
        Q = _orthonormal_basis(np.column_stack((np.ones(n), np.delete(x, j, axis=1))))
        v = _residual(Q, x[:, j])
        e = _residual(Q, y)
        norm = np.linalg.norm(v)
        if (
            norm <= 1e-10 * np.linalg.norm(x[:, j])
            or np.linalg.norm(e) <= 1e-10 * norm_y
            or Q.shape[1] + 1 >= n
        ):
            aliased[j] = True
            continue
        u = v / norm
        w = _hc3_weights(Q, u)
        t = signed(e[None, :], Q, u, w)[0]
        negative[j] = t < 0
        # Count numerical ties conservatively on either side of zero.
        cut_two = abs(t) * (1.0 - 1e-12)
        cut_upper = t * (1.0 - 1e-12 if t >= 0 else 1.0 + 1e-12)
        counts = np.ones(2, dtype=int)
        for i in range(0, B, 512):
            star = signed(e[order[i : i + 512]], Q, u, w)
            counts[0] += np.count_nonzero(abs(star) >= cut_two)
            counts[1] += np.count_nonzero(star >= cut_upper)
        above[:, j] = counts
    sets = ["".join(NAMES[j] for j in rt.by_select(row / (B + 1), 0.1)) for row in above]
    return (*sets, letters(negative), letters(aliased), *above.ravel())


def inputs(key):
    scenario, design, n, sigma = key
    k = {s: rt.strength_to_K(a, *rt.RANGES[s]) for s, a in rt.SCENARIOS[scenario].items()}
    seq = np.random.SeedSequence(rt.cell_seed("calibration", *key))
    for child in seq.spawn(rt.REPS):
        rng = np.random.default_rng(child)
        table = rt.make_design(design, n, rng)
        r = rt.simulate_rates(table, rt.FAMILY, rt.A_TRUE, k, sigma, rng)
        p = {s: table[s].to_numpy() for s in table.columns}
        yield rt.FAMILY.terms(p), rt.FAMILY.transform(p, r), int(rng.integers(0, 2**31 - 1))


def job(key):
    return [(*key, i, *compare(g, y, seed)) for i, (g, y, seed) in enumerate(inputs(key))]


def original():
    saved = {}
    with gzip.open(rt.BASE / "results/calibration_records.jsonl.gz", "rt") as f:
        for line in f:
            if '"FDR conditional (BY)"' not in line:
                continue
            row = json.loads(line)
            key = tuple(row[k] for k in [*KEYS, "rep"])
            assert key not in saved
            saved[key] = "".join(t[-1] for t in row["selected"].split("+") if t)
    assert len(saved) == len(rt.SETTINGS) * rt.REPS == 128000
    return saved


def validate_rows(frame):
    """Check both BY adjustments from raw counts with a separate implementation."""
    assert frame[RAW].ge(1).all().all() and frame[RAW].le(B + 1).all().all()
    for tail in TESTS:
        nums = frame[[tail + "_" + j for j in NAMES]].to_numpy()
        chosen = false_discovery_control(nums / (B + 1), axis=1, method="by") <= 0.1
        assert frame[tail].tolist() == [letters(a) for a in chosen]
    for j in NAMES:
        skip = frame.aliased.str.contains(j)
        assert frame.loc[skip, ["two_" + j, "upper_" + j]].eq(B + 1).all().all()
        pos = ~frame.negative.str.contains(j)
        assert (frame.loc[pos, "upper_" + j] <= frame.loc[pos, "two_" + j]).all()


def metrics(df, tail, truth):
    valid = np.array([[j in s for j in NAMES] for s in truth], dtype=bool)
    chosen = np.array([[j in s for j in NAMES] for s in df[tail]], dtype=bool)
    wrong = chosen & ~valid
    negative = np.array([[j in s for j in NAMES] for s in df.negative], dtype=bool)
    return pd.DataFrame(
        {
            "FDP": wrong.sum(axis=1) / np.maximum(chosen.sum(axis=1), 1),
            "power": np.where(
                valid.any(axis=1),
                (valid & chosen).sum(axis=1) / np.maximum(1, valid.sum(axis=1)),
                np.nan,
            ),
            "C": chosen[:, 2].astype(float),
            "any_false": wrong.any(axis=1).astype(float),
            "any_negative": (negative & chosen).any(axis=1).astype(float),
            "exact": (valid == chosen).all(axis=1).astype(float),
        },
        index=df.index,
    )


def summary(d):
    assert d.shape[0] == 128000 and not d.duplicated(KEYS + ["rep"]).any()
    saved = original()
    assert d.two.tolist() == [saved[k] for k in d[KEYS + ["rep"]].itertuples(index=False, name=None)]
    validate_rows(d)
    parts = []
    for tail in TESTS:
        part = metrics(d, tail, d.scenario.map(TRUTH))
        parts.append(part.add_prefix(tail + "_"))
    changes = (part - parts[0].rename(columns=lambda k: k.removeprefix("two_"))).add_prefix("diff_")
    x = pd.concat([d[KEYS], *parts, changes], axis=1)
    grouped = x.groupby(KEYS, sort=False)
    assert len(grouped) == 320 and grouped.size().eq(400).all()
    return grouped.mean().join(grouped.sem().add_suffix("_se")).reset_index()


def store(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / name
    tmp = target.with_suffix(".tmp")
    if name.endswith(".gz"):
        with (
            tmp.open("wb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as stream,
        ):
            df.to_csv(stream, index=False, lineterminator="\n")
    else:
        df.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(target)


def generate(workers):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(job, rt.SETTINGS), 1):
            rows.extend(batch)
            if i % 10 == 0:
                print(f"Directional comparison: {i}/320 settings", flush=True)
    df = pd.DataFrame(rows, columns=[*KEYS, "rep", *LABELS])
    store(df, "direction_records.csv.gz")
    store(summary(df), "direction_settings.csv")


def verify():
    d = pd.read_csv(OUT / "direction_records.csv.gz", keep_default_na=False)
    results = summary(d)
    pd.testing.assert_frame_equal(
        results, pd.read_csv(OUT / "direction_settings.csv"), atol=1e-12, rtol=1e-12
    )
    print("All 128,000 two-sided selections match the original study. Both BY adjustments agree.")
    print(results.groupby("scenario")[["two_FDP", "upper_FDP"]].max())
    print("Settings with upper-tail FDR above 0.10", int((results.upper_FDP > 0.1 + 1e-12).sum()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require ordinary Python.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--generate", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    if args.generate:
        generate(args.workers)
    verify()
