"""Optional independent check of fitted reactor sizes and information criteria.

Use the study seeds, simulated errors and pressure allocations. Recompute each fit
in different coordinates with a batched Newton iteration. This script reads
the archived records but never calls fit_hw or any term selection routine.

The driving force and the true pre-exponential factor cancel. If H is the
true denominator and b=(a_true/a_fit)**(1/m) (1,K_fit), then the log-rate
residual divided by m is log(Z b) - (log H - error/m), Z=[1,pressures].
Consequently (Z_out b / H_out)**m is the fitted-to-true mass ratio. Each
face b_j=0 gives a smaller subset. A zero intercept corresponds to a limiting
fit as the scale tends to infinity, not to a finite kinetic constant.
"""

import argparse
import itertools
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import design
import numpy as np
import pandas as pd
import pressure_check
import scenarios

R = design.OUT
TERMS = ["".join(c) for n in range(5) for c in itertools.combinations("ABCD", n)]
COLUMNS = [[0] + [1 + "ABCD".index(c) for c in t] for t in TERMS]
OUTLET = np.array([[1.0, 0.425, 0.425, 0.425, 0.425], [1.0, 0.2, 0.2, 0.8, 0.5]])
# Total pressure 1.7 bar, mole ratios (2-2x, 2-2x, 2x, 1).
METHODS = ["FL_BY", "AIC", "BIC", "marginal_BY", "HC3_t_BY", "full", "known"]


def product(x, b):
    return np.einsum("nij,nj->ni", x, b)


def stationary(x, y):
    """Unrestricted stationary point for one face and a batch of data sets."""
    xt = x.swapaxes(1, 2)
    b = np.linalg.solve(xt @ x, (xt @ np.exp(y)[..., None]))[..., 0]
    for _ in range(12):
        u = product(x, b)
        assert (u > 0).all()
        r = np.log(u) - y
        gradient = product(xt, r / u)
        if np.max(abs(gradient)) < 2e-10:
            break
        hessian = (xt * ((1 - r) / u**2)[:, None, :]) @ x
        change = np.linalg.solve(hessian, gradient[..., None])[..., 0]
        # Limit the change to keep all predicted denominators positive.
        step = np.maximum(1.0, (product(x, change) / u).max(axis=1) / 0.70)
        b -= change / step[:, None]
    else:
        raise ArithmeticError("Stationary point did not converge")
    return b, np.sum(r * r, axis=1)


def estimate(z, y, m, truth):
    """Obtain a constrained fit on each subset by comparing its possible faces."""
    rows, n, _ = z.shape
    fits = np.zeros((rows, 16, 5))
    rss = np.full((rows, 16), np.inf)
    for i, cols in enumerate(COLUMNS):
        b, squared = stationary(z[:, :, cols], y)
        feasible = (b > 0).all(axis=1)
        rss[feasible, i] = squared[feasible]
        fits[:, i, cols] = b
        # If the unrestricted intercept is negative, check the limiting face.
        edge = np.flatnonzero(b[:, 0] <= 0)
        if len(edge):
            coeff, sq = stationary(z[edge][:, :, cols[1:]], y[edge])
            feasible = np.min(coeff, axis=1) > 0
            take = edge[feasible]
            rss[take, i] = sq[feasible]
            fits[take, i, 0] = 0.0
            fits[take[:, None], i, cols[1:]] = coeff[feasible]
        for j in range(i):
            if len(COLUMNS[j]) + 1 == len(cols) and set(COLUMNS[j]).issubset(cols):
                take = rss[:, j] < rss[:, i]
                rss[take, i] = rss[take, j]
                fits[take, i] = fits[take, j]
    # Verify the first-order conditions for all constrained solutions.
    u = z @ fits.swapaxes(1, 2)
    grad = ((np.log(u) - y[..., None]) / u).swapaxes(1, 2) @ z
    needed = np.array([[j in cols for j in range(5)] for cols in COLUMNS])
    invalid = ((grad < -1.0e-7) & needed[None, :, :]) | ((fits > 0) & (abs(grad) > 1.0e-7))
    if np.any(invalid):
        i, j, k = np.argwhere(invalid)[0]
        raise ValueError(
            f"{invalid.sum()} KKT violations; first {i} {j} {k} {grad[i, j, k]:.6g}, b={fits[i, j]}"
        )
    penalty = np.array([len(t) + 2 for t in TERMS])
    # A subset on a lower-dimensional face is dominated by that smaller model.
    # The enumerated order resolves exact ties in favor of the smaller subset.
    dev = n * np.log(m * m * rss / n)
    chosen = np.stack([np.argmin(dev + a * penalty, axis=1) for a in (2, np.log(n))], axis=1)
    ratios = (fits @ OUTLET.T / (OUTLET @ truth)) ** m
    return chosen, ratios, fits[:, :, 0] == 0


def samples(case, sigma, reps, pressure=False):
    if isinstance(case, float):
        m, rho, strength = 2, 0.95, (1.0, 1.0, case, 0.0)
    else:
        family, rho, strength = scenarios.CASES[case]
        m = family.exponent
    data, noise = [], []
    for rep in reps:
        if isinstance(case, float):
            seed = design.cell_seed(design.SEEDLABEL, case, sigma, rep)
        else:
            seed = design.cell_seed(scenarios.SEEDLABEL, case, rep)
        rng = np.random.default_rng(seed)
        arms = design.allocate(rng, rho)
        noise.append(sigma * rng.standard_normal(24))
        if pressure:
            k = design.cell_seed("fixed-pressure-order", case, sigma, rep)
            later = np.random.default_rng(k).permutation(pressure_check.VERTICES)
            data.append([np.vstack((arms["coupled"][:12], later))])
        else:
            data.append([arms[a] for a in design.ARMS])
    data = np.array(data).reshape(-1, 24, 4)
    z = np.concatenate((np.ones((*data.shape[:2], 1)), data), axis=2)
    truth = np.r_[1.0, np.array(strength) / 0.9]
    y = np.log(z @ truth) - np.repeat(noise, 1 if pressure else 4, axis=0) / m
    return estimate(z, y, m, truth)


def records(name, pairs):
    extra = ["case"] if name == "scenario" else ["delta_C", "sigma"]
    keep = ["rep", "method", "terms", "ratio50", "ratio80"] + extra
    if name != "pressure":
        keep.append("design")
    items = pd.read_csv(
        R / (name + "_records.csv.gz"), usecols=keep, chunksize=80000, keep_default_na=False
    )
    return pd.concat([t.loc[t.rep < pairs] for t in items], ignore_index=True)


def run(name, n):
    raw = records(name, n)
    fixed = name == "pressure"
    if fixed:
        raw["design"] = "fixed"
    arms = ["fixed"] if fixed else list(design.ARMS)
    pairs = (
        list(scenarios.CASES)
        if name == "scenario"
        else list(itertools.product(design.DELTAS, (0.1,) if fixed else design.SIGMAS))
    )
    assert len(raw) == n * len(pairs) * len(arms) * len(METHODS)
    for key in pairs:
        if name == "scenario":
            label, sigma = key, 0.10
            group = raw.loc[raw.case == key]
        else:
            label, sigma = key
            group = raw.loc[(raw.delta_C == label) & (raw.sigma == sigma)]
        slices = [
            samples(label, sigma, range(i, min(n, i + 250)), fixed) for i in range(0, n, 250)
        ]
        chosen, pred, near = (np.concatenate(t, axis=0) for t in zip(*slices))
        sequence = pd.MultiIndex.from_product(
            [range(n), arms, METHODS], names=["rep", "design", "method"]
        )
        group = group.set_index(sequence.names)
        assert group.index.is_unique and len(group) == len(sequence)
        group = group.loc[sequence]
        t = group.terms.map(TERMS.index).to_numpy().reshape(-1, len(METHODS))
        known = group[["ratio50", "ratio80"]].to_numpy().reshape(-1, len(METHODS), 2)
        out = pred[np.arange(len(t))[:, None], t, :]
        mismatch = chosen != t[:, 1:3]
        edge = near[np.arange(len(t))[:, None], t]

        def errors(X):
            a = X.reshape(n, len(arms), len(METHODS), 2)
            return np.median(100 * abs(a - 1.0), axis=0)

        obs, other = errors(known), errors(out)
        changes = abs(known - out)
        i, j, k = np.unravel_index(changes.argmax(), changes.shape)
        result = {
            "study": name,
            "case": str(label),
            "sigma": sigma,
            "datasets": len(chosen),
            "fits": int(near.size),
            "zero_intercepts": int(near.sum()),
            "method_records": int(edge.size),
            "on_limit": int(edge.sum()),
            "aic_changes": int(mismatch[:, 0].sum()),
            "bic_changes": int(mismatch[:, 1].sum()),
            "median_count": int(obs.size),
            "medians_changed_at_one_decimal": int((obs.round(1) != other.round(1)).sum()),
            "maximum_median_difference_pp": float(abs(obs - other).max()),
            "maximum_ratio_difference": float(changes[i, j, k]),
            "example": {
                "rep": int(i // len(arms)),
                "design": arms[i % len(arms)],
                "method": METHODS[j],
                "terms": TERMS[t[i, j]],
                "conversion": (0.5, 0.8)[k],
                "limit": bool(edge[i, j]),
                "original": float(known[i, j, k]),
                "refit": float(out[i, j, k]),
            },
        }
        print(
            name,
            key,
            len(chosen),
            "data sets,",
            int(near.sum()),
            "limiting fits,",
            mismatch.sum(),
            "different AIC or BIC decisions, largest median difference",
            f"{abs(obs - other).max():.6g} percentage points.",
            flush=True,
        )
        yield result


def summarize(results):
    summary = {
        k: sum(entry[k] for entry in results)
        for k in (
            "datasets",
            "fits",
            "zero_intercepts",
            "method_records",
            "on_limit",
            "aic_changes",
            "bic_changes",
            "median_count",
            "medians_changed_at_one_decimal",
        )
    }
    for k in ("maximum_median_difference_pp", "maximum_ratio_difference"):
        summary[k] = max(entry[k] for entry in results)
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep validation enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        type=int,
        default=10_000,
        help="Use the first N simulations per setting. The default checks all 10,000.",
    )
    parser.add_argument(
        "--output", type=Path, help="Optionally write the numerical audit to a new JSON file."
    )
    args = parser.parse_args()
    if not 1 <= args.pairs <= design.REPS:
        parser.error("The number of simulations must be between 1 and 10000.")
    if args.output and args.output.exists():
        parser.error("Choose a new path for the output.")
    results = [
        row for name in ("design", "scenario", "pressure") for row in run(name, args.pairs)
    ]
    summary = summarize(results)
    print(json.dumps(summary, indent=2))
    if args.output:
        with args.output.open("x") as f:
            json.dump({"summary": summary, "conditions": results}, f, indent=2, allow_nan=False)
            f.write("\n")
    assert summary["datasets"] == 51 * args.pairs
    assert summary["fits"] == 16 * summary["datasets"]
    assert summary["method_records"] == len(METHODS) * summary["datasets"]
    assert summary["aic_changes"] == summary["bic_changes"] == 0
    if args.pairs == 10_000:
        assert summary["median_count"] == 714
        assert summary["medians_changed_at_one_decimal"] == 0
        assert summary["zero_intercepts"] == 191 and summary["on_limit"] == 89
        assert summary["maximum_median_difference_pp"] < 0.0001
        assert round(summary["maximum_ratio_difference"], 4) == 0.0028
