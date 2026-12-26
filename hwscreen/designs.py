"""Experimental designs over partial pressures, and design diagnostics.

Every generator returns a pandas DataFrame with one column per species (bar)
and one row per run. Ranges are ``{species: (low, high)}``.

The designs differ in the property the screen's guarantee depends on: whether
each species' partial pressure is varied independently of the others.

- ``randomized_uniform`` and ``latin_hypercube`` vary every species
  independently and at random; the marginal permutation test is then exact.
- ``factorial`` (two-level, with centre points) is balanced and orthogonal
  but not randomised in the sense the permutation argument uses.
- ``one_factor_at_a_time`` varies one species with the others at a centre.
- ``coupled`` imposes a chosen correlation between named species through a
  Gaussian copula (uniform margins), the controlled version of
- ``integral_reactor``, where product and reactant pressures move together
  because they are linked by conversion.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

Ranges = Mapping[str, tuple[float, float]]


def _scale(u: np.ndarray, ranges: Ranges) -> pd.DataFrame:
    names = list(ranges)
    lows = np.array([ranges[s][0] for s in names], dtype=float)
    highs = np.array([ranges[s][1] for s in names], dtype=float)
    return pd.DataFrame(lows + u * (highs - lows), columns=names)


def randomized_uniform(n: int, ranges: Ranges, rng: np.random.Generator) -> pd.DataFrame:
    """Independent uniform draws for every species (i.i.d. runs)."""
    return _scale(rng.random((n, len(ranges))), ranges)


def latin_hypercube(n: int, ranges: Ranges, rng: np.random.Generator) -> pd.DataFrame:
    """Latin hypercube: each column an independent random permutation of n strata."""
    k = len(ranges)
    u = np.empty((n, k))
    for j in range(k):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return _scale(u, ranges)


def factorial(n: int, ranges: Ranges, rng: np.random.Generator) -> pd.DataFrame:
    """Two-level full factorial (2^k corners) replicated, padded with centre points.

    With fewer runs than corners, a regular half fraction (defining relation
    I = ABC...K) is used. Run order is randomised; the design itself is fixed.
    """
    k = len(ranges)
    corners = np.array(list(itertools.product([0.0, 1.0], repeat=k)))
    if n < len(corners):
        signs = 2 * corners - 1
        corners = corners[np.prod(signs, axis=1) > 0]
    reps = max(1, n // len(corners))
    block = np.tile(corners, (reps, 1))[:n]
    n_centre = n - len(block)
    centre = np.full((n_centre, k), 0.5)
    u = np.vstack([block, centre])
    u = u[rng.permutation(len(u))]
    return _scale(u, ranges)


def one_factor_at_a_time(n: int, ranges: Ranges, rng: np.random.Generator,
                         n_centre: int | None = None) -> pd.DataFrame:
    """Centre point (replicated) plus each species swept with the others at centre."""
    k = len(ranges)
    n_centre = max(1, n // (2 * k + 1)) if n_centre is None else n_centre
    per = max(2, (n - n_centre) // k)
    rows = [np.full(k, 0.5) for _ in range(n_centre)]
    for j in range(k):
        for level in np.linspace(0.0, 1.0, per):
            row = np.full(k, 0.5)
            row[j] = level
            rows.append(row)
    u = np.array(rows)[:n]
    while len(u) < n:  # pad with extra centre points
        u = np.vstack([u, np.full(k, 0.5)])
    u = u[rng.permutation(len(u))]
    return _scale(u, ranges)


def coupled(n: int, ranges: Ranges, rng: np.random.Generator,
            pairs: Sequence[tuple[str, str, float]]) -> pd.DataFrame:
    """Uniform margins with Gaussian-copula correlation ``rho`` for each (a, b, rho)."""
    names = list(ranges)
    k = len(names)
    corr = np.eye(k)
    for a, b, rho in pairs:
        i, j = names.index(a), names.index(b)
        # Pearson correlation of the latent normals giving Pearson rho on uniforms
        latent = 2.0 * np.sin(np.pi * rho / 6.0)
        corr[i, j] = corr[j, i] = latent
    z = rng.multivariate_normal(np.zeros(k), corr, size=n)
    return _scale(stats.norm.cdf(z), ranges)


def integral_reactor(n: int, rng: np.random.Generator, feed_A: tuple[float, float] = (0.4, 1.0),
                     feed_B: tuple[float, float] = (0.4, 1.0), diluent: tuple[float, float] = (0.1, 1.0),
                     conversion: tuple[float, float] = (0.05, 0.6), runs_per_feed: int = 6) -> pd.DataFrame:
    """A + B -> C measured at a few feed compositions, each at several space times.

    This is how integral-reactor campaigns are usually run: within one feed,
    the product pressure rises exactly as the reactant pressures fall, so the
    regressors are coupled through conversion rather than chosen freely.
    Pressures are the conversion-averaged values a differential analysis of
    each run would use.
    """
    n_feeds = max(2, int(np.ceil(n / runs_per_feed)))
    feeds = np.column_stack([rng.uniform(*feed_A, n_feeds), rng.uniform(*feed_B, n_feeds),
                             rng.uniform(*diluent, n_feeds)])
    which = np.resize(np.arange(n_feeds), n)
    rng.shuffle(which)
    PA0, PB0, PD = feeds[which, 0], feeds[which, 1], feeds[which, 2]
    X = rng.uniform(*conversion, n)
    extent = X * np.minimum(PA0, PB0)
    return pd.DataFrame({"P_A": PA0 - extent, "P_B": PB0 - extent, "P_C": extent, "P_D": PD})


DESIGNS = {
    "randomized": randomized_uniform,
    "lhs": latin_hypercube,
    "factorial": factorial,
    "ofat": one_factor_at_a_time,
}


def design_diagnostics(terms: np.ndarray, names: Sequence[str]) -> dict:
    """Correlations among candidate terms, the quantity the gate's validity turns on."""
    terms = np.asarray(terms, dtype=float)
    out = {"n_runs": int(terms.shape[0]), "max_abs_corr": 0.0, "pair": None, "condition_number": None}
    if terms.shape[1] >= 2:
        c = np.corrcoef(terms, rowvar=False)
        np.fill_diagonal(c, 0.0)
        i, j = np.unravel_index(np.argmax(np.abs(c)), c.shape)
        out["max_abs_corr"] = float(abs(c[i, j]))
        out["pair"] = [names[i], names[j]]
        standardized = (terms - terms.mean(0)) / np.where(terms.std(0) < 1e-12, 1, terms.std(0))
        out["condition_number"] = float(np.linalg.cond(standardized))
        out["correlations"] = {f"{names[a]}~{names[b]}": float(c[a, b])
                               for a in range(len(names)) for b in range(a + 1, len(names))}
    return out
