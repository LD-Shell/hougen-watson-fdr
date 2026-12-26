"""Where to run next: the Hunter–Reiner divergence between rival families.

Between two fitted rival models the most informative next run is where
their predictions differ most (Hunter and Reiner, 1965); Box and Hill (1967)
weight the same idea by the models' posterior probabilities. Here the two
best families by leave-one-out error are compared on candidate conditions,
and the divergence is expressed in units of the fitted noise on log r.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from hwscreen.estimate import fit_hw
from hwscreen.families import Family


def candidate_grid(P: Mapping[str, np.ndarray], n: int = 2000, expand: float = 1.0,
                   rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Random candidate conditions in the box spanned by the observed pressures."""
    rng = rng or np.random.default_rng(0)
    cols = {}
    for k, v in P.items():
        lo, hi = float(np.min(v)), float(np.max(v))
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * expand
        cols[k] = rng.uniform(max(mid - half, 1e-6), mid + half, n)
    return pd.DataFrame(cols)


def next_runs(P: Mapping[str, np.ndarray], rate: np.ndarray, family_a: Family, species_a: Sequence[str],
              family_b: Family, species_b: Sequence[str], candidates: pd.DataFrame, k: int = 3) -> dict:
    fa = fit_hw(P, rate, family_a, species_a)
    fb = fit_hw(P, rate, family_b, species_b)
    C = {c: candidates[c].to_numpy(float) for c in candidates.columns}
    la = np.log(fa.predict(family_a, C))
    lb = np.log(fb.predict(family_b, C))
    sigma = float(np.sqrt((fa.sigma**2 + fb.sigma**2) / 2))
    divergence = np.abs(la - lb) / sigma
    order = np.argsort(-divergence)[:k]
    picks = candidates.iloc[order].copy()
    picks["divergence_in_sigma"] = divergence[order]
    obs = {c: np.asarray(P[c], float) for c in candidates.columns}
    observed_div = np.abs(np.log(fa.predict(family_a, obs)) - np.log(fb.predict(family_b, obs))) / sigma
    return {"next_runs": picks.to_dict(orient="records"),
            "max_divergence_observed_runs": float(np.max(observed_div)),
            "max_divergence_candidates": float(divergence[order[0]]),
            "sigma_log": sigma, "families": [family_a.name, family_b.name]}
