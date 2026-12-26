"""Simulated rate data from a known Hougen–Watson law."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from hwscreen.families import Family


def simulate_rates(P: pd.DataFrame, family: Family, A: float, K: Mapping[str, float],
                   sigma: float, rng: np.random.Generator, noise: str = "lognormal") -> np.ndarray:
    """Rates from ``family`` with constants ``A``, ``K`` and measurement noise.

    ``lognormal``: r_obs = r * exp(sigma * z), a relative error of about sigma.
    ``normal``: r_obs = r * (1 + sigma * z), truncated away from zero.
    """
    r = family.rate({c: P[c].to_numpy() for c in P.columns}, A, K)
    z = rng.standard_normal(len(r))
    if noise == "lognormal":
        return r * np.exp(sigma * z)
    if noise == "normal":
        return r * np.clip(1.0 + sigma * z, 1e-3, None)
    raise ValueError(f"unknown noise model {noise!r}")


def strength_to_K(strength: float, low: float, high: float) -> float:
    """Adsorption constant giving a denominator swing ``K * (high - low) = strength``."""
    return float(strength) / (float(high) - float(low))
