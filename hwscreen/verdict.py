"""The sample-size verdict: how many runs an open question needs.

For each species the screen did not certify but the full fit gives a positive
constant, data are simulated from the fitted full model: design rows are
resampled from the observed design, rates are drawn with the fitted relative
noise, and the same screen is run. The verdict is the smallest run count at
which the species is certified with the requested power.

This is prospective planning at a stated effect size (the fitted constant),
not a reinterpretation of the test already performed; post-hoc power computed
from an observed effect says nothing about the evidence in hand (Hoenig and
Heisey, 2001), and the verdict is not used that way.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from hwscreen.estimate import fit_hw
from hwscreen.families import Family


def power_curve(P: Mapping[str, np.ndarray], rate: np.ndarray, family: Family, species: Sequence[str],
                gate: str, q: float, correction: str, sizes: Sequence[int], reps: int,
                random_state: int | None = 0, A: float | None = None,
                K: Mapping[str, float] | None = None, sigma: float | None = None,
                studentize: str = "hc3") -> dict:
    """Certification probability of each species at each run count."""
    from hwscreen.screen import species_screen

    if A is None or K is None or sigma is None:
        fit = fit_hw(P, rate, family)
        A, K, sigma = fit.A, fit.K, fit.sigma
    rng = np.random.default_rng(random_state)
    n_obs = len(rate)
    keys = list(P)
    out = {s: [] for s in species}
    for n in sizes:
        hits = {s: 0 for s in species}
        for rep in range(reps):
            idx = rng.integers(0, n_obs, size=int(n))
            Ps = {k: np.asarray(P[k])[idx] for k in keys}
            r = family.rate(Ps, A, K) * np.exp(sigma * rng.standard_normal(int(n)))
            scr = species_screen(Ps, r, family, gate=gate, q=q, correction=correction,
                                 random_state=int(rng.integers(0, 2**31 - 1)),
                                 studentize=studentize)
            for s in species:
                hits[s] += s in scr.certified
        for s in species:
            out[s].append(hits[s] / reps)
    return {"sizes": [int(n) for n in sizes], "power": out, "A": A, "K": dict(K), "sigma": sigma,
            "reps": reps}


def runs_needed(P, rate, family: Family, plan: Mapping[str, float], basis: Mapping[str, str] | None = None,
                gate: str = "marginal", q: float = 0.1, correction: str = "by", power: float = 0.8,
                reps: int = 100, grid: Sequence[float] = (1, 1.5, 2, 3, 4, 6, 8, 12, 16),
                random_state: int | None = 0, studentize: str = "hc3") -> dict:
    """Smallest run count (from ``grid`` x observed runs) reaching ``power`` for each planned species.

    ``plan`` maps each open species to the adsorption constant to plan for;
    the other constants, ``A`` and the noise level are those of the full fit.
    """
    n_obs = len(rate)
    sizes = sorted({max(4, int(round(g * n_obs))) for g in grid})
    fit = fit_hw(P, rate, family)
    out = {}
    for s, k_plan in plan.items():
        K = dict(fit.K)
        K[s] = float(k_plan)
        curve = power_curve(P, rate, family, [s], gate, q, correction, sizes, reps, random_state,
                            A=fit.A, K=K, sigma=fit.sigma, studentize=studentize)
        powers = curve["power"][s]
        reached = [n for n, pw in zip(sizes, powers) if pw >= power]
        n_star = reached[0] if reached else None
        how = (basis or {}).get(s, "planning constant")
        if n_star is None:
            statement = (f"more than {sizes[-1]} runs of this design would be needed for {power:.0%} "
                         f"power at K = {k_plan:.3g} ({how})")
        else:
            statement = (f"about {n_star} runs of this design give {power:.0%} power at K = {k_plan:.3g} "
                         f"({how})")
        out[s] = {"n_needed": n_star, "sizes": sizes, "power": powers,
                  "power_at_observed": powers[sizes.index(n_obs)] if n_obs in sizes else None,
                  "K_plan": float(k_plan), "basis": how, "sigma_log": fit.sigma, "reps": reps,
                  "statement": statement}
    return out
