"""Nonlinear least-squares estimation of Hougen–Watson constants on the rate.

The screen works on the transformed target; constants are estimated on the
rate itself. With relative (multiplicative) measurement error the natural
loss is on log r:

    log r = log A + log D(P) - n log(1 + sum_{i in S} K_i g_i(P_i)),

fitted with K_i >= 0 by bounded trust-region least squares. Linearised
estimates seed the fit; two further starts guard against local minima.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats

from hwscreen.families import Family

Pressures = Mapping[str, np.ndarray]


@dataclass
class Fit:
    family: str
    species: tuple[str, ...]
    A: float
    K: dict[str, float]
    se_logA: float
    se_K: dict[str, float]
    at_bound: dict[str, bool]
    rss: float
    n: int
    n_params: int
    loss: str
    converged: bool
    aic: float
    aicc: float
    bic: float
    sigma: float
    cov: np.ndarray = field(repr=False, default=None)

    def predict(self, family: Family, P: Pressures) -> np.ndarray:
        return family.rate(P, self.A, self.K)

    def ci_K(self, level: float = 0.95) -> dict[str, tuple[float, float]]:
        dof = max(self.n - self.n_params, 1)
        t = stats.t.ppf(0.5 + level / 2.0, dof)
        return {s: (max(0.0, self.K[s] - t * self.se_K[s]), self.K[s] + t * self.se_K[s]) for s in self.species}


def _information(rss: float, n: int, k: int) -> tuple[float, float, float]:
    """AIC, AICc and BIC for Gaussian errors with k fitted parameters (incl. variance)."""
    rss = max(rss, 1e-300)
    loglik_term = n * np.log(rss / n)
    aic = loglik_term + 2 * k
    aicc = aic + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.inf)
    bic = loglik_term + k * np.log(n)
    return float(aic), float(aicc), float(bic)


def fit_hw(P: Pressures, rate: np.ndarray, family: Family, species: Sequence[str] | None = None,
           loss: str = "log", starts: str = "multi") -> Fit:
    """Fit ``A`` and ``K_i`` (i in ``species``) of ``family`` to measured rates.

    ``starts="multi"`` (default) tries the linearised estimates, no adsorption
    and strong adsorption as starting points and keeps the best;
    ``starts="linearised"`` uses the linearised estimates only. It is not used
    in the studies: on 360 simulated datasets it changed 2 of 3600 method
    selections (AIC and BIC on one 12-run integral-reactor dataset) by
    stopping in a worse local minimum (results/nls_starts_check.json), so every
    fit in the paper uses all three starts.
    """
    species = tuple(family.species if species is None else species)
    r = np.asarray(rate, dtype=np.float64)
    D = np.asarray(family.driving_force(P), dtype=np.float64)
    n_exp = family.exponent
    G = np.column_stack([family.terms(P)[:, family.species.index(s)] for s in species]) if species else np.empty((len(r), 0))
    n = len(r)
    p = 1 + len(species)

    def model_log(theta):
        logA, K = theta[0], theta[1:]
        den = 1.0 + (G @ K if len(K) else 0.0)
        return logA + np.log(D) - n_exp * np.log(den)

    def residuals(theta):
        if loss == "log":
            return np.log(r) - model_log(theta)
        return r - np.exp(model_log(theta))

    def jacobian(theta):
        K = theta[1:]
        den = 1.0 + (G @ K if len(K) else 0.0)
        J = np.empty((n, p))
        if loss == "log":
            J[:, 0] = -1.0
            if len(K):
                J[:, 1:] = n_exp * G / den[:, None]
        else:
            m = np.exp(model_log(theta))
            J[:, 0] = -m
            if len(K):
                J[:, 1:] = m[:, None] * n_exp * G / den[:, None]
        return J

    # Starts: linearised fit, no adsorption, strong adsorption.
    if starts not in ("multi", "linearised"):
        raise ValueError("starts must be 'multi' or 'linearised'")
    multi_start = starts == "multi"
    starts = []
    y = (D / r) ** (1.0 / n_exp)
    if len(species):
        design = np.column_stack([np.ones(n), G])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        c0 = coef[0] if coef[0] > 0 else max(float(np.mean(y)), 1e-12)
        K0 = np.clip(coef[1:] / c0, 0.0, None)
        starts.append(np.r_[np.log(c0 ** (-n_exp)), K0])
        if multi_start:
            spans = np.maximum(G.max(axis=0) - G.min(axis=0), 1e-12)
            starts.append(np.r_[np.log(np.mean(r / D)), np.zeros(len(species))])
            starts.append(np.r_[np.log(np.mean(r / D)) + n_exp * np.log(3.0), 2.0 / spans])
    else:
        starts.append(np.array([np.log(np.mean(r / D))]))

    lower = np.r_[-np.inf, np.zeros(len(species))]
    upper = np.full(p, np.inf)
    best = None
    for theta0 in starts:
        theta0 = np.clip(theta0, lower, upper)
        try:
            sol = optimize.least_squares(residuals, theta0, jac=jacobian, bounds=(lower, upper),
                                         method="trf", x_scale="jac", max_nfev=2000)
        except (ValueError, FloatingPointError):
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        raise RuntimeError(f"{family.name}: nonlinear fit failed from every start")

    theta = best.x
    rss = float(2.0 * best.cost)
    dof = max(n - p, 1)
    s2 = rss / dof
    J = jacobian(theta)
    cov = s2 * np.linalg.pinv(J.T @ J)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    K = {s: float(theta[1 + i]) for i, s in enumerate(species)}
    at_bound = {s: bool(theta[1 + i] <= 1e-10) for i, s in enumerate(species)}
    aic, aicc, bic = _information(rss, n, p + 1)
    return Fit(family=family.name, species=species, A=float(np.exp(theta[0])), K=K,
               se_logA=float(se[0]), se_K={s: float(se[1 + i]) for i, s in enumerate(species)},
               at_bound=at_bound, rss=rss, n=n, n_params=p, loss=loss, converged=bool(best.success),
               aic=aic, aicc=aicc, bic=bic, sigma=float(np.sqrt(s2)), cov=cov)


def linearised_constants(P: Pressures, rate: np.ndarray, family: Family,
                         species: Sequence[str] | None = None) -> dict:
    """Constants from ordinary least squares on the transformed target (for comparison)."""
    species = tuple(family.species if species is None else species)
    y = family.transform(P, rate)
    G = np.column_stack([family.terms(P)[:, family.species.index(s)] for s in species]) if species else np.empty((len(y), 0))
    design = np.column_stack([np.ones(len(y)), G])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    c0 = float(coef[0])
    return {"A": c0 ** (-family.exponent) if c0 > 0 else float("nan"),
            "K": {s: float(coef[1 + i] / c0) if c0 > 0 else float("nan") for i, s in enumerate(species)},
            "intercept": c0}
