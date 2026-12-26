"""The selection practices the FDR gate is compared against.

Each returns the set of species it would report as adsorbing, so all methods
are scored on the same species-level claim.

- ``subset_ic``: fit every subset of candidate species by nonlinear least
  squares on log r and keep the subset minimising AIC, AICc or BIC.
- ``wald``: fit the full model and keep species whose constant is positive
  and significant by a two-sided t test at level alpha (no multiplicity
  correction), the classical reading of a fitted Hougen–Watson model.
- ``lasso_cv``: lasso on the transformed target with the penalty chosen by
  cross-validation; species with non-zero coefficients are kept.
- ``forward_nogate``: beamfeat's own parsimony rule (forward selection while
  in-sample R^2 rises by at least ``tol``) applied with no FDR gate, i.e.
  what beamfeat would print if the gate were removed.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Mapping

import numpy as np
from scipy import stats
from sklearn.linear_model import LassoCV

from hwscreen.estimate import fit_hw
from hwscreen.families import Family

Pressures = Mapping[str, np.ndarray]


def subset_ic(P: Pressures, rate: np.ndarray, family: Family, criterion: str = "aic") -> dict:
    species = family.species
    scores = []
    for size in range(len(species) + 1):
        for subset in itertools.combinations(species, size):
            fit = fit_hw(P, rate, family, subset)
            value = {"aic": fit.aic, "aicc": fit.aicc, "bic": fit.bic}[criterion]
            # A subset whose fitted constant sits on the zero bound is the
            # smaller subset in disguise; score it but never prefer it.
            if any(fit.at_bound.values()):
                value = np.inf
            scores.append((value, subset))
    finite = [s for s in scores if np.isfinite(s[0])]
    best = min(finite, key=lambda item: (item[0], len(item[1]))) if finite else (np.inf, ())
    return {"selected": tuple(best[1]), "criterion": criterion, "value": float(best[0]),
            "n_models": len(scores)}


def wald(P: Pressures, rate: np.ndarray, family: Family, alpha: float = 0.05) -> dict:
    fit = fit_hw(P, rate, family)
    dof = max(fit.n - fit.n_params, 1)
    crit = stats.t.ppf(1.0 - alpha / 2.0, dof)
    selected = []
    t_values = {}
    for s in family.species:
        se = fit.se_K[s]
        t = fit.K[s] / se if se > 0 else 0.0
        t_values[s] = float(t)
        if fit.K[s] > 0 and not fit.at_bound[s] and t > crit:
            selected.append(s)
    return {"selected": tuple(selected), "t": t_values, "alpha": alpha}


def lasso_cv(P: Pressures, rate: np.ndarray, family: Family, random_state: int = 0) -> dict:
    y = family.transform(P, rate)
    G = family.terms(P)
    Gs = (G - G.mean(0)) / np.where(G.std(0) < 1e-12, 1.0, G.std(0))
    n = len(y)
    folds = 5 if n >= 20 else 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LassoCV(cv=folds, random_state=random_state, max_iter=20000).fit(Gs, y)
    selected = tuple(s for s, c in zip(family.species, model.coef_) if abs(c) > 1e-12)
    return {"selected": selected, "alpha": float(model.alpha_)}


def forward_nogate(P: Pressures, rate: np.ndarray, family: Family, tol: float = 1e-3) -> dict:
    y = family.transform(P, rate)
    G = family.terms(P)
    total = float(np.var(y))
    chosen: list[int] = []
    remaining = list(range(G.shape[1]))
    best_r2 = 0.0
    ones = np.ones((len(y), 1))
    while remaining and total > 1e-15:
        scores = []
        for j in remaining:
            design = np.column_stack([ones] + [G[:, [c]] for c in chosen + [j]])
            coef, *_ = np.linalg.lstsq(design, y, rcond=None)
            scores.append(1.0 - float(np.var(y - design @ coef)) / total)
        k = int(np.argmax(scores))
        if scores[k] - best_r2 < tol and chosen:
            break
        best_r2 = scores[k]
        chosen.append(remaining.pop(k))
    return {"selected": tuple(family.species[j] for j in sorted(chosen)), "r2": best_r2, "tol": tol}


BASELINES = {
    "AIC": lambda P, r, f: subset_ic(P, r, f, "aic"),
    "AICc": lambda P, r, f: subset_ic(P, r, f, "aicc"),
    "BIC": lambda P, r, f: subset_ic(P, r, f, "bic"),
    "Wald t-test": wald,
    "Lasso-CV": lasso_cv,
    "No gate (forward)": forward_nogate,
}
