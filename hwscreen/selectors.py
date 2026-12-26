"""A conditional permutation gate built on beamfeat 0.9.0's HC3 Freedman-Lane test.

beamfeat's default gate tests *marginal* association: is candidate j
independent of the target? For a Hougen-Watson screen that is the right null
only when the design varies the candidate independently of every other
species. When partial pressures are coupled (an integral reactor, product
co-feeding), a species that does not adsorb can still be marginally
associated with the target through the species it moves with.

:class:`FreedmanLaneSelector` tests each candidate *given the others*: the
null is that its coefficient is zero in the linear model of the target on all
candidates. The test permutes the residuals of the reduced model (Freedman and
Lane, 1983). Anderson and Robinson (2001) show that its statistic is
asymptotically perfectly correlated with that of an exact test, which the other
permutation schemes for partial regression coefficients are not, and in the
simulations of Winkler et al. (2014) it was one of the two schemes with the
best control of error rates and power. It is asymptotically valid, not exact in
finite samples; its size in the designs this study uses is measured, not
assumed.

With ``studentize="hc3"`` (default), this selector delegates directly to
beamfeat 0.9.0's :class:`~beamfeat.selection._ConditionalPermutationSelector`,
which computes the coefficient over its HC3 heteroscedasticity-consistent
standard error (MacKinnon and White, 1985) using an SVD orthonormal basis and
double orthogonalisation. DiCiccio and Romano (2017, Theorem 3.4) prove the
Freedman-Lane test asymptotically valid under heteroscedastic errors when
studentised with White's estimator; HC3 differs from that estimator by leverage
factors that tend to one as the number of runs grows. ``studentize="classical"``
is retained for ablation against homoscedastic standard errors.

It subclasses :class:`beamfeat.Selector`, so an instance can be passed as the
``selector`` of any beamfeat estimator and inherits beamfeat's search, holdout
split, parsimony step and refusal behaviour unchanged.
"""

from __future__ import annotations

import numpy as np
from beamfeat.selection import (
    SelectionResult,
    Selector,
    _ConditionalPermutationSelector,
    _orthonormal_basis,
    _residual,
    _standardise,
)

__all__ = [
    "FreedmanLaneSelector",
    "bh_select",
    "by_select",
    "holm_select",
    "adjusted_p_values",
    "required_permutations",
]


# --------------------------------------------------------------------------- #
# Multiplicity
# --------------------------------------------------------------------------- #


def _harmonic(m: int) -> float:
    return float(np.sum(1.0 / np.arange(1, m + 1))) if m else 1.0


def bh_select(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg step-up: indices selected at level q."""
    p = np.asarray(p, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.empty(0, dtype=int)
    order = np.argsort(p, kind="stable")
    below = np.flatnonzero(p[order] <= q * np.arange(1, m + 1) / m)
    return np.sort(order[: below[-1] + 1]) if below.size else np.empty(0, dtype=int)


def by_select(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Yekutieli: BH at level q / c(m), valid under arbitrary dependence."""
    return bh_select(p, q / _harmonic(np.asarray(p).size))


def holm_select(p: np.ndarray, alpha: float) -> np.ndarray:
    """Holm step-down procedure: family-wise error control at level alpha."""
    p = np.asarray(p, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.empty(0, dtype=int)
    order = np.argsort(p, kind="stable")
    kept = []
    for k, j in enumerate(order):
        if p[j] <= alpha / (m - k):
            kept.append(int(j))
        else:
            break
    return np.array(sorted(kept), dtype=int)


def adjusted_p_values(p: np.ndarray, correction: str) -> np.ndarray:
    """Step-up adjusted p-values (q-values) for BH or BY, capped at 1."""
    p = np.asarray(p, dtype=np.float64)
    m = p.size
    if m == 0:
        return p.copy()
    scale = 1.0 if correction == "bh" else _harmonic(m)
    order = np.argsort(p, kind="stable")
    ranked = p[order] * scale * m / np.arange(1, m + 1)
    monotone = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(monotone, 0.0, 1.0)
    return out


def required_permutations(m: int, q: float, correction: str) -> int:
    """Draws needed for the leading p-value to be able to clear its threshold, twice over.

    Same rule as beamfeat's PermutationSelector: B >= 2 c(m) m / q, with
    c(m) = 1 for BH and the harmonic number for BY.
    """
    scale = _harmonic(m) if correction == "by" else 1.0
    return int(np.ceil(2.0 * scale * m / q))


# --------------------------------------------------------------------------- #
# Freedman-Lane conditional selector (HC3 delegated to beamfeat 0.9.0)
# --------------------------------------------------------------------------- #


def _classical_t_stats(rows: np.ndarray, basis: np.ndarray, direction: np.ndarray, df: int) -> np.ndarray:
    """|t| with homoscedastic (classical) standard error, for ablation against HC3."""
    rows = _residual(basis, rows)
    projection = rows @ direction
    along = np.abs(projection)
    remainder = rows - projection[..., None] * direction
    spread = np.sqrt(np.sum(remainder * remainder, axis=-1) / df)
    statistic = np.where(along > 0, np.inf, 0.0)
    np.divide(along, spread, out=statistic, where=spread > 0)
    return statistic


class FreedmanLaneSelector(Selector):
    """Conditional permutation test of each candidate given all the others.

    With ``studentize="hc3"`` (default), delegates directly to beamfeat 0.9.0's
    :class:`~beamfeat.selection._ConditionalPermutationSelector` after checking
    residual degrees of freedom (``df = n - m - 1 >= 2``).

    Args:
        target_fdr: Nominal FDR for the multiplicity correction.
        problem_type: Only ``"regression"`` is supported.
        random_state: Seed for the permutation draws.
        n_permutations: Minimum number of permutations; raised automatically
            to the satisfiability bound of the correction.
        max_permutations: Cap on the automatic increase.
        correction: ``"by"`` (default) or ``"bh"``.
        studentize: ``"hc3"`` (default, via beamfeat 0.9.0) or ``"classical"``.
    """

    name = "freedman_lane"

    def __init__(self, target_fdr: float = 0.1, problem_type: str = "regression",
                 random_state: int | None = 0, n_permutations: int = 2000,
                 max_permutations: int = 200_000, correction: str = "by",
                 studentize: str = "hc3") -> None:
        super().__init__(target_fdr=target_fdr, problem_type=problem_type, random_state=random_state)
        if problem_type != "regression":
            raise ValueError("FreedmanLaneSelector supports regression only")
        if correction not in ("bh", "by"):
            raise ValueError("correction must be 'bh' or 'by'")
        if studentize not in ("hc3", "classical"):
            raise ValueError("studentize must be 'hc3' or 'classical'")
        self.n_permutations = int(n_permutations)
        self.max_permutations = int(max_permutations)
        self.correction = correction
        self.studentize = studentize

    def select(self, features: np.ndarray, target: np.ndarray) -> SelectionResult:
        X, y = self._validate(features, target)
        y = y.astype(np.float64)
        n, m = X.shape
        df = n - m - 1
        if df < 2:
            msg = (
                f"{n} rows cannot support a conditional test of {m} candidates "
                f"(residual degrees of freedom {df} < 2); nothing is selected"
            )
            ones = np.ones(m)
            return SelectionResult(selected=np.empty(0, dtype=int), statistics=np.zeros(m),
                                   p_values=ones, q_values=ones, threshold=float("inf"),
                                   target_fdr=self.target_fdr, n_candidates=m, method=self.name,
                                   warnings_raised=[msg])

        if self.studentize == "hc3":
            bf_sel = _ConditionalPermutationSelector(
                target_fdr=self.target_fdr,
                problem_type=self.problem_type,
                random_state=self.random_state,
                n_permutations=min(self.n_permutations, self.max_permutations),
                auto_permutations=True,
                max_permutations=self.max_permutations,
                correction=self.correction,
            )
            return bf_sel.select(X, y)

        # Classical (homoscedastic) studentisation for ablation against HC3
        messages: list[str] = []
        B = max(self.n_permutations, required_permutations(m, self.target_fdr, self.correction))
        if B > self.max_permutations:
            messages.append(f"permutations capped at {self.max_permutations} (needed {B})")
            B = self.max_permutations

        Xs = _standardise(X)
        intercept = np.ones((n, 1))
        p_values = np.ones(m)
        block_size = 512
        for j in range(m):
            basis = _orthonormal_basis(np.hstack([intercept, np.delete(Xs, j, axis=1)]))
            term = Xs[:, j]
            residual_term = _residual(basis, term)
            term_norm = float(np.linalg.norm(residual_term))
            residual_target = _residual(basis, y)
            target_norm = float(np.linalg.norm(residual_target))
            if (
                term_norm <= 1e-10 * float(np.linalg.norm(term))
                or target_norm <= 1e-10 * float(np.linalg.norm(y - y.mean()))
            ):
                messages.append(f"candidate {j} is collinear with the others; p-value set to 1")
                continue
            direction = residual_term / term_norm
            observed = float(_classical_t_stats(residual_target[None, :], basis, direction, df)[0])
            rng = np.random.default_rng(self.random_state)
            exceed = 0
            for start in range(0, B, block_size):
                size = min(block_size, B - start)
                order = rng.permuted(np.tile(np.arange(n), (size, 1)), axis=1)
                null = _classical_t_stats(residual_target[order], basis, direction, df)
                exceed += int(np.count_nonzero(null >= observed * (1.0 - 1e-12)))
            p_values[j] = (exceed + 1.0) / (B + 1.0)

        selected = (by_select if self.correction == "by" else bh_select)(p_values, self.target_fdr)
        q_values = adjusted_p_values(p_values, self.correction)
        statistics = 1.0 - p_values
        threshold = float(np.min(statistics[selected])) if selected.size else float("inf")
        return SelectionResult(selected=np.sort(selected), statistics=statistics, p_values=p_values,
                               q_values=q_values, threshold=threshold, target_fdr=self.target_fdr,
                               n_candidates=m, method=self.name, warnings_raised=messages)
