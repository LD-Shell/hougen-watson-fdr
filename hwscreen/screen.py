"""The Hougen–Watson term screen.

Two modes, both built on beamfeat:

``species_screen``
    Fixed candidates: one term per species, in the form the family declares.
    Because the candidates are fixed before the data are seen, every run is
    used for the test (no holdout split is needed). Gate ``"marginal"`` is
    beamfeat's :class:`~beamfeat.selection.PermutationSelector`; gate
    ``"conditional"`` is :class:`~hwscreen.selectors.FreedmanLaneSelector`.

``discover_terms``
    Grammar search: beamfeat's :class:`~beamfeat.BeamFeatRegressor` on the
    transformed target with the Hougen–Watson monomial grammar (``sqrt``,
    ``mul``, ``div``), its holdout split, and a chosen gate. Used to look for
    terms the family did not declare (dissociative forms, ratio terms of
    quasi-equilibrated intermediates).

``screen_rate_forms`` runs the species screen for each family, fits the
certified terms by nonlinear least squares on log r, checks each family's
adequacy, ranks the families by cross-validated prediction of log r, and
leads its report with the sample-size verdict.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from beamfeat import BeamFeatRegressor
from beamfeat.selection import PermutationSelector
from scipy import stats

from hwscreen.designs import design_diagnostics
from hwscreen.estimate import fit_hw
from hwscreen.families import Family
from hwscreen.selectors import FreedmanLaneSelector, required_permutations

Pressures = Mapping[str, np.ndarray]

#: Above this absolute correlation between candidate terms, ``gate="auto"``
#: uses the conditional test instead of the marginal one. A heuristic, not a
#: calibrated value: the default gate is "conditional", which the calibration
#: study (results/calibration.json) found valid in every design and at least as
#: powerful as the marginal gate in randomised, Latin-hypercube and factorial
#: designs (in coupled designs the marginal gate certifies more, false terms
#: included); "auto" exists for callers who want the exact marginal test
#: whenever the observed terms look uncorrelated.
AUTO_CORRELATION_THRESHOLD = 0.3

MARGINAL_VALIDITY = (
    "exact in finite samples when each species' partial pressure was varied independently of "
    "the others and at random (randomised or Latin-hypercube design); not guaranteed otherwise"
)
CONDITIONAL_VALIDITY = (
    "conditional on the other candidate terms; asymptotically valid (Freedman-Lane), "
    "finite-sample size measured in the calibration study"
)


def _as_pressures(P) -> dict[str, np.ndarray]:
    if isinstance(P, pd.DataFrame):
        return {c: P[c].to_numpy(dtype=float) for c in P.columns}
    return {k: np.asarray(v, dtype=float) for k, v in P.items()}


@dataclass
class SpeciesScreen:
    family: str
    gate: str
    correction: str
    q: float
    species: tuple[str, ...]
    terms: tuple[str, ...]
    p_values: dict[str, float]
    q_values: dict[str, float]
    certified: tuple[str, ...]
    n_runs: int
    n_permutations: int
    design: dict
    validity: str
    refused: bool
    messages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def species_screen(P, rate, family: Family, gate: str = "marginal", q: float = 0.1,
                   correction: str = "by", random_state: int | None = 0,
                   n_permutations: int = 2000, studentize: str = "hc3") -> SpeciesScreen:
    """Screen the family's candidate species at FDR level ``q``."""
    Pd = _as_pressures(P)
    y = family.transform(Pd, rate)
    G = family.terms(Pd)
    m = G.shape[1]
    diag = design_diagnostics(G, list(family.species))
    if gate == "auto":
        gate = "conditional" if diag["max_abs_corr"] > AUTO_CORRELATION_THRESHOLD else "marginal"
    if gate == "marginal":
        selector = PermutationSelector(target_fdr=q, random_state=random_state,
                                       n_permutations=n_permutations, correction=correction)
        validity = MARGINAL_VALIDITY
    elif gate == "conditional":
        selector = FreedmanLaneSelector(target_fdr=q, random_state=random_state,
                                        n_permutations=n_permutations, correction=correction,
                                        studentize=studentize)
        validity = CONDITIONAL_VALIDITY
    else:
        raise ValueError(f"gate must be 'marginal', 'conditional' or 'auto', got {gate!r}")
    result = selector.select(G, y)
    B = max(n_permutations, required_permutations(m, q, correction))
    certified = tuple(family.species[i] for i in result.selected)
    return SpeciesScreen(
        family=family.name, gate=gate, correction=correction, q=q, species=family.species,
        terms=tuple(family.term_name(s) for s in family.species),
        p_values={s: float(result.p_values[i]) for i, s in enumerate(family.species)},
        q_values={s: float(result.q_values[i]) for i, s in enumerate(family.species)},
        certified=certified, n_runs=len(y), n_permutations=int(B), design=diag,
        validity=validity, refused=len(certified) == 0, messages=list(result.warnings_raised),
    )


# --------------------------------------------------------------------------- #
# Family adequacy and comparison
# --------------------------------------------------------------------------- #


def reset_test(y: np.ndarray, G: np.ndarray) -> float:
    """Ramsey RESET p-value: do powers of the fitted values explain the residuals?

    A small p-value says the transformed target is not affine in the terms,
    the signature of a wrong family.
    """
    n = len(y)
    X0 = np.column_stack([np.ones(n), G]) if G.size else np.ones((n, 1))
    coef, *_ = np.linalg.lstsq(X0, y, rcond=None)
    fitted = X0 @ coef
    rss0 = float(np.sum((y - fitted) ** 2))
    f_std = (fitted - fitted.mean()) / (fitted.std() if fitted.std() > 0 else 1.0)
    X1 = np.column_stack([X0, f_std**2, f_std**3])
    coef1, *_ = np.linalg.lstsq(X1, y, rcond=None)
    rss1 = float(np.sum((y - X1 @ coef1) ** 2))
    df1, df2 = 2, n - X1.shape[1]
    if df2 <= 0 or rss1 <= 0 or G.size == 0:
        return float("nan")
    F = ((rss0 - rss1) / df1) / (rss1 / df2)
    return float(stats.f.sf(F, df1, df2))


def cv_log_errors(P: Pressures, rate: np.ndarray, family: Family, species: Sequence[str] | None,
                  folds: int | None = None, random_state: int | None = 0, *,
                  gate: str = "conditional", q: float = 0.1, correction: str = "by") -> np.ndarray:
    """Out-of-fold prediction errors of log r for the fitted family.

    Pass ``species=None`` to repeat species screening inside the training split
    of each fold. An explicit sequence (including empty) fixes the terms in
    advance. Leave-one-out when ``folds`` is None and there are at most 12 runs;
    otherwise ``folds``-fold (default 12) on a seeded shuffle. Every run gets
    exactly one out-of-fold error, so paired comparisons between families
    use the same runs.
    """
    n = len(rate)
    k = n if (folds is None and n <= 12) else min(n, folds or 12)
    order = np.random.default_rng(random_state).permutation(n) if k < n else np.arange(n)
    errors = np.empty(n)
    for f in range(k):
        test = order[f::k]
        keep = np.setdiff1d(np.arange(n), test)
        Pk = {key: v[keep] for key, v in P.items()}
        terms = species
        if terms is None:
            terms = species_screen(Pk, rate[keep], family, gate=gate, q=q,
                                   correction=correction, random_state=random_state).certified
        fit = fit_hw(Pk, rate[keep], family, terms)
        Pt = {key: v[test] for key, v in P.items()}
        errors[test] = np.log(rate[test]) - np.log(fit.predict(family, Pt))
    return errors


loo_log_errors = cv_log_errors  # backwards-compatible name


@dataclass
class FamilyResult:
    family: str
    description: str
    screen: SpeciesScreen
    fit_certified: dict
    fit_full: dict
    reset_p: float
    signs_ok: bool
    cv_rmse: float
    cv_errors: list[float] = field(repr=False, default_factory=list)


def _fit_summary(fit) -> dict:
    return {"species": list(fit.species), "A": fit.A, "K": fit.K, "se_K": fit.se_K,
            "at_bound": fit.at_bound, "ci95_K": {s: list(v) for s, v in fit.ci_K().items()},
            "rss": fit.rss, "sigma_log": fit.sigma, "aicc": fit.aicc, "converged": fit.converged}


@dataclass
class RateFormReport:
    n_runs: int
    q: float
    families: list[FamilyResult]
    ranking: list[dict]
    verdict: list[str]
    runs_needed: dict = field(default_factory=dict)

    @property
    def table(self) -> pd.DataFrame:
        rows = []
        for fr in self.families:
            s = fr.screen
            for sp, term in zip(s.species, s.terms):
                rows.append({
                    "family": fr.family, "species": sp, "term": term,
                    "p": s.p_values[sp], "q": s.q_values[sp],
                    "certified": sp in s.certified, "gate": s.gate,
                    "K_full": fr.fit_full["K"].get(sp, np.nan),
                    "K_ci95_low": (fr.fit_full["ci95_K"].get(sp) or [np.nan, np.nan])[0],
                    "K_ci95_high": (fr.fit_full["ci95_K"].get(sp) or [np.nan, np.nan])[1],
                    "runs_needed": (self.runs_needed.get(fr.family, {}).get(sp) or {}).get("n_needed"),
                    "planned_K": (self.runs_needed.get(fr.family, {}).get(sp) or {}).get("K_plan"),
                })
        return pd.DataFrame(rows)

    def summary(self) -> str:
        lines = list(self.verdict)
        lines.append("")
        lines.append(self.table.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        return "\n".join(lines)


def screen_rate_forms(P, rate, families: Sequence[Family], q: float = 0.1, gate: str = "conditional",
                      correction: str = "by", random_state: int | None = 0, verdict: bool = True,
                      power: float = 0.8, verdict_reps: int = 100,
                      verdict_grid: Sequence[float] = (1, 1.5, 2, 3, 4, 6, 8, 12, 16)) -> RateFormReport:
    """Screen every family, fit, rank, and say how many runs the open questions need.

    Args:
        P: Partial pressures, a DataFrame or mapping of species to arrays.
        rate: Measured rates, one per run, all positive.
        families: Candidate Hougen–Watson families.
        q: Target false discovery rate for the species screen.
        gate: ``"conditional"`` (default; recommended by the calibration study),
            ``"marginal"`` (exact under randomised independent variation, Proposition 1)
            or ``"auto"`` (conditional when any two candidate terms correlate above 0.3).
        verdict: Estimate runs needed for species not certified.
    """
    from hwscreen.verdict import runs_needed as _runs_needed

    Pd = _as_pressures(P)
    r = np.asarray(rate, dtype=float)
    results: list[FamilyResult] = []
    for fam in families:
        scr = species_screen(Pd, r, fam, gate=gate, q=q, correction=correction, random_state=random_state)
        fit_c = fit_hw(Pd, r, fam, scr.certified)
        fit_f = fit_hw(Pd, r, fam)
        y = fam.transform(Pd, r)
        Gc = (np.column_stack([fam.terms(Pd)[:, fam.species.index(s)] for s in scr.certified])
              if scr.certified else np.empty((len(r), 0)))
        X0 = np.column_stack([np.ones(len(r)), Gc])
        coef, *_ = np.linalg.lstsq(X0, y, rcond=None)
        signs_ok = bool(coef[0] > 0 and np.all(coef[1:] >= 0))
        # Keep the full-data screen for reporting; re-screen inside each CV training fold.
        errs = cv_log_errors(Pd, r, fam, None, random_state=random_state,
                             gate=gate, q=q, correction=correction)
        results.append(FamilyResult(
            family=fam.name, description=fam.description, screen=scr,
            fit_certified=_fit_summary(fit_c), fit_full=_fit_summary(fit_f),
            reset_p=reset_test(y, Gc), signs_ok=signs_ok,
            cv_rmse=float(np.sqrt(np.mean(errs**2))), cv_errors=errs.tolist()))

    order = sorted(range(len(results)), key=lambda i: results[i].cv_rmse)
    best = results[order[0]]
    ranking = []
    for i in order:
        fr = results[i]
        d = np.asarray(fr.cv_errors) ** 2 - np.asarray(best.cv_errors) ** 2
        if fr is best or np.allclose(d, 0.0):
            p_w = 1.0
        else:
            # One-sided Wilcoxon (SciPy auto) signed-rank test (Wilcoxon, 1945) that this
            # family's out-of-fold squared errors exceed the best family's.
            p_w = float(stats.wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue)
        ranking.append({"family": fr.family, "cv_rmse_log": fr.cv_rmse,
                        "rmse_ratio_vs_best": fr.cv_rmse / best.cv_rmse if best.cv_rmse > 0 else float("nan"),
                        "wilcoxon_p_vs_best": p_w, "separable_from_best": bool(p_w < 0.05),
                        "reset_p": fr.reset_p, "signs_ok": fr.signs_ok,
                        "certified": list(fr.screen.certified)})

    need: dict = {}
    if verdict:
        for fr, fam in zip(results, families):
            plan = {}
            basis = {}
            for s in fam.species:
                if s in fr.screen.certified:
                    continue
                k_hat = fr.fit_full["K"].get(s, 0.0)
                upper = fr.fit_full["ci95_K"].get(s, [0.0, 0.0])[1]
                if k_hat > 1e-10:
                    plan[s], basis[s] = k_hat, "fitted constant"
                elif upper > 1e-10:
                    plan[s], basis[s] = upper, "upper 95% confidence limit (largest term these data allow)"
            if plan:
                need[fr.family] = _runs_needed(Pd, r, fam, plan, basis, gate=fr.screen.gate, q=q,
                                               correction=correction, power=power, reps=verdict_reps,
                                               grid=verdict_grid, random_state=random_state)

    lines = [f"{len(r)} runs; species screen at FDR {q:g} ({correction.upper()})."]
    for fr in results:
        s = fr.screen
        cert = ", ".join(s.certified) if s.certified else "none (refusal)"
        lines.append(f"[{fr.family}] gate={s.gate}; certified: {cert}; "
                     f"max |corr| between terms {s.design['max_abs_corr']:.2f}.")
        for sp, info in need.get(fr.family, {}).items():
            lines.append(f"    {sp}: not certified; {info['statement']}")
    tied = [rk["family"] for rk in ranking if not rk["separable_from_best"]]
    if len(tied) > 1:
        lines.append(f"Families not separable by cross-validated prediction of log r: {', '.join(tied)}.")
    else:
        lines.append(f"Best family by cross-validated prediction of log r: {ranking[0]['family']}.")
    return RateFormReport(n_runs=len(r), q=q, families=results, ranking=ranking, verdict=lines,
                          runs_needed=need)


# --------------------------------------------------------------------------- #
# Grammar search for undeclared terms
# --------------------------------------------------------------------------- #


HW_UNARY = ("sqrt",)
HW_BINARY = ("mul", "div")


def discover_terms(P, rate, family: Family, gate: str = "conditional", q: float = 0.1,
                   max_depth: int = 2, beam_width: int = 30, max_features: int | None = None,
                   species: Sequence[str] | None = None, random_state: int | None = 0,
                   parsimony: str | None = None, fitted_ops: Sequence[str] = (),
                   input_test: bool | str = False) -> dict:
    """beamfeat search over Hougen–Watson monomials on the family's transformed target.

    Candidate terms are products and ratios of partial pressures and their
    square roots (the monomials that quasi-equilibrated surface intermediates
    contribute to a Hougen–Watson denominator). Units are attached so that
    only dimensionally consistent expressions are built, and ``fitted_ops``
    defaults to ``()`` so the search stays within the pure monomial grammar
    rather than introducing shifted/parametric operators. Pass
    ``input_test=True`` or ``input_test="equation"`` to invoke beamfeat 0.9.0's
    input permutation test against rider variables.
    """
    Pd = _as_pressures(P)
    names = list(species or family.species)
    X = pd.DataFrame({s: Pd[s] for s in names})
    y = family.transform(Pd, rate)
    n_select = len(y) // 2
    if max_features is None:
        max_features = int(max(2, min(10, n_select // 4)))
    if gate == "conditional":
        selector = FreedmanLaneSelector(target_fdr=q, random_state=random_state)
    else:
        selector = "permutation"
    eff_parsimony = "forward" if (input_test == "equation" and parsimony is None) else parsimony
    model = BeamFeatRegressor(max_depth=max_depth, beam_width=beam_width, max_features=max_features,
                              unary_ops=HW_UNARY, binary_ops=HW_BINARY, fitted_ops=tuple(fitted_ops),
                              selector=selector, target_fdr=q, units={s: "bar" for s in names},
                              parsimony=eff_parsimony, input_test=input_test,
                              random_state=random_state)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    return {
        "family": family.name, "gate": gate, "q": q, "input_test": input_test,
        "certified": [row["formula"] for row in (model.selection_report_ or []) if row["screened"]],
        "printed": list(model.feature_formulas_),
        "equation": model.equation(precision=4),
        "fdr_controlled": model.fdr_controlled_, "fdr_scope": model.fdr_scope_,
        "selection_report": model.selection_report_,
        "input_report": model.input_report_,
        "input_test_equation": model.input_test_equation_,
        "warnings": [str(w.message) for w in caught],
    }
