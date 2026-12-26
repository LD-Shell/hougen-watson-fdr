"""Hougen–Watson rate-law families and the transforms that linearise them.

A family fixes the numerator (driving force) and the exponent of the
adsorption term, and declares which species are candidates for that term and
in which form (molecular, ``K_i P_i``; dissociative, ``sqrt(K_i P_i)``)::

    r = A * D(P) / (1 + sum_i K_i g_i(P_i)) ** n

Dividing the driving force by the rate and taking the n-th root gives the
transformed target

    y_F = (D(P) / r) ** (1 / n) = A**(-1/n) * (1 + sum_i K_i g_i(P_i)),

which is affine in the candidate terms ``g_i(P_i)``. This linearisation is the
classical one (Yang and Hougen, 1950); the screen built on it asks which terms
carry a non-zero coefficient. The dissociative form is written here as
``K_i sqrt(P_i)``, i.e. the square root of the equilibrium constant is
absorbed into ``K_i``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

Pressures = Mapping[str, np.ndarray]

FORMS = ("molecular", "dissociative")


def _term(values: np.ndarray, form: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if form == "molecular":
        return values
    if form == "dissociative":
        if np.any(values < 0):
            raise ValueError("dissociative term needs non-negative partial pressures")
        return np.sqrt(values)
    raise ValueError(f"unknown term form {form!r}; choose from {FORMS}")


@dataclass(frozen=True)
class Family:
    """One Hougen–Watson family.

    Attributes:
        name: Short label used in tables.
        driving_force: Callable returning the numerator ``D(P)`` up to a
            constant, e.g. ``P_A * P_B`` or ``P_A - P_C / K_eq``.
        exponent: Power ``n`` of the adsorption term (1 single-site, 2 dual-site).
        term_forms: Candidate species for the adsorption term and their form,
            ``"molecular"`` or ``"dissociative"``. Order is preserved.
        numerator_species: Species appearing in ``D(P)``; recorded so the
            report can say which species were divided out of the target.
        description: One line for reports.
    """

    name: str
    driving_force: Callable[[Pressures], np.ndarray]
    exponent: int
    term_forms: Mapping[str, str]
    numerator_species: tuple[str, ...] = ()
    description: str = ""
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if self.exponent < 1:
            raise ValueError("exponent must be a positive integer")
        for species, form in self.term_forms.items():
            if form not in FORMS:
                raise ValueError(f"{species}: unknown form {form!r}")

    @property
    def species(self) -> tuple[str, ...]:
        return tuple(self.term_forms)

    def term_name(self, species: str) -> str:
        form = self.term_forms[species]
        return species if form == "molecular" else f"sqrt({species})"

    def terms(self, P: Pressures) -> np.ndarray:
        """Matrix of candidate terms ``g_i(P_i)``, one column per species."""
        columns = [_term(P[s], self.term_forms[s]) for s in self.species]
        return np.column_stack(columns) if columns else np.empty((len(next(iter(P.values()))), 0))

    def transform(self, P: Pressures, rate: np.ndarray) -> np.ndarray:
        """Transformed target ``(D / r) ** (1 / n)``."""
        D = np.asarray(self.driving_force(P), dtype=np.float64)
        r = np.asarray(rate, dtype=np.float64)
        ratio = D / r
        if not np.all(np.isfinite(ratio)) or np.any(ratio <= 0):
            raise ValueError(
                f"{self.name}: driving force over rate must be finite and positive in every run; "
                "check signs (reversible driving forces) and zero rates"
            )
        return ratio ** (1.0 / self.exponent)

    def rate(self, P: Pressures, A: float, K: Mapping[str, float]) -> np.ndarray:
        """Forward model: ``A * D / (1 + sum K_i g_i) ** n``; species absent from K have K = 0."""
        D = np.asarray(self.driving_force(P), dtype=np.float64)
        denominator = np.ones_like(D)
        for s in self.species:
            k = float(K.get(s, 0.0))
            if k:
                denominator = denominator + k * _term(P[s], self.term_forms[s])
        return A * D / denominator**self.exponent

    def with_forms(self, name: str | None = None, **forms: str) -> Family:
        """Copy with some species' term forms changed (e.g. H2 dissociative)."""
        merged = dict(self.term_forms)
        merged.update(forms)
        return Family(
            name=name or self.name,
            driving_force=self.driving_force,
            exponent=self.exponent,
            term_forms=merged,
            numerator_species=self.numerator_species,
            description=self.description,
            meta=dict(self.meta),
        )


# --------------------------------------------------------------------------- #
# Constructors for the common families
# --------------------------------------------------------------------------- #


def _forms(species: Sequence[str], dissociative: Sequence[str]) -> dict[str, str]:
    return {s: ("dissociative" if s in dissociative else "molecular") for s in species}


def single_site(reactant: str, species: Sequence[str], dissociative: Sequence[str] = (),
                name: str | None = None) -> Family:
    """``r = A P_a / (1 + sum K_i g_i)``: unimolecular surface reaction on one site."""
    return Family(
        name=name or f"single-site({reactant})",
        driving_force=lambda P, a=reactant: np.asarray(P[a], dtype=np.float64),
        exponent=1,
        term_forms=_forms(species, dissociative),
        numerator_species=(reactant,),
        description=f"single-site surface reaction of {reactant}",
    )


def dual_site(a: str, b: str, species: Sequence[str], dissociative: Sequence[str] = (),
              name: str | None = None) -> Family:
    """``r = A P_a P_b / (1 + sum K_i g_i)^2``: Langmuir–Hinshelwood, two adjacent sites."""
    return Family(
        name=name or f"dual-site({a},{b})",
        driving_force=lambda P, a=a, b=b: np.asarray(P[a], dtype=np.float64) * np.asarray(P[b], dtype=np.float64),
        exponent=2,
        term_forms=_forms(species, dissociative),
        numerator_species=(a, b),
        description=f"Langmuir–Hinshelwood dual-site reaction of {a} and {b}",
    )


def eley_rideal(adsorbed: str, gas: str, species: Sequence[str], dissociative: Sequence[str] = (),
                name: str | None = None) -> Family:
    """``r = A P_a P_b / (1 + sum K_i g_i)``: adsorbed ``a`` reacts with gas-phase ``b``."""
    return Family(
        name=name or f"Eley-Rideal({adsorbed}*,{gas})",
        driving_force=lambda P, a=adsorbed, b=gas: np.asarray(P[a], dtype=np.float64) * np.asarray(P[b], dtype=np.float64),
        exponent=1,
        term_forms=_forms(species, dissociative),
        numerator_species=(adsorbed, gas),
        description=f"adsorbed {adsorbed} reacting with gas-phase {gas}",
    )


def custom(name: str, driving_force: Callable[[Pressures], np.ndarray], exponent: int,
           term_forms: Mapping[str, str], numerator_species: Sequence[str] = (),
           description: str = "") -> Family:
    """Any other family: supply the driving force, exponent and term forms."""
    return Family(name=name, driving_force=driving_force, exponent=int(exponent),
                  term_forms=dict(term_forms), numerator_species=tuple(numerator_species),
                  description=description)
