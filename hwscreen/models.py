"""Published kinetic models used as simulation truth, with their sources.

Vanden Bussche and Froment (1996)
    K. M. Vanden Bussche and G. F. Froment, "A steady-state kinetic model for
    methanol synthesis and the water gas shift reaction on a commercial
    Cu/ZnO/Al2O3 catalyst", J. Catal. 161 (1996) 1-10, doi:10.1006/jcat.1996.0156.
    Rate of methanol formation, Eq. [3] (p. 6), pressures in bar, rate in
    mol kg_cat^-1 s^-1:

        r = k_a p_CO2 p_H2 [1 - p_H2O p_MeOH / (K1* p_H2^3 p_CO2)] / D^3
        D = 1 + K_r p_H2O / p_H2 + sqrt(K_H2) sqrt(p_H2) + K_H2O p_H2O

    with the Arrhenius/van 't Hoff constants of Table 2 (p. 6), A exp(B / RT):
        sqrt(K_H2)                      A = 0.499,     B = 17 197 J/mol   (bar^-1/2)
        K_H2O                           A = 6.62e-11,  B = 124 119 J/mol  (bar^-1)
        K_H2O / (K8 K9 K_H2)  (= K_r)   A = 3453.38,   B = 0                 (-)
        k'5a K'2 K3 K4 K_H2   (= k_a)   A = 1.07,      B = 36 696 J/mol   (mol kg^-1 s^-1 bar^-2)
    and the equilibrium constant taken by the authors from Graaf et al. (1986):
        log10 K1* = 3066 / T - 10.592   (bar^-2)
    The 276 experiments behind the fit are not public (footnote 3, p. 5).
"""

from __future__ import annotations

import numpy as np

from hwscreen.families import Family, custom

R_GAS = 8.314462618  # J mol^-1 K^-1 (CODATA 2018 exact value)

VBF_TABLE2 = {
    "sqrt_KH2": (0.499, 17197.0),
    "KH2O": (6.62e-11, 124119.0),
    "Kr": (3453.38, 0.0),
    "ka": (1.07, 36696.0),
}
VBF_SOURCE = ("Vanden Bussche, K. M. and Froment, G. F. (1996) J. Catal. 161, 1-10, "
              "doi:10.1006/jcat.1996.0156; Eq. [3] and Table 2, p. 6")


def vbf_constants(T: float) -> dict:
    """Constants of the VBF methanol rate at temperature T (K)."""
    c = {k: a * np.exp(b / (R_GAS * T)) for k, (a, b) in VBF_TABLE2.items()}
    c["K1_eq"] = 10.0 ** (3066.0 / T - 10.592)
    c["T"] = T
    return c


def vbf_driving_force(P, T: float) -> np.ndarray:
    c = vbf_constants(T)
    approach = P["P_H2O"] * P["P_MeOH"] / (c["K1_eq"] * P["P_H2"] ** 3 * P["P_CO2"])
    return P["P_CO2"] * P["P_H2"] * (1.0 - approach)


def vbf_rate(P, T: float) -> np.ndarray:
    """Methanol formation rate of VBF (1996), Eq. [3], mol kg^-1 s^-1."""
    c = vbf_constants(T)
    D = (1.0 + c["Kr"] * P["P_H2O"] / P["P_H2"] + c["sqrt_KH2"] * np.sqrt(P["P_H2"])
         + c["KH2O"] * P["P_H2O"])
    return c["ka"] * vbf_driving_force(P, T) / D**3


def vbf_family(T: float, candidates=("P_H2", "P_H2O", "P_CO2", "P_CO", "P_MeOH"),
               dissociative=("P_H2",)) -> Family:
    """The VBF numerator and exponent, with chosen candidate species for the denominator."""
    forms = {s: ("dissociative" if s in dissociative else "molecular") for s in candidates}
    fam = custom(f"VBF-type (n = 3, T = {T:g} K)", lambda P, T=T: vbf_driving_force(P, T), 3, forms,
                 numerator_species=("P_CO2", "P_H2", "P_H2O", "P_MeOH"),
                 description="CO2 hydrogenation numerator of Vanden Bussche and Froment (1996), cubed adsorption term")
    return fam
