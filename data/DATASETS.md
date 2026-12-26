# Source register

The two external inputs for methanol and the textbook exercise are omitted from this distribution. See REPRODUCE.md for restoration. The provenance records describe the analysis files used in the original studies, including the checksums needed to restore them.

## Measured inputs and a textbook exercise

| name | system | runs | source (data) | link | licence as stated | checks |
|---|---|---|---|---|---|---|
| `fogler_p10_16b` | methylcyclohexane dehydrogenation, 0.3% Pt/Al2O3, differential reactor | 12 | Fogler (2016) *Elements of Chemical Reaction Engineering*, 5th ed., Table P10-16B, p. 489 (ISBN 978-0-13-388751-8); attributed there to Sinfelt, Hurwitz & Shulman (1960), whose Table I it does not reproduce (compared 2026-12-12), so it is treated as textbook data | original: https://doi.org/10.1021/j100839a054 | textbook table transcribed for research with citation; the book is not redistributed | double entry: typed values vs text extraction of the page, 36 of 36 fields agree |
| `carr1960_isomerization` | n-pentane isomerization over Pt, hydrogen present | 24 | Carr (1960) *Ind. Eng. Chem.* 52, 391; tabulated in Bates & Watts (1988) App. A1.5; R package NRAIA 0.9-8 | https://doi.org/10.1021/ie50605a025 ; https://cran.r-project.org/src/contrib/Archive/NRAIA/NRAIA_0.9-8.tar.gz | GPL (>= 2) (package) | three independent copies compared (NRAIA, forward 1.0.7, IPEC 1.1.2): 95/96 values identical in all three; run 15 hydrogen 305.0 psia in IPEC vs 305.7 in the other two; Carr's Table III gives 305.7 and equals the processed table in all 96 values (compared 2026-12-12); screen repeated with both values |
| `methanol_seidel2018_cstr` | methanol synthesis on BASF S3-86 Cu/ZnO/Al2O3, gradientless micro-Berty CSTR | 140 | Slotboom et al. (2020) dataset, rows 1-140 (Reactor = 1), experiments from the 2007 PhD thesis of B. Vollbrecht as used by Seidel et al. (2018) | dataset: https://doi.org/10.17632/fxwg9nbz2z.1 ; article: https://doi.org/10.1016/j.cej.2020.124181 ; original: https://doi.org/10.1016/j.ces.2017.09.043 | CC BY 4.0 (Mendeley); repository notes third-party content may need permission | SHA-256 of every file equals the hash published by the repository; rows 1-140 compared value by value with the Seidel et al. (2018) supplementary table (documented substitutions of zeros, renormalisation, all differences <= 0.014 mol%); derived quantities produced by `experiments/prepare_methanol_cstr.py` |

## Published models used as simulation truth

| name | model | source | link | check |
|---|---|---|---|---|
| VBF methanol rate | Eq. [3] and Table 2 (p. 6) | Vanden Bussche & Froment (1996) *J. Catal.* 161, 1-10 | https://doi.org/10.1006/jcat.1996.0156 | Table 2 constants evaluated at the paper's T_av = 501.57 K reproduce its Table 1 values (30.83 vs 30.82; 558.0 vs 558.17; 7094 vs 7070) |
| Equilibrium constants | log10 K1 = 3066/T - 10.592; log10 (1/K3) = -2073/T + 2.029 | Graaf et al. (1986) *Chem. Eng. Sci.* 41, 2883, as quoted by Vanden Bussche & Froment (1996), p. 5 | https://doi.org/10.1016/0009-2509(86)80019-7 | K2 = K1 K3 derived, log10 K2 = 5139/T - 12.621 |
| ADoK case studies | toluene hydrodealkylation, eqn (12): k_A = 2 M^-1 h^-1, K_B = 9 M^-1, K_C = 5 M^-1; N2O decomposition, eqn (14) with the stoichiometry of the authors' code: k_A = 2 M^-1 h^-1, k_B = 5 M^-1; isomerization, eqn (16): k_A..k_E = 7, 3, 4, 2, 6; published initial conditions of each | de Carvalho Servia et al. (2024) *Digital Discovery* 3, 954-968 | https://doi.org/10.1039/D3DD00212H | constants and initial conditions re-read from the version of record and the authors' repository |

## Synthetic data

The calibration, design-atlas, estimation and family-layer studies generate
their data in `experiments/` from seeds derived from each cell's parameters
(`common.cell_seed`); the
per-replicate selections are saved in `results/calibration_records.jsonl.gz`.
