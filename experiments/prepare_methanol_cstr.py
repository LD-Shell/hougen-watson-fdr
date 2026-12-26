"""Prepare the 140 CSTR runs of the Slotboom et al. (2020) dataset (data of Seidel et al. 2018).

Reads data/raw/methanol_slotboom2020_mendeley/Data_Methanol_Kinetics.csv (as
downloaded, Mendeley Data doi:10.17632/fxwg9nbz2z.1, CC BY 4.0), keeps the rows
with Reactor == 1 (gradientless micro-Berty CSTR, BASF S3-86), and derives:

  p_i       partial pressure in the reactor, outlet mole fraction x total pressure (bar)
  rW_MeOH   methanol formed, F_in * gamma * y_MeOH,out (mol/min). phiV is the
            inlet volume flow at 293.15 K and 1e5 Pa (Slotboom et al. 2020), so
            F_in = 1e5 * phiV[mL/min] * 1e-6 / (R * 293.15). The catalyst mass is
            not given for these rows, so this is the rate times the catalyst mass;
            a constant mass cancels in the screen.
  beta_CO2  approach to equilibrium of CO2 + 3 H2 = CH3OH + H2O,
            p_H2O p_MeOH / (K1 p_H2^3 p_CO2), log10 K1 = 3066/T - 10.592 (bar^-2)
  beta_CO   approach to equilibrium of CO + 2 H2 = CH3OH,
            p_MeOH / (K2 p_CO p_H2^2), log10 K2 = 5139/T - 12.621 (bar^-2),
            K2 = K1 K3 from the two expressions of Graaf et al. (1986) quoted by
            Vanden Bussche and Froment (1996), p. 5.
Writes data/processed/methanol_seidel2018_cstr.csv and updates the checksums in
data/provenance/methanol_seidel2018_cstr.json.

Usage: python experiments/prepare_methanol_cstr.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "methanol_slotboom2020_mendeley" / "Data_Methanol_Kinetics.csv"
OUT = ROOT / "data" / "processed" / "methanol_seidel2018_cstr.csv"
PROV = ROOT / "data" / "provenance" / "methanol_seidel2018_cstr.json"
R_GAS = 8.314462618


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    df = pd.read_csv(RAW)
    c = df[df["Reactor"] == 1].copy()
    TK = c["T"] + 273.15
    out = pd.DataFrame({"run": c["No"].astype(int), "T_C": c["T"], "P_bar": c["P"], "phiV_mL_min": c["phiV"],
                        "tos_d": c["tet0"], "gamma": c["gamma"]})
    for s in ("CO2", "CO", "H2", "N2"):
        out[f"{s}_in_molpct"] = c[f"{s}_in"]
    for s in ("CO2", "CO", "H2", "MeOH", "H2O", "N2"):
        out[f"{s}_out_molpct"] = c[f"{s}_out"]
    for s in ("CO2", "CO", "H2", "MeOH", "H2O"):
        out[f"P_{s}"] = c[f"{s}_out"] / 100.0 * c["P"]
    F_in = 1e5 * c["phiV"] * 1e-6 / (R_GAS * 293.15)
    out["rW_MeOH_mol_min"] = F_in * c["gamma"] * c["MeOH_out"] / 100.0
    K1 = 10.0 ** (3066.0 / TK - 10.592)
    K2 = 10.0 ** (5139.0 / TK - 12.621)
    out["beta_CO2"] = out["P_H2O"] * out["P_MeOH"] / (K1 * out["P_H2"] ** 3 * out["P_CO2"])
    out["beta_CO"] = out["P_MeOH"] / (K2 * out["P_CO"] * out["P_H2"] ** 2)
    header = ("# CSTR runs (Reactor == 1, rows 1-140) of Slotboom et al. (2020), Mendeley Data doi:10.17632/fxwg9nbz2z.1 (CC BY 4.0);\n"
              "# experimental data of Seidel et al. (2018), Chem. Eng. Sci. 175, 130-138, BASF S3-86 Cu/ZnO/Al2O3. Derived by experiments/prepare_methanol_cstr.py.\n"
              "# Units: T_C degC; P_bar and P_<species> bar; phiV_mL_min mL/min at 293.15 K, 1e5 Pa; tos_d days on stream; rW_MeOH_mol_min mol/min (rate x catalyst mass).\n")
    OUT.write_text(header + out.to_csv(index=False, float_format="%.10g"))
    prov = json.loads(PROV.read_text())
    prov["raw_files"] = [{"path": str(RAW.relative_to(ROOT)), "sha256": sha(RAW)}]
    prov["processed_file"] = {"path": str(OUT.relative_to(ROOT)), "sha256": sha(OUT)}
    prov["n_runs"] = int(len(out))
    PROV.write_text(json.dumps(prov, indent=1))
    print(f"{len(out)} runs written; temperatures {sorted(out['T_C'].unique())}")


if __name__ == "__main__":
    main()
