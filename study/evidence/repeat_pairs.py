"""Audit the methanol repeat pairs before and after the equilibrium cutoff.

The saved table contains derived pair summaries and inclusion indicators.
Use --measured to compare every pair with restored source measurements.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import methanol
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/sensitivity/repeat_pairs.csv"
MATCH = ["T_C", "P_bar", "phiV_mL_min", "CO2_in_molpct", "CO_in_molpct", "H2_in_molpct"]


def measured():
    d, _ = methanol.load_dataset("methanol_seidel2018_cstr")
    assert len(d) == 140 and (d.beta_CO2 < 0.8).sum() == 100
    rows = []
    for _, block in d.sort_values("tos_d").groupby(MATCH):
        for a, b in combinations(block.itertuples(), 2):
            assert b.tos_d > a.tos_d
            rows.append(
                {
                    "first": int(a.run),
                    "later": int(b.run),
                    "temperature_C": int(a.T_C),
                    "hot_CO": bool(a.CO2_in_molpct < 0.5 and a.T_C >= 240),
                    "days_apart": b.tos_d - a.tos_d,
                    "change_pct": 100 * (b.rW_MeOH_mol_min / a.rW_MeOH_mol_min - 1),
                    "first_retained": bool(a.beta_CO2 < 0.8),
                    "later_retained": bool(b.beta_CO2 < 0.8),
                }
            )
    return pd.DataFrame(rows).sort_values(["first", "later"]).reset_index(drop=True)


def verify(use_data=False):
    pairs = pd.read_csv(OUT)
    if use_data:
        pd.testing.assert_frame_equal(pairs, measured(), rtol=1e-12, atol=1e-12)
    ref = json.loads((methanol.BASE / "results/case_methanol_measured.json").read_text())
    original = ref["repeated_conditions"]
    check = {tuple(r["runs"]): r for r in original["pairs"]}
    assert original["grouped_by"] == MATCH
    assert len(check) == len(pairs) == 14
    assert len(set(pairs["first"]) | set(pairs.later)) == 28
    for row in pairs.itertuples():
        old = check[row.first, row.later]
        assert old["T_C"] == row.temperature_C
        assert row.hot_CO == (old["feed"] == "CO only" and old["T_C"] >= 240)
        np.testing.assert_allclose(
            [old["change_pct"], old["days_apart"]],
            [row.change_pct, row.days_apart],
            rtol=1e-10,
            atol=1e-12,
        )
    kept = pairs.first_retained & pairs.later_retained
    assert kept.sum() == 10 and (pairs.change_pct < 0).sum() == 9
    assert pairs.hot_CO.sum() == 8 and (pairs.loc[pairs.hot_CO, "change_pct"] < 0).all()
    assert (kept & pairs.hot_CO).sum() == 5
    assert (pairs.loc[kept, "change_pct"] < 0).sum() == 6
    assert set(pairs.loc[kept & pairs.hot_CO, "temperature_C"]) == {240, 250}
    print("Repeat runs matched in 14 pairs, including 8 CO-only pairs at 240 to 260 C.")
    print("Both runs passed the equilibrium cutoff in 10 pairs, including 5 of those 8.")
    if use_data:
        print("Pair membership, rate changes and inclusion flags agree with the restored data.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use ordinary Python.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--generate", action="store_true", help="Regenerate using restored measured data."
    )
    p.add_argument("--measured", action="store_true", help="Also check the measured source.")
    a = p.parse_args()
    if a.generate:
        OUT.parent.mkdir(exist_ok=True)
        measured().to_csv(OUT, index=False, lineterminator="\n")
    verify(a.measured or a.generate)
