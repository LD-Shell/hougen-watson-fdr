"""Walk through one simulated 12 + 12 campaign from Figure 4 and Table 2.

Example: python study/evidence/worked_example.py
Figure 2 shows the pressures of replicate 0. Use --replicate 0..9999 to inspect
another paired experiment.
A single experiment illustrates the calculation. It cannot estimate power or FDR.
"""

import argparse

import design as study
import direction
import numpy as np
import pressure_check
from scipy.stats import false_discovery_control

DELTA = 0.25
SIGMA = 0.10


def designs(rng, replicate):
    """Generate the design alternatives before drawing any rate errors."""
    arms = study.allocate(rng)
    initial = arms["coupled"][:12]
    assert pressure_check.rank(initial) == 5
    k = study.cell_seed("fixed-pressure-order", DELTA, SIGMA, replicate)
    extra = np.random.default_rng(k).permutation(pressure_check.VERTICES)
    assert pressure_check.rank(extra) == 4
    arms["fixed"] = np.vstack([initial, extra])
    for x in arms.values():
        np.testing.assert_array_equal(x[:12], initial)
        assert pressure_check.rank(x) == 5
    return arms


def report(replicate):
    seed = study.cell_seed(study.SEEDLABEL, DELTA, SIGMA, replicate)
    rng = np.random.default_rng(seed)
    arms = designs(rng, replicate)
    # As in the archived study, all branches share rate errors and permutations.
    error = np.exp(SIGMA * rng.standard_normal(24))
    shuffle = int(rng.integers(0, 2**31 - 1))
    constants = {s: d / 0.9 for s, d in zip(study.SPECIES, (1.0, 1.0, DELTA, 0.0)) if d > 0}
    family = study.FAMILY
    outlet = study.mapping(study.targets())
    reference = family.rate(outlet, study.A_TRUE, constants)
    print(f"Simulated replicate {replicate}. Weak inhibition, m = 2 and log rate SD = 0.10.")
    print("Pressures are displayed in kPa. Calculations use bar (100 kPa).")
    print("The 170 kPa block has rank 4. All complete designs have rank 5.")
    print("W50/W* and W80/W* compare fitted and true mass at 50% and 80% conversion.")
    print("BY is the primary two-sided conditional test. The full equation fits ABCD.")

    print("BY p(C) uses all 24 runs. Total pressure is reported for the 12 additional runs.")
    print()
    print("Additional runs   Total (kPa)  BY p(C)  Fit     Terms   W50/W*   W80/W*")
    for arm, x in arms.items():
        # Use the observed rates once, after observing all 24 runs.
        p = study.mapping(x)
        rates = family.rate(p, study.A_TRUE, constants) * error
        fit, sets, _ = study.supports(p, rates, shuffle, tuple(constants))
        assert all(f.converged for f in fit.values())
        decision = direction.compare(family.terms(p), family.transform(p, rates), shuffle)
        p_raw = np.array(decision[4:8]) / (direction.B + 1)
        qvals = false_discovery_control(p_raw, method="by")
        assert decision[0] == "".join(s[-1] for s in sets["FL_BY"])
        assert (qvals[2] <= 0.1) == ("P_C" in sets["FL_BY"])
        total = 100 * x[12:].sum(axis=1)
        limits = f"{min(total):.1f}-{max(total):.1f}" if np.ptp(total) > 1e-8 else f"{total[0]:.1f}"
        code = {
            "repeat": "Replication",
            "coupled": "Correlated",
            "independent": "Independent C",
            "greedy_D": "Sequential D",
            "fixed": "Fixed pressure",
        }[arm]
        for label, method in (("BY", "FL_BY"), ("BIC", "BIC"), ("Full", "full")):
            terms = sets[method]
            w50, w80 = reference / fit[terms].predict(family, outlet)
            chosen = "".join(s[-1] for s in terms) or "none"
            left = f"{code:17} {limits:>11}  {qvals[2]:7.4f}" if method == "FL_BY" else " " * 38
            print(f"{left}  {label:7} {chosen:5}  {w50:7.4f}  {w80:7.4f}")
    print("\nFor selection frequencies and median errors over 10,000 replicates see Table 2.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replicate", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.replicate < study.REPS:
        p.error(f"replicate must lie between 0 and {study.REPS - 1}")
    report(args.replicate)
