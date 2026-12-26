"""Paired 12 + 12 differential-rate design benchmark and CSTR mass error.

See DESIGN.md. The estimator and test are imported without changes from the
original evidence base. All branches are fixed before seeing response values.
This run has 10,000 replicates and new seeds. It replaces the 1,000 replicates
of the first version. scenarios.py uses the function paired() for other rate laws,
correlations and adsorption strengths.
"""
import argparse
import csv
import gzip
import itertools
import json
import os
import sys
import time
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("HW_BASE", HERE.parents[1])).resolve()
sys.path[:0] = [str(BASE), str(BASE / "experiments")]

from common import cell_seed, environment
from exp_calibration import A_TRUE, FAMILY, RANGES, SPECIES, make_design
from hwscreen.estimate import fit_hw
from hwscreen.selectors import FreedmanLaneSelector, by_select
from hwscreen.simulate import strength_to_K
from beamfeat.selection import PermutationSelector
import numpy as np
from scipy import stats

N = 12
B = 2000
REPS = 10_000
SIGMAS = (0.05, 0.1)
DELTAS = (0., 0.25, 1.)
ARMS = ("repeat", "coupled", "independent", "greedy_D")
SUBSETS = [c for n in range(5) for c in itertools.combinations(SPECIES, n)]
METHODS = ("FL_BY", "AIC", "BIC", "marginal_BY", "HC3_t_BY", "full", "known")
CORNERS = np.asarray(list(itertools.product((0.1, 1.0), repeat=4)))
OUT = HERE / "results"
SEEDLABEL = "hw-cace-12plus12-v2"
RHO = 0.95

def targets():
    x = np.array([.5, .8])
    return np.array([2-2*x, 2-2*x, 2*x, np.ones(2)]).T * (1.7/(5-2*x))[:, None]

def mapping(X):
    return {s: X[:, j] for j, s in enumerate(SPECIES)}

def greedy(X, count=N):
    """Greedy determinant increases via the matrix determinant lemma."""
    Z = np.column_stack((np.ones(len(X)), X))
    C = np.column_stack((np.ones(len(CORNERS)), CORNERS))
    info = Z.T @ Z
    indices = []
    for _ in range(count):
        gain = np.sum(C * np.linalg.solve(info, C.T).T, axis=1)
        # deterministic lexicographic ties
        j = np.flatnonzero(gain >= gain.max() - 1.e-12)[0]
        indices.append(j)
        info += np.outer(C[j], C[j])
    return CORNERS[indices]

def allocate(rng, rho=RHO):
    first = make_design(f"coupled_{rho}", N, rng).to_numpy()
    new = make_design(f"coupled_{rho}", N, rng).to_numpy()
    independent = new.copy()
    independent[:, 2] = rng.uniform(0.1, 1., N)
    return {k: np.vstack([first, add]) for k, add in
            zip(ARMS, (first, new, independent, greedy(first)))}

def supports(p, r, seed, truth, family=FAMILY):
    G = family.terms(p)
    y = family.transform(p, r)
    def positions(pvals):
        return tuple(SPECIES[j] for j in by_select(pvals, .10))
    params = dict(random_state=seed, target_fdr=.1, correction="by", n_permutations=B)
    fl = FreedmanLaneSelector(**params).select(G,y)
    marg = PermutationSelector(**params).select(G,y)
    # Same coefficient and HC3 covariance, but referenced to Student's t.
    Z = np.column_stack([np.ones(len(y)), G])
    left = np.linalg.pinv(Z)
    beta = left @ y
    h = (Z * left.T).sum(axis=1)
    assert max(h) < 1-1.e-12
    se = np.sqrt((left**2) @ (((y-Z@beta)/(1.-h))**2))
    p_t = 2 * stats.t.sf(np.abs(beta[1:]/se[1:]), len(y)-len(beta))
    fits = {s: fit_hw(p, r, family, s) for s in SUBSETS}
    valid = [s for s in SUBSETS if not any(fits[s].at_bound.values())]
    def choose(criterion):
        best = min(getattr(fits[s], criterion) for s in valid)
        return next(s for s in valid if getattr(fits[s], criterion) <= best + 1e-12)
    decisions = (positions(fl.p_values), choose("aic"), choose("bic"),
                 positions(marg.p_values), positions(p_t), SPECIES, truth)
    return fits, dict(zip(METHODS, decisions)), dict(zip(SPECIES, beta[1:]))

def paired(rng, strengths, sigma, family=FAMILY, rho=RHO):
    """Apply every rule to the four designs, which share initial runs and errors.

    strengths holds the product of each adsorption constant and the pressure
    range of 0.9 bar, in the order of SPECIES. Power is undefined when no
    species adsorbs.
    """
    arms = allocate(rng, rho)
    noise = np.exp(sigma*rng.standard_normal(2*N))
    perm_seed = int(rng.integers(0, 2**31 - 1))
    K = {s: strength_to_K(d, *RANGES[s]) for s, d in zip(SPECIES, strengths) if d>0}
    truth = tuple(K)
    test = mapping(targets())
    true_rates = family.rate(test, A_TRUE, K)
    rows = []
    for arm, X in arms.items():
        p = mapping(X)
        r = family.rate(p,A_TRUE,K)*noise
        fits, choices, beta = supports(p,r,perm_seed,truth,family)
        fit_failures = sum(int(not f.converged) for f in fits.values())
        corr = np.corrcoef(X[:,0], X[:,2])[0,1]
        for method, selected in choices.items():
            fit = fits[selected]
            ratio = true_rates/fit.predict(family,test)
            assert np.all(np.isfinite(ratio)) and min(ratio)>0
            hits = len(set(selected) & set(truth))
            rows.append(dict(design=arm,
                             method=method, terms="".join(s[-1] for s in selected),
                             corr_AC=corr, FDP=(len(selected)-hits)/max(1,len(selected)),
                             power=hits/len(truth) if truth else float("nan"),
                             exact=int(set(selected)==set(truth)),
                             selected_C=int("P_C" in selected), neg=int(any(beta[s]<0 for s in selected)),
                             bound=int(any(fit.at_bound.values())), ok=int(fit.converged),
                             failures=fit_failures, ratio50=ratio[0], ratio80=ratio[1]))
    return rows

def one(delta, sigma, rep):
    rng = np.random.default_rng(cell_seed(SEEDLABEL, delta, sigma, rep))
    return [dict(delta_C=delta, sigma=sigma, rep=rep, **row)
            for row in paired(rng, (1,1,delta,0), sigma)]

def chunk(job):
    delta, sigma, start, stop = job
    return [r for i in range(start,stop) for r in one(delta,sigma,i)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output",type=Path,default=OUT)
    args = parser.parse_args()
    reps = 2 if args.smoke else REPS
    stem = "smoke" if args.smoke else "design"
    start_time = time.monotonic()
    args.output.mkdir(exist_ok=True,parents=True)
    groups = [(d,s,i,min(i+10,reps)) for d in DELTAS for s in SIGMAS for i in range(0,reps,10)]
    tmp = args.output/(stem+".tmp.csv.gz")
    count = errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool, gzip.open(tmp, "wt", newline="") as f:
        for i, rows in enumerate(pool.map(chunk, groups), start=1):
            if not count:
                writer = csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            count += len(rows)
            errors += sum(row["failures"] for row in rows if row["method"]=="full")
            if i==1 or i%200 == 0 or i==len(groups):
                print(f"{i}/{len(groups)} chunks in {time.monotonic()-start_time:.1f} s, {errors} failed fits",
                      flush=True)
    assert count == len(DELTAS)*len(SIGMAS)*len(ARMS)*len(METHODS)*reps
    tmp.replace(args.output/(stem+"_records.csv.gz"))
    info = dict(environment=environment(), seed=SEEDLABEL, reps=reps, permutations=B, noise=SIGMAS,
                delta_C=DELTAS, new_runs=N, initial_runs=N, arms=ARMS, methods=METHODS, records=count,
                failed_fits=errors, target_bar=targets().tolist(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/(stem+"_config.json")).write_text(json.dumps(info,indent=2)+"\n")

if __name__ == "__main__":
    main()
