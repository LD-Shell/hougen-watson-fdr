"""Shared machinery for the experiments: methods, metrics, seeding and result files."""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import platform
import sys
import time
import warnings
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

# Silence per-replicate collinearity logger spam from beamfeat.selection;
# messages remain recorded in SelectionResult.warnings_raised.
logging.getLogger("beamfeat.selection").setLevel(logging.ERROR)

import numpy as np
from beamfeat.selection import PermutationSelector
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hwscreen.baselines import forward_nogate, lasso_cv  # noqa: E402
from hwscreen.estimate import fit_hw  # noqa: E402
from hwscreen.selectors import FreedmanLaneSelector, bh_select, by_select  # noqa: E402

RESULTS = ROOT / "results"
METHODS = ["FDR marginal (BY)", "FDR marginal (BH)", "FDR conditional (BY)", "FDR conditional (BH)",
           "AIC", "AICc", "BIC", "Wald t-test", "Lasso-CV", "No gate (forward)"]


def cell_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:12], 16)


def environment() -> dict:
    import beamfeat
    import pandas
    import scipy
    import sklearn
    return {"python": platform.python_version(), "platform": platform.platform(),
            "beamfeat": beamfeat.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "pandas": pandas.__version__}


def script_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_result(name: str, payload: dict, script: str) -> Path:
    RESULTS.mkdir(exist_ok=True)
    payload = {"experiment": name, "script": str(Path(script).relative_to(ROOT)),
               "script_sha256": script_hash(script), "environment": environment(),
               "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **payload}
    out = RESULTS / f"{name}.json"
    out.write_text(json.dumps(payload, indent=1, default=_json_default))
    return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def run_all_methods(P: dict, r: np.ndarray, family, q: float = 0.1, seed: int = 0,
                    n_permutations: int = 2000, subset_starts: str = "multi") -> dict:
    """Species reported by every method on one dataset."""
    out = {}
    y = family.transform(P, r)
    G = family.terms(P)
    species = family.species
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        marg = PermutationSelector(target_fdr=q, random_state=seed, n_permutations=n_permutations,
                                   correction="by").select(G, y)
        out["FDR marginal (BY)"] = tuple(species[i] for i in by_select(marg.p_values, q))
        out["FDR marginal (BH)"] = tuple(species[i] for i in bh_select(marg.p_values, q))
        cond = FreedmanLaneSelector(target_fdr=q, random_state=seed, n_permutations=n_permutations,
                                    correction="by").select(G, y)
        out["FDR conditional (BY)"] = tuple(species[i] for i in by_select(cond.p_values, q))
        out["FDR conditional (BH)"] = tuple(species[i] for i in bh_select(cond.p_values, q))

        best = {"aic": (np.inf, ()), "aicc": (np.inf, ()), "bic": (np.inf, ())}
        full = None
        for size in range(len(species) + 1):
            for subset in itertools.combinations(species, size):
                if size == len(species):
                    fit = fit_hw(P, r, family, subset, starts="multi")
                    full = fit
                else:
                    fit = fit_hw(P, r, family, subset, starts=subset_starts)
                if any(fit.at_bound.values()):
                    continue
                for crit in best:
                    value = getattr(fit, crit)
                    if value < best[crit][0] - 1e-12:
                        best[crit] = (value, subset)
        out["AIC"], out["AICc"], out["BIC"] = best["aic"][1], best["aicc"][1], best["bic"][1]
        dof = max(full.n - full.n_params, 1)
        crit = stats.t.ppf(0.975, dof)
        out["Wald t-test"] = tuple(s for s in species if full.K[s] > 0 and not full.at_bound[s]
                                   and full.se_K[s] > 0 and full.K[s] / full.se_K[s] > crit)
        out["Lasso-CV"] = lasso_cv(P, r, family, random_state=seed)["selected"]
        out["No gate (forward)"] = forward_nogate(P, r, family)["selected"]
    return out


def score(selected: tuple, truth: set, species: tuple) -> dict:
    sel = set(selected)
    V = len(sel - truth)
    R = len(sel)
    return {"V": V, "R": R, "FDP": V / R if R else 0.0,
            "power": len(sel & truth) / len(truth) if truth else float("nan"),
            "exact": sel == truth, "refused": R == 0, "any_false": V > 0}


def summarise(records: list[dict]) -> dict:
    """Means and Monte Carlo standard errors of the per-replicate metrics."""
    out = {}
    n = len(records)
    for key in ("FDP", "power", "exact", "refused", "any_false", "R", "V"):
        vals = np.array([float(rec[key]) for rec in records], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            out[key] = None
            continue
        out[key] = float(vals.mean())
        out[key + "_se"] = float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0
    out["n_reps"] = n
    return out


def run_cells(name: str, jobs: list, fn, workers: int, key=lambda job: job) -> list:
    """Run ``fn`` over ``jobs`` in a process pool with per-cell checkpoints.

    Each finished cell is written to results/partial/<name>/<sha>.json, so an
    interrupted run resumes where it stopped and a re-run with the same jobs
    recomputes nothing. Results are returned in the order of ``jobs``.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    folder = RESULTS / "partial" / name
    folder.mkdir(parents=True, exist_ok=True)

    def path_for(job):
        return folder / (hashlib.sha256(json.dumps(key(job), default=str).encode()).hexdigest()[:20] + ".json")

    results = {}
    todo = []
    for i, job in enumerate(jobs):
        p = path_for(job)
        if p.exists():
            results[i] = json.loads(p.read_text())["result"]
        else:
            todo.append(i)
    started = time.perf_counter()
    print(f"[{name}] {len(jobs)} cells, {len(jobs) - len(todo)} from checkpoints, {len(todo)} to run", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fn, jobs[i]): i for i in todo}
            for done, fut in enumerate(as_completed(futures), 1):
                i = futures[fut]
                res = fut.result()
                path_for(jobs[i]).write_text(json.dumps({"job": key(jobs[i]), "result": res}, default=_json_default))
                results[i] = res
                if done % max(1, len(todo) // 40) == 0 or done == len(todo):
                    elapsed = time.perf_counter() - started
                    print(f"[{name}] {done}/{len(todo)} cells, {elapsed:.0f}s elapsed, "
                          f"~{elapsed / done * (len(todo) - done):.0f}s to go", flush=True)
    return [results[i] for i in range(len(jobs))]
