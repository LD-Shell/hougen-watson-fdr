"""Exploratory check of coarse methanol water planning grids, using new seeds.

The original five-term model is deliberately unchanged. Rates are simulated,
at resampled *outlet* pressure vectors. The results do not specify feasible
feeds, an identified effect size or an actual experimental minimum.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import json
import os
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get("HW_BASE", HERE.parents[1])).resolve()
sys.path[:0]=[str(BASE),str(BASE/"experiments")]
from common import cell_seed
from hwscreen.io import load_dataset
from hwscreen.verdict import power_curve
from exp_case_methanol_measured import BETA_MAIN, ISOTHERMS, families_at, subset
from check_calibration import wilson

REPS=1000
CHUNK=25
OUT=HERE/"results"
SEED="cace-grid-sensitivity-v1"
def inputs():
    global table, fits
    table, _=load_dataset("methanol_seidel2018_cstr")
    fits=json.loads((BASE/"results/case_methanol_measured.json").read_text())["isotherms"]

def run(job):
    t, multiplier, factor, block = job
    _, p, r=subset(table,t,BETA_MAIN)
    fit=fits[str(t)]["report"]["fits"]["CO2 route, exponent 3"]["full"]
    k0=fit["K"]["P_H2O"]
    kp={**fit["K"],"P_H2O":factor*k0}
    n=int(multiplier*len(r))
    # Common random numbers across the effect-size alternatives at n = 8 n0.
    seed=cell_seed(SEED,t,n,block)
    res=power_curve(p,r,families_at(t)[0],["P_H2O"], "conditional",.1,"by",
                    [n],CHUNK,seed,A=fit["A"],K=kp,sigma=fit["sigma_log"])
    return round(CHUNK*res["power"]["P_H2O"][0])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    inputs()
    cells=[(t,m,1.) for t in ISOTHERMS[:3] for m in (4,5,6,7,8,10)]
    cells+=[(t,8,k) for t in ISOTHERMS[:3] for k in (0.5,2.)]
    cells.append((260.,16,1.))
    assert REPS%CHUNK == 0
    blocks=REPS//CHUNK
    jobs=[(*c,b) for c in cells for b in range(blocks)]
    start=time.monotonic()
    out=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=inputs) as pool:
        it=pool.map(run,jobs)
        for t,m,fac in cells:
            k=sum(next(it) for _ in range(blocks))
            fit=fits[str(t)]["report"]["fits"]["CO2 route, exponent 3"]["full"]
            n0=fits[str(t)]["n_runs"]
            low,high=wilson(k,REPS)
            out.append(dict(temperature_C=int(t),observed=n0,total_runs=m*n0,multiple=m,
                            effect_multiplier=fac,K_water_per_bar=fac*fit["K"]["P_H2O"],
                            sigma_log=fit["sigma_log"],hits=k,reps=REPS,
                            power=k/REPS,mc95_low=low,mc95_high=high))
            print(t,m,fac,k,round(time.monotonic()-start,2),flush=True)
    with (args.output/"planning.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0])
        w.writeheader()
        w.writerows(out)

if __name__=="__main__":
    main()
