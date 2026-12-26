"""Repeat the setting with the largest conditional BY estimate under no adsorption."""
import os
import sys
import csv
import gzip
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get("HW_BASE", HERE.parents[1])).resolve()
sys.path[:0]=[str(BASE),str(BASE/"experiments")]

import numpy as np
from common import cell_seed
from exp_calibration import SPECIES, A_TRUE, FAMILY, make_design, simulate_rates
from hwscreen.selectors import FreedmanLaneSelector, by_select, bh_select, holm_select
from check_calibration import wilson

OUT=HERE/"results"
REPS=5000
SEED="cace-OFAT-global-null-follow-up"

def fresh(i):
    rng=np.random.default_rng(cell_seed(SEED,i))
    D=make_design("ofat",24,rng)
    P={c:D[c].to_numpy() for c in SPECIES}
    r=simulate_rates(D,FAMILY,A_TRUE,{},.05,rng)
    seed=int(rng.integers(0,2**31-1))
    test=FreedmanLaneSelector(random_state=seed,target_fdr=.10,n_permutations=2000)
    p=test.select(FAMILY.terms(P),FAMILY.transform(P,r)).p_values
    return [i,*p,*(int(len(fn(p,.1))>0) for fn in (by_select,bh_select,holm_select))]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        more=list(pool.map(fresh,range(REPS),chunksize=25))
    labels=["BY","BH","Holm"]
    with (OUT/"null_repeat.csv.gz").open("wb") as stream:
        with gzip.open(stream,"wt",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["rep","p_A","p_B","p_C","p_D",*labels])
            writer.writerows(more)
    totals=np.array(more)[:,-3:].sum(axis=0).astype(int).tolist()
    print({k:dict(events=v,reps=REPS,proportion=v/REPS,mc95=wilson(v,REPS))
           for k,v in zip(labels,totals)})

if __name__=="__main__":
    main()
