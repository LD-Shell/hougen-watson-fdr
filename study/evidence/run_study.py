"""Rerun the design, sensitivity or measured-data studies and redraw the figures.

Use a disposable copy with --new, which replaces the saved results.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get("HW_BASE",HERE.parents[1])).resolve()
env={**os.environ,"HW_BASE":str(BASE),"OMP_NUM_THREADS":"1",
     "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
METHANOL=BASE/"data/processed/methanol_seidel2018_cstr.csv"

def run(f,*args):
    print("Running",Path(f).name,*args,flush=True)
    subprocess.run([sys.executable,str(f),*args],cwd=BASE,env=env,check=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render",action="store_true",help="Redraw the figures and LaTeX table rows from the saved results.")
    parser.add_argument("--new",choices=["design","sensitivity","measured","all"],help="Rerun the indicated studies. The measured and all options require methanol data.")
    parser.add_argument("--workers",type=int,default=3,help="Worker processes for simulations.")
    parser.add_argument("--smoke",action="store_true",help="Run the design study with two campaigns per condition in a temporary folder.")
    a=parser.parse_args()
    if a.workers<1: parser.error("--workers must be positive")
    if not (a.render or a.new or a.smoke): parser.error("Choose --render, --smoke or --new.")
    if a.new in ("measured","all") and not METHANOL.is_file():
        parser.error("Restore the methanol inputs using restore_inputs.py first.")
    workers=("--workers",str(a.workers))
    if a.new in ("design","all"):
        run(HERE/"term_checks.py")
        run(HERE/"null_repeat.py",*workers)
        run(HERE/"robust_t.py",*workers)
        run(HERE/"design.py",*workers)
        run(HERE/"summarize_design.py",*workers)
        run(HERE/"corner_check.py",*workers)
        run(HERE/"pressure_check.py",*workers)
        run(HERE/"scenarios.py",*workers)
        run(HERE/"targeted.py",*workers)
        run(HERE/"median_uncertainty.py",*workers)
        run(HERE/"operating_point.py",*workers)
        run(HERE/"sizing_direction.py")
        run(HERE/"exceedance.py")
        run(HERE/"pentane_intercepts.py")
    if a.new in ("sensitivity","all"):
        run(HERE/"direction.py","--generate",*workers)
        run(HERE/"tail_repeat.py","--generate",*workers)
        run(HERE/"rate_error.py","--generate",*workers)
        run(HERE/"targeted_noise.py",*workers)
    if a.new in ("measured","all"):
        run(HERE/"repeat_pairs.py","--generate")
        run(HERE/"methanol.py")
        run(HERE/"block_validation.py")
        run(HERE/"trace_water.py")
        run(HERE/"planning.py",*workers)
    if a.smoke:
        with TemporaryDirectory() as tmp:
            run(HERE/"design.py","--smoke","--output",tmp,*workers)
    if a.render: run(HERE/"figures_tables.py")
if __name__=="__main__":
    main()
