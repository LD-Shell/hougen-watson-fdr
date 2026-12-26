"""Reconstruct the calibration table from recorded selections, without rerunning fits."""
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("HW_BASE", HERE.parents[1])).resolve()
OUT = HERE / "results"
SOURCES = BASE / "results"
KEY = ("scenario", "design", "n", "sigma", "method")
MEASURES = ("FDP", "power", "exact", "refused", "any_false", "R", "V")
def wilson(k, n):
    z = NormalDist().inv_cdf(.975)
    p = k/n
    m = p + z*z/(2*n)
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return [(m+t*half)/(1+z*z/n) for t in (-1,1)]

def main():
    data = json.loads((SOURCES / "calibration.json").read_text())
    cells = {tuple(c[k] for k in KEY): c for c in data["cells"]}
    scenario = {s: set(v) for s, v in data["config"]["scenarios"].items()}
    assert scenario == {"main":{"P_A","P_B"}, "global_null":set(),
                        "product_inhibition":{"P_A","P_B","P_C"}}
    source = SOURCES/Path(data["records_file"]).name
    reps = data["config"]["reps"]
    assert reps == 400
    results = {}
    counts = 0
    with gzip.open(source, "rt") as f:
        for line in f:
            row = json.loads(line)
            key = tuple(row[k] for k in KEY)
            if key not in results:
                results[key] = ([0.]*7,[0.]*7,bytearray(reps))
            sums, squares, seen = results[key]
            rep = row["rep"]
            assert 0 <= rep < reps and not seen[rep]
            seen[rep] = 1
            sel = set(row["selected"].split("+")) if row["selected"] else set()
            assert sel <= set(data["config"]["species"])
            truth = scenario[key[0]]
            v, r = len(sel - truth), len(sel)
            values = (v/max(r,1), len(sel & truth)/max(1,len(truth)), int(sel==truth),
                      int(not r), int(v>0), r, v)
            for j,x in enumerate(values):
                if j==1 and not truth:
                    assert math.isnan(row["power"])
                    continue
                assert row[MEASURES[j]]==x
                sums[j]+=x
                squares[j]+=x*x
            counts+=1
    assert results.keys()==cells.keys() and counts==1_280_000 and len(results)==3200
    for key, (sums,sq,seen) in results.items():
        assert all(seen)
        saved = cells[key]
        for j,k in enumerate(MEASURES):
            if j==1 and key[0]=="global_null":
                assert saved[k] is None
                continue
            avg = sums[j]/reps
            se = math.sqrt(max(0., (sq[j]-reps*avg**2)/((reps-1)*reps)))
            assert abs(avg-saved[k]) < 1e-12
            assert abs(se-saved[k+"_se"]) < 1e-8
    audit = []
    for method in data["config"]["methods"]:
        a = [v for k,v in cells.items() if k[-1]==method]
        highest = max(a,key=lambda x:x["FDP"])
        nulls = [v for v in a if v["scenario"]=="global_null"]
        audit.append(dict(method=method, settings=len(a), over_10pct=sum(v["FDP"]>.1+1e-12 for v in a),
                          worst_FDR=highest["FDP"], worst_scenario=highest["scenario"],
                          design=highest["design"], n=highest["n"], sigma=highest["sigma"],
                          main_peak=max(v["FDP"] for v in a if v["scenario"]=="main"),
                          product_peak=max(v["FDP"] for v in a if v["scenario"]=="product_inhibition"),
                          null_min=min(v["FDP"] for v in nulls), null_max=max(v["FDP"] for v in nulls)))
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"calibration_audit.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=audit[0])
        w.writeheader()
        w.writerows(audit)
    worst = next(r for r in audit if r["method"]=="FDR conditional (BY)")
    assert worst["worst_scenario"]=="global_null"
    events=round(worst["worst_FDR"]*reps)
    paths = [SOURCES/"calibration.json",source]
    observations = []
    measured = json.loads((SOURCES/"case_methanol_measured.json").read_text())
    for t, info in measured["isotherms"].items():
        prog=info["verdict_exponent3"]["P_H2O"]
        for n,p in zip(prog["sizes"],prog["power"]):
            total=prog["reps"]
            k=round(p*total)
            observations.append(dict(T_C=float(t),runs=n,successes=k,replicates=total,
                                     power=p,mc95_wilson=wilson(k,total)))
    report=dict(method_records=counts,summary_records=len(cells),
                campaigns=counts//len(data["config"]["methods"]),
                settings=len(cells)//len(data["config"]["methods"]),
                most_observed_null_errors=events,trials=reps,mc95_wilson=wilson(events,reps),
                mc_note="Pointwise simulation precision only. These intervals are not simultaneous.",
                methanol_water_planning=observations,
                inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (OUT/"calibration_check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(counts, "records, all summaries matched. Conditional BY largest null rate",
          events, "/",reps, "pointwise interval",wilson(events,reps))

if __name__=="__main__":
    main()
