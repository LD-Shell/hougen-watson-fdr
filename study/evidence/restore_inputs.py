"""Restore externally obtained inputs without modifying the archived provenance.

Run from an extracted archive. Supply one or both paths. This utility never
contacts an external service. Existing different files are never overwritten.
"""
from __future__ import annotations
import argparse
import csv
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

BASE=Path(os.environ.get("HW_BASE",Path(__file__).resolve().parents[2])).resolve()
F_HEADER="P_H2 (atm),P_M (atm),r'_T (mol toluene/(s kg-cat))"
PROC_HEADER=("# Methylcyclohexane dehydrogenation over 0.3% Pt/Al2O3, differential reactor (Fogler 2016, Table P10-16B, p. 489; attributed there to Sinfelt et al. 1960, whose measurements it does not reproduce).\n"
             "# Units: P_H2 and P_M in atm; rate is the toluene formation rate r'_T in mol/(s kg-cat). Provenance: data/provenance/fogler_p10_16b.json\n"
             "run,P_H2,P_M,rate\n")
def digest(x):
    return hashlib.sha256(x).hexdigest()
def verify(blob,entry):
    if digest(blob)!=entry["sha256"]:
        raise ValueError("Content differs from the archived SHA-256 for "+entry["path"]+
                         ". Check the source version, order, decimal values and file format.")
def install(blobs):
    queue=[]
    for entry,blob in blobs:
        verify(blob,entry)
        path=BASE/entry["path"]
        if path.exists():
            if path.read_bytes()!=blob:
                raise FileExistsError(f"Existing file differs from the verified source. Refusing to overwrite {path}")
        else:
            queue.append((path,blob))
    for path,blob in queue:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as stream:
            stream.write(blob)
    for entry,blob in blobs:
        print("Verified",entry["path"],digest(blob))
def entries(name):
    path=Path("data/provenance")/(name+".json")
    record=json.loads((BASE/path).read_text())
    return path,record["raw_files"][0],record["processed_file"]
def methanol(path):
    prov,raw,processed=entries("methanol_seidel2018_cstr")
    blob=path.read_bytes()
    verify(blob,raw)
    # The original preparation script updates checksums. Run it in a temporary
    # tree, compare with the fixed archive hashes, and keep only verified data.
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        script=Path("experiments/prepare_methanol_cstr.py")
        for f in [prov,script]:
            (root/f).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(BASE/f,root/f)
        for f in (raw,processed):
            (root/f["path"]).parent.mkdir(exist_ok=True,parents=True)
        (root/raw["path"]).write_bytes(blob)
        subprocess.run([sys.executable,str(root/script)],cwd=root,check=True)
        install([(raw,blob),(processed,(root/processed["path"]).read_bytes())])
def fogler(path):
    _,raw,processed=entries("fogler_p10_16b")
    rows=list(csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig"))))
    rows=[r for r in rows if r and not r[0].strip().startswith("#")]
    if len(rows)==13: rows=rows[1:]
    if len(rows)!=12 or any(len(r)!=3 for r in rows):
        raise ValueError("Use twelve rows in book order and three columns (P_H2, P_M, rate). Optional one-line header.")
    clean=[]
    for i,line in enumerate(rows):
        cells=[]
        for j,text in enumerate(line):
            value=Decimal(text.strip())
            if not value.is_finite() or value<=0 or value>=1000:
                raise ValueError(f"Invalid value at row {i+1}, column {j+1}.")
            txt=format(value.normalize(),'f')
            # Retain two printed trailing zeros of the historical transcription.
            if j==2 and i in (2,9):
                if value!=value.quantize(Decimal(".01")):
                    raise ValueError("A rate has excess significant digits for this transcription.")
                txt=format(value,'.2f')
            cells.append(txt)
        clean.append(",".join(cells)+"\n")
    original=(F_HEADER+"\n"+"".join(clean)).encode()
    proc=(PROC_HEADER+"".join(str(i+1)+","+row for i,row in enumerate(clean))).encode()
    install([(raw,original),(processed,proc)])
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methanol",type=Path,help="Mendeley Data V1 Data_Methanol_Kinetics.csv")
    parser.add_argument("--fogler",type=Path,help="Local CSV transcription in book order, P_H2, P_M, rate.")
    flags=parser.parse_args()
    if not flags.methanol and not flags.fogler: parser.error("Supply at least one input path.")
    if flags.methanol: methanol(flags.methanol)
    if flags.fogler: fogler(flags.fogler)
