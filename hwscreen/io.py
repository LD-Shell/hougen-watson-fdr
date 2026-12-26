"""Loading datasets with their provenance, and checking the raw files have not changed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def provenance(name: str) -> dict:
    return json.loads((DATA / "provenance" / f"{name}.json").read_text())


def verify_raw(name: str) -> dict:
    """Recompute the SHA-256 of every raw file listed in the provenance record."""
    prov = provenance(name)
    report = {}
    for entry in prov.get("raw_files", []):
        path = ROOT / entry["path"]
        actual = sha256(path)
        report[entry["path"]] = {"expected": entry["sha256"], "actual": actual,
                                 "ok": actual == entry["sha256"]}
    return report


def load_dataset(name: str, check: bool = True) -> tuple[pd.DataFrame, dict]:
    """Processed table and provenance; raises if a raw file's checksum has changed."""
    if check:
        bad = {k: v for k, v in verify_raw(name).items() if not v["ok"]}
        if bad:
            raise RuntimeError(f"{name}: raw file checksum mismatch: {bad}")
    table = pd.read_csv(DATA / "processed" / f"{name}.csv", comment="#")
    return table, provenance(name)
