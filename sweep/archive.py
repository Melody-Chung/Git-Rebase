"""Finds the stored runs in results/. results/runs.csv lists every run with its folder, so that
the folders can be sorted by experiment while the code still looks runs up by batch and id.

Batches: "final" (the runs of the paper) and the development batches "spec-d36", "spec-d36-ws",
"spec-d36-ws-ext400" and "spec-d36-i500".
"""

import csv
import functools
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
RUNS_CSV = ROOT / "results" / "runs.csv"


@functools.lru_cache(maxsize=None)
def rows() -> Tuple[Dict[str, str], ...]:
    with open(RUNS_CSV, newline="") as f:
        return tuple(csv.DictReader(f))


@functools.lru_cache(maxsize=None)
def _paths() -> Dict[Tuple[str, str], Path]:
    return {(r["batch"], r["run_id"]): ROOT / r["path"] for r in rows()}


def find(run_id: str, batch: str = "final") -> Optional[Path]:
    """The folder of a stored run, or None."""
    return _paths().get((batch, run_id))


def folder(run_id: str, batch: str = "final") -> Path:
    path = find(run_id, batch)
    if path is None:
        raise KeyError(f"{run_id} is not in batch {batch} of {RUNS_CSV}")
    return path


def used_for(what: str) -> List[Dict[str, str]]:
    """The rows of the runs that belong to one experiment, e.g. "main"."""
    return [r for r in rows() if what in r["used_for"].split(";")]
