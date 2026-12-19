"""Read the CSV files written by the COMSOL scripts."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def load_maxwell_rows(path: str | Path) -> list[dict]:
    """Return one dict per row with the geometry columns and a 3x3 Maxwell matrix in farads."""
    rows = []
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            c = {k: float(v) for k, v in r.items()}
            m = np.array(
                [
                    [c["C11_fF"], c["C12_fF"], c["C13_fF"]],
                    [c["C12_fF"], c["C22_fF"], c["C23_fF"]],
                    [c["C13_fF"], c["C23_fF"], c["C33_fF"]],
                ]
            )
            c["maxwell"] = m * 1e-15
            rows.append(c)
    return rows
