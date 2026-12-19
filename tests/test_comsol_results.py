"""Sanity checks on the stored COMSOL results (run in CI without COMSOL)."""

import csv
from pathlib import Path

import numpy as np
import pytest

from transmon_design import cpw_conformal, load_maxwell_rows

RES = Path(__file__).resolve().parents[1] / "results"
MAXWELL_FILES = sorted(RES.glob("transmon_*.csv"))


def test_cpw_fem_agrees_with_conformal_mapping():
    with (RES / "cpw_comsol.csv").open() as f:
        for r in csv.DictReader(f):
            ee, z0 = cpw_conformal(float(r["w_um"]), float(r["s_um"]), float(r["h_um"]), float(r["eps_r"]))
            assert float(r["Z0_ohm"]) == pytest.approx(z0, rel=0.01)
            assert float(r["eps_eff"]) == pytest.approx(ee, rel=0.005)


@pytest.mark.parametrize("path", MAXWELL_FILES, ids=lambda p: p.stem)
def test_maxwell_matrices_are_physical(path):
    for r in load_maxwell_rows(path):
        m = r["maxwell"]
        assert np.all(np.diag(m) > 0)
        off = m[~np.eye(3, dtype=bool)]
        assert np.all(off < 0)  # mutual capacitances enter with a minus sign
        assert np.all(m.sum(axis=1) > 0)  # every conductor has positive capacitance to ground
        assert np.all(np.linalg.eigvalsh(m) > 0)  # positive definite
        assert r["asymmetry"] < 1e-3


def test_pad_gap_sweep_is_monotonic():
    rows = load_maxwell_rows(RES / "transmon_sweep_gap.csv")
    c12 = [-r["maxwell"][0, 1] for r in sorted(rows, key=lambda r: r["g_um"])]
    assert all(a > b for a, b in zip(c12, c12[1:], strict=False))


def test_mesh_convergence_last_step_small():
    rows = load_maxwell_rows(RES / "transmon_convergence.csv")
    a, b = rows[-2]["maxwell"], rows[-1]["maxwell"]
    assert np.max(np.abs(a - b) / np.abs(b)) < 0.02
