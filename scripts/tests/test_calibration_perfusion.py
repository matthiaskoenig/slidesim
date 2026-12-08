"""Tests of the fit of scripts/calibration/perfusion.py on solves faked in closed form.

Run: uvx pytest -q scripts/tests/test_calibration_perfusion.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "calibration"))

import perfusion

TARGETS = {
    "perfusion_ml_min_ml": 1.0,
    "arterial_share": 0.25,
    "tissue_pressure_mmhg": 6.0,
}
START = {"G_A_total": 5e12, "G_P_total": 1e14, "G_V_total": 5e10, "targets": TARGETS}
VOLUME_UM3 = 2e14


def output(a: float, p: float, pressure_pa: float) -> dict:
    """A `perfusion_flows` output with root flows `a` and `p` in um^3/s and the tissue at
    `pressure_pa`, carrying every key the script reads."""
    percentiles = {k: pressure_pa for k in ("p5", "p50", "p95")}
    terminals = {
        t: {"against": 0, "against_flow_um3_per_s": 0.0, "count": 11} for t in "APV"
    }
    return {
        "roots": {
            "A": {"flow_um3_per_s": a},
            "P": {"flow_um3_per_s": p},
            "V": {"flow_um3_per_s": -(a + p)},
        },
        "tissue": {
            "volume_um3": VOLUME_UM3,
            "pressure_pa": {"mean": pressure_pa, "percentiles": percentiles},
        },
        "terminals": terminals,
        "delivered": {"per_s": {"percentiles": {"p50": 0.0}}, "reached_share": 0.0},
        "iterations": 1,
        "imbalance": 0.0,
        "seconds": {"solve": 0.0},
    }


class Linear:
    """Solves in which each total sets its target: the flows of A and P in proportion to their
    totals, the tissue pressure falling with the venous total."""

    def solve(self, name: str, voxel_um: float, values: dict) -> dict:
        a = 1e-1 * values["G_A_total"]
        p = 1e-2 * values["G_P_total"]
        pressure_pa = 6.0 * perfusion.MMHG_PA * (1e11 / values["G_V_total"]) ** 0.5
        return output(a, p, pressure_pa)


class Fixed:
    """Solves that the totals do not change."""

    def solve(self, name: str, voxel_um: float, values: dict) -> dict:
        return output(1e6, 1e7, 3.0 * perfusion.MMHG_PA)


def test_the_fit_meets_the_targets():
    fitted = perfusion.fit(Linear(), dict(START), ["10", "100"], 400.0)
    n = perfusion.numbers(Linear().solve("10", 400.0, dict(START, **fitted)))
    assert n["perfusion"] == pytest.approx(1.0, rel=1e-3)
    assert n["arterial_share"] == pytest.approx(0.25, abs=1e-3)
    assert n["p_mean_mmhg"] == pytest.approx(6.0, abs=1e-2)


def test_totals_that_do_not_move_the_targets_are_refused():
    with pytest.raises(
        perfusion.CalibrationError, match="the totals do not move the targets"
    ):
        perfusion.fit(Fixed(), dict(START), ["10"], 400.0)


def test_a_zero_step_away_from_the_targets_is_refused(monkeypatch):
    monkeypatch.setattr(perfusion, "solve_linear", lambda a, b: [0.0] * len(b))
    with pytest.raises(
        perfusion.CalibrationError, match="the Gauss-Newton step is zero"
    ):
        perfusion.fit(Linear(), dict(START), ["10"], 400.0)


def test_solve_linear_solves_and_refuses_a_singular_matrix():
    x = perfusion.solve_linear([[0.0, 2.0], [4.0, 1.0]], [2.0, 9.0])
    assert x == pytest.approx([2.0, 1.0])
    with pytest.raises(perfusion.CalibrationError, match="singular in column 1"):
        perfusion.solve_linear([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
