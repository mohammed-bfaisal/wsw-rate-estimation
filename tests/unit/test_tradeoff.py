"""Task 10.5: the lag-versus-noise sweep, its marks, the generated headline, table and plot."""

from __future__ import annotations

import re

import numpy as np
import pytest

from rateest.e10 import tradeoff as TR
from rateest.e10.synthetic import Motion, e10_dataset

SHORT = [Motion("hover", 5.0), Motion("osc", 5.0, "yaw", freq_hz=0.2, peak_dps=20.0), Motion("hover", 2.0),
         Motion("osc", 4.0, "yaw", freq_hz=1.0, peak_dps=90.0), Motion("hover", 2.0)]
Q12 = tuple(float(x) for x in np.logspace(-3, 4, 12))


@pytest.fixture(scope="module")
def res():
    log, truth = e10_dataset(seed=3, motions=SHORT)
    return TR.sweep_log(log, truth["w_body_dps"], np.asarray(log.segment, dtype=object), q_grid=Q12)


def test_sweep_needs_twelve_values():
    log, truth = e10_dataset(seed=3, motions=SHORT)
    with pytest.raises(ValueError):
        TR.sweep_log(log, truth["w_body_dps"], np.asarray(log.segment, dtype=object), q_grid=[0.1, 1.0])


def test_noise_rises_and_lag_falls_with_q(res):
    kf = res.kf_rows()
    noise = np.array([r["noise_std_hover"] for r in kf])
    lag = np.array([r["lag_xcorr"]["lag_s"] for r in kf])
    assert np.all(np.diff(noise) > 0)
    assert np.all(np.diff(lag[:8]) < 0)                 # monotone where lag >> dt
    assert lag[0] > 10 * lag[-1]


def test_marks_and_pareto(res):
    mk = res.marks
    assert mk["best_slow"]["q"] < mk["best_fast"]["q"]   # slow rotation wants a smaller q than fast rotation
    assert 0.3 < mk["nis_consistent"]["mean_nis"] < 3.0
    assert len(mk["pareto"]) >= 6
    assert mk["backward_diff"]["noise_dps"] > max(r["noise_std_hover"] for r in res.kf_rows()[:6])


def test_headline_is_generated_from_the_numbers(res):
    h = res.headline
    mk = res.marks
    assert h.startswith("[SIMULATED] No q")
    x = mk["best_fast"]["lag_ms"]
    y = mk["best_slow"]["noise_dps"]
    assert f"lag under {TR._fmt(x)} ms" in h and f"noise under {TR._fmt(y, 2)} deg/s" in h
    nums = [float(s) for s in re.findall(r"q = ([0-9.e+-]+)", h)]
    assert pytest.approx(nums[0], rel=1e-2) == mk["best_fast"]["q"]
    # the claim itself holds: no swept q meets both bounds
    assert not any(r["lag_xcorr"]["lag_s"] * 1000 < x and r["noise_std_hover"] < y for r in res.kf_rows())


def test_headline_changes_when_numbers_change(res):
    import copy

    other = copy.deepcopy(res)
    for q, r in zip(other.q_grid, other.kf_rows()):
        r["noise_std_hover"] = 1.0 / (1.0 + q)     # fictitious filter: faster AND cleaner with q -> no trade-off
    other.marks = TR.marks(other)
    assert "does not show the expected trade-off" in TR.headline(other)


def test_table_and_plot(res, tmp_path):
    md = TR.table_markdown(res)
    assert md.count("\n| kf |") == 12
    assert "NIS-consistent" in md and "best slow" in md and "best fast" in md and "SIMULATED" in md
    TR.plot(res, tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 10_000


def test_pareto_front_helper():
    pts = [(1, 10), (2, 5), (3, 6), (4, 1), (np.nan, 0)]
    assert TR.pareto_front(pts) == [0, 1, 3]
