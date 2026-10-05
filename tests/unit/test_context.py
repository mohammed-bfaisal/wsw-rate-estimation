"""Task 10.8: noise amplification by differentiation, theory sqrt(2)/dt vs measured on SIMULATED static data."""

from __future__ import annotations

import numpy as np

from rateest.e10 import context as C


def test_measured_noise_amplification_matches_theory_and_grows_as_one_over_dt(tmp_path):
    rows = C.noise_amplification(rates_hz=(25.0, 100.0, 400.0), duration_s=10.0, kf_q=1.0)
    for r in rows:
        for name in ("yaw", "roll"):
            assert abs(r[f"{name}_bd_measured_dps"] / r[f"{name}_bd_theory_dps"] - 1) < 0.10, r
            assert abs(r[f"{name}_kf_measured_dps"] / r[f"{name}_kf_theory_dps"] - 1) < 0.25, r
    yaw = np.array([r["yaw_bd_measured_dps"] for r in rows])
    assert yaw[1] / yaw[0] > 3.0 and yaw[2] / yaw[1] > 3.0          # x4 sample rate -> ~x4 noise
    assert all(r["gyro_noise_dps"] < r["roll_bd_measured_dps"] for r in rows)
    text = C.paragraph(rows)
    assert "sqrt(2)/dt" in text and "SIMULATED" in text
    C.plot_context(rows, tmp_path / "ctx.png")
    assert (tmp_path / "ctx.png").stat().st_size > 10_000
