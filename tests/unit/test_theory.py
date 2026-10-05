"""Task 10.6: DARE steady-state gains, frequency response, noise theory and the synthetic sanity checks."""

from __future__ import annotations

import numpy as np
import pytest

from rateest.e10 import theory as T
from rateest.filters import kf_rate as K
from rateest.filters.baselines import backward_difference


@pytest.mark.parametrize("q,r,dt,kind", [(1.0, 1e-4, 0.01, "cwna"), (0.01, 1e-6, 0.01, "cwna"),
                                         (100.0, 1e-4, 0.02, "cwna"), (1.0, 1e-4, 0.01, "diag"),
                                         (3e3, 1e-6, 0.005, "cwna")])
def test_dare_gain_equals_iterated_riccati(q, r, dt, kind):
    d = T.dare_gain(q, r, dt, kind)
    it = K.steady_state_riccati(q, r, dt, kind)
    np.testing.assert_allclose(d["K"], it["K"], rtol=1e-8)
    np.testing.assert_allclose(d["P_pred"], it["P_pred"], rtol=1e-7)


def test_dare_gain_equals_the_running_filters_final_gain():
    rng = np.random.default_rng(0)
    t = np.arange(4000) * 0.01
    res = K.kf_rate_batch(t, rng.normal(0, 1e-2, len(t)), 0.3, 1e-4)
    k = T.dare_gain(0.3, 1e-4, 0.01)["K"]
    assert abs(res.gain_theta[-1] - k[0]) < 1e-10 and abs(res.gain_omega[-1] - k[1]) < 1e-8


def test_untransposed_dare_would_be_wrong():
    """The trap from the plan: solve_discrete_are(A, H.T, ...) (no transpose of A) gives a different gain."""
    from scipy.linalg import solve_discrete_are

    A, H = T.matrices(0.01)
    Qm = K.process_noise(1.0, 0.01)
    try:
        P = solve_discrete_are(A, H.T, Qm, np.array([[1e-4]]))
    except (np.linalg.LinAlgError, ValueError):
        return                                            # no solution at all: also not our gain
    Kw = (P @ H.T / float((H @ P @ H.T)[0, 0] + 1e-4)).reshape(2)
    assert not np.allclose(Kw, T.dare_gain(1.0, 1e-4, 0.01)["K"], rtol=1e-3)


def test_frequency_response_limits():
    hw = T.rate_frequency_response([1e-3], 1.0, 1e-4, 0.01)[0]
    assert abs(hw / (1j * 2 * np.pi * 1e-3) - 1) < 1e-3            # differentiator at low frequency
    assert T.bandwidth_hz(10.0, 1e-4, 0.01) > T.bandwidth_hz(0.1, 1e-4, 0.01)


def test_noise_theory_matches_monte_carlo_on_pure_noise():
    rng = np.random.default_rng(1)
    r, q, dt = 1e-4, 1.0, 0.01
    t = np.arange(20000) * dt
    est = K.kf_rate_batch(t, rng.normal(0, np.sqrt(r), len(t)), q, r).omega
    assert abs(np.std(est[2000:]) / T.rate_noise_std(q, r, dt) - 1) < 0.05
    bd = backward_difference(t, rng.normal(0, np.sqrt(r), len(t)))
    assert abs(np.nanstd(bd) / (T.backward_difference_noise_gain(dt) * np.sqrt(r)) - 1) < 0.03


def test_ramp_lag_theory_on_noiseless_input():
    dt, q, r = 0.01, 1.0, 1e-4
    t = np.arange(3000) * dt
    a = 0.2
    z = 0.5 * a * t ** 2
    est = K.kf_rate_batch(t, z, q, r).omega
    lag = np.mean((a * t[2000:] - est[2000:]) / a)
    assert abs(lag - T.ramp_rate_lag_s(q, r, dt)) < 1e-6


@pytest.fixture(scope="module")
def sanity():
    return {r["case"]: r for r in T.sanity_checks(q=1.0, n_seeds=6)}


def test_sanity_sinusoids_match_theory(sanity):
    for f in ("0.1", "0.5", "2"):
        row = sanity[f"sine {f} Hz"]
        assert abs(row["rmse_measured_dps"] / row["rmse_theory_dps"] - 1) < 0.10, row
        assert abs(row["noise_measured_dps"] / row["noise_theory_dps"] - 1) < 0.15, row


def test_sanity_constant_step_ramp(sanity):
    c = sanity["constant 30 dps"]
    assert abs(c["bias_measured_dps"]) < 0.5
    s = sanity["step 0->40 dps"]
    assert abs(s["delay50_measured_s"] - s["delay50_theory_s"]) < 0.01
    assert abs(s["rise_measured_s"] - s["rise_theory_s"]) < 0.03
    rp = sanity["ramp 10 dps/s"]
    assert abs(rp["lag_measured_s"] - rp["lag_theory_s"]) < 0.015
