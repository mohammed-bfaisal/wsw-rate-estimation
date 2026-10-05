"""Task 10.3: baselines (differences, Savitzky-Golay) and the KF / alpha-beta equivalence."""

from __future__ import annotations

import numpy as np
import pytest

from rateest.filters import baselines as B
from rateest.filters import kf_rate as K


def _sine(n=1000, dt=0.01, f=0.5, amp=0.5):
    t = np.arange(n) * dt
    w = 2 * np.pi * f
    return t, amp * np.sin(w * t), amp * w * np.cos(w * t)


def test_backward_and_centred_difference_on_a_ramp_and_sine():
    t = np.arange(100) * 0.02
    th = 0.3 * t
    np.testing.assert_allclose(B.backward_difference(t, th)[1:], 0.3)
    np.testing.assert_allclose(B.centred_difference(t, th)[1:-1], 0.3)
    assert np.isnan(B.backward_difference(t, th)[0])
    t, th, w = _sine()
    bd, cd = B.backward_difference(t, th), B.centred_difference(t, th)
    # centred difference error is O(dt^2), backward difference has a half-sample lag: O(dt)
    assert np.nanmax(np.abs(cd - w)) < 5e-4 < np.nanmax(np.abs(bd - w))


def test_backward_difference_uses_timestamps_and_keeps_gaps():
    t = np.array([0.0, 0.01, 0.03, 0.04])
    th = np.array([0.0, 0.01, 0.03, np.nan])
    np.testing.assert_allclose(B.backward_difference(t, th)[1:3], [1.0, 1.0])
    assert np.isnan(B.backward_difference(t, th)[3])


def test_savgol_centred_and_causal_are_exact_on_cubics():
    t = np.arange(200) * 0.01
    th = 0.2 * t ** 3 - 0.5 * t ** 2 + t
    dth = 0.6 * t ** 2 - t + 1
    np.testing.assert_allclose(B.savgol_centred(t, th, 11)[10:-10], dth[10:-10], atol=1e-9)
    np.testing.assert_allclose(B.savgol_causal(t, th, 11)[10:], dth[10:], atol=1e-8)
    assert np.all(np.isnan(B.savgol_causal(t, th, 11)[:10]))


def test_savgol_window_validation():
    with pytest.raises(ValueError):
        B.savgol_centred(np.arange(10.0), np.arange(10.0), window=3, polyorder=3)
    with pytest.raises(ValueError):
        B.savgol_libsprite(np.arange(40.0), np.arange(40.0), window=27)


def test_libsprite_port_matches_linear_slope_not_cubic():
    t, th, _ = _sine()
    from scipy.signal import savgol_filter

    ours = B.savgol_libsprite(t, th, 11, causal=False)
    quad = savgol_filter(th, 11, 2, deriv=1, delta=0.01)
    np.testing.assert_allclose(ours[5:-5], quad[5:-5], rtol=1e-10, atol=1e-12)


def test_steady_state_kf_equals_alpha_beta_exactly():
    rng = np.random.default_rng(5)
    t, th, _ = _sine(n=800)
    z = th + rng.normal(0, 1e-3, len(t))
    q, r, dt = 2.0, 1e-6, 0.01
    ss = K.steady_state_riccati(q, r, dt)
    alpha, beta = K.alpha_beta_from_kf(q, r, dt)
    kf = K.kf_rate_batch(t, z, q, r, x0=[z[0], 0.0], p0=ss["P_pred"])   # prior of the first update
    np.testing.assert_allclose(kf.gain_theta, alpha, rtol=1e-9)        # constant gain from the first sample
    ab_th, ab_om = B.alpha_beta(t, z, alpha, beta, x0=(z[0], 0.0))
    np.testing.assert_allclose(kf.theta, ab_th, rtol=0, atol=1e-12)
    np.testing.assert_allclose(kf.omega, ab_om, rtol=0, atol=1e-9)


def test_transient_kf_converges_to_alpha_beta():
    rng = np.random.default_rng(6)
    t, th, _ = _sine(n=3000)
    z = th + rng.normal(0, 1e-3, len(t))
    q, r = 0.5, 1e-6
    kf = K.kf_rate_batch(t, z, q, r)
    alpha, beta = K.alpha_beta_from_kf(q, r, 0.01)
    assert abs(kf.gain_theta[-1] - alpha) < 1e-9
    assert abs(kf.gain_omega[-1] * 0.01 - beta) < 1e-9
    _, ab_om = B.alpha_beta(t, z, alpha, beta)
    assert np.max(np.abs(kf.omega[-500:] - ab_om[-500:])) < 1e-6        # transients forgotten


def test_savgol_centred_survives_missing_samples_at_the_edges():
    """DEFECT-FIX (task 10.9): a NaN within half a window of either end made scipy's edge polyfit raise
    'array must not contain infs or NaNs'. Missing samples must give NaN near the gap, not a crash, and leave the
    estimate elsewhere identical to the gap-free result."""
    from rateest.filters.baselines import savgol_centred

    t = np.arange(400) * 0.01
    th = np.sin(2 * np.pi * 0.5 * t)
    ref = savgol_centred(t, th, 11)
    gap = th.copy()
    gap[[2, 200, 201, 397]] = np.nan
    out = savgol_centred(t, gap, 11)
    assert out.shape == th.shape
    far = np.ones(len(t), bool)
    for k in (2, 200, 201, 397):
        far[max(0, k - 5):k + 6] = False
    far[:5] = far[-5:] = False
    np.testing.assert_allclose(out[far], ref[far], rtol=0, atol=1e-9)
    assert np.isnan(out[200]) and np.isnan(out[397])
