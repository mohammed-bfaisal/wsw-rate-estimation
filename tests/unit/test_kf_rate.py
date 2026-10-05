"""Task 10.2: the constant-velocity KF (batch vectorised and streaming), process noise, R, NIS."""

from __future__ import annotations

import numpy as np
import pytest

from rateest.filters import kf_rate as K


def _ramp(n=600, dt=0.01, rate=0.5, sigma=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    return t, rate * t + rng.normal(0, sigma, n), sigma


def test_process_noise_is_the_cwna_matrix():
    qm = K.process_noise(2.0, 0.1)
    np.testing.assert_allclose(qm, 2.0 * np.array([[0.1 ** 3 / 3, 0.1 ** 2 / 2], [0.1 ** 2 / 2, 0.1]]))
    qd = K.process_noise(2.0, 0.1, "diag")
    assert qd[0, 1] == 0 and qd[1, 0] == 0 and qd[0, 0] == qm[0, 0]
    assert np.all(np.linalg.eigvalsh(qm) >= -1e-15)          # positive semidefinite
    with pytest.raises(ValueError):
        K.process_noise(1.0, 0.1, "bogus")


def test_batch_equals_stream_with_uneven_dt_and_gaps():
    rng = np.random.default_rng(1)
    dt = rng.uniform(0.005, 0.02, 800)
    t = np.cumsum(dt)
    z = np.sin(2 * np.pi * 0.5 * t) + rng.normal(0, 2e-3, len(t))
    z[[0, 1, 100, 101, 102, 500]] = np.nan                # leading and interior gaps
    for kind in ("cwna", "diag"):
        b = K.kf_rate_batch(t, z, 3.0, 4e-6, kind=kind)
        s = K.kf_rate_stream(t, z, 3.0, 4e-6, kind=kind)
        for f in ("theta", "omega", "p_theta", "p_cross", "p_omega", "innovation", "s", "gain_theta", "gain_omega"):
            np.testing.assert_allclose(getattr(b, f), getattr(s, f), rtol=1e-12, atol=1e-14, equal_nan=True,
                                       err_msg=f"{kind}:{f}")


def test_batch_vectorised_over_channels_equals_per_channel_runs():
    t, z, _ = _ramp()
    zz = np.c_[z, 2 * z, -z]
    qs = np.array([0.1, 1.0, 10.0])
    multi = K.kf_rate_batch(t, zz, qs, 1e-6)
    for j in range(3):
        one = K.kf_rate_batch(t, zz[:, j], qs[j], 1e-6)
        np.testing.assert_array_equal(multi.omega[:, j], one.omega)


def test_constant_rate_is_recovered():
    t, z, sigma = _ramp(n=2000, rate=0.5)
    res = K.kf_rate_batch(t, z, 1e-2, sigma ** 2)
    assert abs(np.mean(res.omega[-500:]) - 0.5) < 2e-3


def test_dt_comes_from_timestamps():
    t, z, sigma = _ramp(n=1000, rate=0.5)
    t2 = t * 2.0                                         # same samples, half the true rate in time
    res = K.kf_rate_batch(t2, z, 1e-2, sigma ** 2)
    assert abs(np.mean(res.omega[-300:]) - 0.25) < 2e-3


def test_r_from_static_detrends():
    rng = np.random.default_rng(2)
    th = 0.01 * np.arange(500) + rng.normal(0, 1e-3, 500)
    assert abs(K.r_from_static(th) / 1e-6 - 1) < 0.2
    assert K.r_from_static(th, detrend=False) > 10 * K.r_from_static(th)
    with pytest.raises(ValueError):
        K.r_from_static([1.0, 2.0])


def test_nis_consistent_when_model_matches_and_not_when_r_is_wrong():
    # simulate exactly the filter's model: white angular acceleration with PSD q, angle noise r
    rng = np.random.default_rng(3)
    n, dt, q, r = 5000, 0.01, 0.5, 1e-6
    qm = K.process_noise(q, dt)
    L = np.linalg.cholesky(qm + 1e-18 * np.eye(2))
    w = rng.standard_normal((n, 2)) @ L.T
    th, om = 0.0, 0.0
    z = np.empty(n)
    for k in range(n):
        th, om = th + dt * om + w[k, 0], om + w[k, 1]
        z[k] = th
    z += rng.normal(0, np.sqrt(r), n)
    t = np.arange(n) * dt
    good = K.nis_stats(K.kf_rate_batch(t, z, q, r), window=200)
    assert good["consistent"], good
    assert abs(good["rho1"]) < 3 * good["rho1_bound"]
    bad = K.nis_stats(K.kf_rate_batch(t, z, q, r / 20), window=200)
    assert not bad["consistent"] and bad["mean_nis"] > good["hi95"]


def test_strictly_increasing_time_required():
    with pytest.raises(ValueError):
        K.kf_rate_batch([0.0, 0.0, 0.1], [0, 0, 0], 1.0, 1e-6)
    f = K.KFRateStream(1.0, 1e-6)
    f.step(0.0, 0.0)
    with pytest.raises(ValueError):
        f.step(0.0, 0.0)


def test_explicit_initial_state_is_used():
    t, z, sigma = _ramp(n=50, rate=0.5)
    a = K.kf_rate_batch(t, z, 1e-3, sigma ** 2, x0=[0.0, 0.5], p0=np.diag([sigma ** 2, 1e-6]))
    b = K.kf_rate_batch(t, z, 1e-3, sigma ** 2)
    assert abs(a.omega[5] - 0.5) < 0.01                  # starts at the right rate
    assert abs(b.omega[5] - 0.5) > abs(a.omega[5] - 0.5)
