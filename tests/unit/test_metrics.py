"""Task 10.4: E10 metrics on signals with known lag, noise, bias and step response."""

from __future__ import annotations

import numpy as np

from rateest.e10 import metrics as M


def test_rmse_bias_noise():
    ref = np.zeros(1000)
    est = 0.2 + np.random.default_rng(0).normal(0, 0.5, 1000)
    assert abs(M.bias(est, ref) - 0.2) < 0.05
    assert abs(M.rmse(est, ref) - np.sqrt(0.2 ** 2 + 0.25)) < 0.03
    assert abs(M.noise_std(est) - 0.5) < 0.03
    assert np.isnan(M.rmse(est, ref, np.zeros(1000, bool)))


def test_lag_xcorr_and_phase_recover_a_known_delay():
    dt, tau = 0.01, 0.137
    t = np.arange(0, 40, dt)
    f = 0.5
    ref = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 0.13 * t)
    est = np.sin(2 * np.pi * f * (t - tau)) + 0.3 * np.sin(2 * np.pi * 0.13 * (t - tau))
    est += np.random.default_rng(1).normal(0, 0.05, len(t))
    x = M.lag_xcorr(t, est, ref)
    assert abs(x["lag_s"] - tau) < 3 * x["sigma_s"] + 0.003
    p = M.lag_phase(t, est, ref)
    assert abs(p["freq_hz"] - f) < 0.02
    assert abs(p["lag_s"] - tau) < max(3 * p["sigma_s"], 0.005)
    assert p["sigma_s"] < 0.01


def test_lead_is_negative():
    t = np.arange(0, 20, 0.01)
    ref = np.sin(2 * np.pi * 0.4 * t)
    est = np.sin(2 * np.pi * 0.4 * (t + 0.05))
    assert M.lag_xcorr(t, est, ref)["lag_s"] < -0.04
    assert M.lag_phase(t, est, ref)["lag_s"] < -0.04


def test_step_response_of_first_order_lag():
    t = np.arange(0, 5, 0.001)
    tc = 0.2
    est = np.where(t >= 1.0, 1 - np.exp(-(t - 1.0) / tc), 0.0)
    r = M.step_response_10_90(t, est, 1.0, 0.0, 1.0)
    assert abs(r["rise_10_90_s"] - tc * np.log(9)) < 2e-3
    assert abs(r["delay_50_s"] - tc * np.log(2)) < 2e-3
    assert r["overshoot"] <= 1e-9


def test_ramp_lag():
    t = np.arange(0, 10, 0.01)
    ref = 2.0 * t
    est = 2.0 * (t - 0.3)
    assert abs(M.ramp_lag(t, est, ref) - 0.3) < 1e-9


def test_score_segments_structure():
    t = np.arange(0, 10, 0.01)
    ref = np.where(t > 5, 1.0, 0.0)
    est = ref + np.random.default_rng(2).normal(0, 0.1, len(t))
    lab = np.where(t > 5, "slow", "hover").astype(object)
    s = M.score_segments(t, est, ref, lab)
    assert set(s["segments"]) == {"hover", "slow", "fast"}
    assert s["segments"]["fast"]["n"] == 0
    assert abs(s["noise_std_hover"] - 0.1) < 0.02


def test_evaluate_runs_every_estimator_on_scripted_rotation():
    from rateest._core.sim import trajectory as T
    from rateest.e10 import evaluate as E
    from rateest.e10.pipeline import estimator_view, measure_angles
    from rateest.e10.segments import label_from_gyro

    segs = [{"kind": "hover", "duration": 3}, {"kind": "yaw_sweep", "duration": 4, "rate_dps": 20},
            {"kind": "hold", "duration": 2}, {"kind": "yaw_sweep", "duration": 2, "rate_dps": 90},
            {"kind": "hold", "duration": 2}]
    syn = T.generate(segs, 100.0, seed=8)
    ang = measure_angles(estimator_view(syn.log)).as_array()
    ref = np.degrees(syn.truth["w_true"])
    lab = label_from_gyro(syn.log.t, syn.log.gyro_dps, syn.log.accel)
    rows = E.evaluate(syn.log.t, ang, ref, lab, [0.1, 10.0], [1e-6] * 3)
    names = {r["estimator"] for r in rows}
    assert names == set(E.ESTIMATORS) - {"alpha_beta"}
    kf = {r["q"]: r for r in rows if r["estimator"] == "kf"}
    # more process noise -> noisier but faster: the trade-off in miniature
    assert kf[10.0]["noise_std_hover"] > kf[0.1]["noise_std_hover"]
    assert kf[10.0]["lag_xcorr"]["lag_s"] < kf[0.1]["lag_xcorr"]["lag_s"]
    bd = next(r for r in rows if r["estimator"] == "backward_diff")
    assert bd["noise_std_hover"] > kf[0.1]["noise_std_hover"]
