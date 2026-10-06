"""Task 10.1: the accel/mag angle (written locally) agrees with the vendored core's attitude maths."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from rateest._core import quat as Q
from rateest._core.sim import trajectory as T
from rateest.e10 import angles as A

G = 9.80665
M_ENU = np.array([0.0, 30.0, -35.0])


def _sensors(yaw, pitch, roll):
    q = Q.from_euler_zyx(yaw, pitch, roll)
    f = Q.rotate_passive(q, np.array([0.0, 0.0, G]))
    m = Q.rotate_passive(q, M_ENU)
    return q, f, m


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def test_angles_match_core_euler_on_random_attitudes():
    rng = np.random.default_rng(1)
    n = 500
    yaw = rng.uniform(-np.pi, np.pi, n)
    pitch = rng.uniform(-1.4, 1.4, n)          # away from gimbal lock (+-90 deg)
    roll = rng.uniform(-np.pi, np.pi, n)
    q, f, m = _sensors(yaw, pitch, roll)
    r_est, p_est = A.tilt_from_accel(f)
    y_est = A.yaw_from_mag(m, r_est, p_est)
    core = Q.euler_zyx(q).angles               # (yaw, pitch, roll)
    np.testing.assert_allclose(_wrap(y_est - core[:, 0]), 0, atol=1e-9)
    np.testing.assert_allclose(p_est, core[:, 1], atol=1e-9)
    np.testing.assert_allclose(_wrap(r_est - core[:, 2]), 0, atol=1e-9)


def test_quaternion_angles_match_core():
    rng = np.random.default_rng(2)
    yaw, pitch, roll = rng.uniform(-3, 3, 200), rng.uniform(-1.4, 1.4, 200), rng.uniform(-3, 3, 200)
    q = Q.from_euler_zyx(yaw, pitch, roll)
    a = A.quaternion_angles(np.arange(200) * 0.01, q * np.where(rng.random(200) < 0.5, -1, 1)[:, None])
    core = Q.euler_zyx(q).angles
    np.testing.assert_allclose(_wrap(a.yaw - core[:, 0]), 0, atol=1e-9)
    np.testing.assert_allclose(_wrap(a.pitch - core[:, 1]), 0, atol=1e-9)
    np.testing.assert_allclose(_wrap(a.roll - core[:, 2]), 0, atol=1e-9)


@settings(max_examples=60, deadline=None)
@given(start=st.floats(-np.pi, np.pi), rate=st.floats(-6.0, 6.0).filter(lambda r: abs(r) > 0.05),
       pitch=st.floats(-0.6, 0.6), roll=st.floats(-0.6, 0.6))
def test_yaw_unwrap_across_180_has_no_jumps(start, rate, pitch, roll):
    t = np.arange(0, 3.0, 0.01)
    yaw = start + rate * t                     # crosses +-180 deg for most draws
    _, f, m = _sensors(yaw, np.full_like(t, pitch), np.full_like(t, roll))
    a = A.accel_mag_angles(t, f, m)
    d = np.diff(a.yaw)
    assert np.max(np.abs(d)) < abs(rate) * 0.01 * 1.5 + 1e-9
    np.testing.assert_allclose(d / 0.01, rate, atol=1e-6)


def test_unwrap_keeps_nan():
    a = np.array([3.0, 3.1, np.nan, -3.1, -3.0])
    u = A.unwrap(a)
    assert np.isnan(u[2])
    assert abs(u[3] - (2 * np.pi - 3.1)) < 1e-12


def test_euler_rates_to_body_matches_core_body_rates():
    segs = [{"kind": "pitch_ramp", "duration": 2, "to_deg": 20}, {"kind": "yaw_sweep", "duration": 4, "rate_dps": 40}]
    tr = T.scripted_attitude(segs, 100.0)
    t, q = tr["t"], tr["q"]
    w_core = T.body_rates(t, q)
    eul = Q.euler_zyx(q).angles
    ypr = np.unwrap(eul, axis=0)
    rates = np.gradient(ypr, t, axis=0)[:, ::-1]           # -> roll_dot, pitch_dot, yaw_dot
    w = A.euler_rates_to_body(ypr[:, 2], ypr[:, 1], rates)
    sl = slice(250, 550)                                    # steady yaw sweep at 20 deg pitch
    np.testing.assert_allclose(w[sl], w_core[sl], atol=2e-3)


def test_hard_iron_fit_recovers_offset_and_refuses_without_diversity():
    rng = np.random.default_rng(3)
    yaw, pitch, roll = rng.uniform(-3, 3, 400), rng.uniform(-1.2, 1.2, 400), rng.uniform(-3, 3, 400)
    _, _, m = _sensors(yaw, pitch, roll)
    off = np.array([12.0, -7.0, 4.0])
    np.testing.assert_allclose(A.hard_iron_offset(m + off + rng.normal(0, 0.3, m.shape)), off, atol=0.2)
    _, _, m2 = _sensors(np.linspace(-3, 3, 300), np.zeros(300), np.zeros(300))
    est = A.hard_iron_offset(m2 + off)
    np.testing.assert_allclose(est[:2], off[:2], atol=1e-6)
    assert est[2] == 0.0
    _, _, m3 = _sensors(np.zeros(300), np.zeros(300), np.zeros(300))
    assert np.all(A.hard_iron_offset(m3 + rng.normal(0, 0.3, m3.shape)) == 0)
