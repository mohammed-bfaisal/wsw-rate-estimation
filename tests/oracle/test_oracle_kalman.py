"""Task 10.7a: independent Kalman references for the estimator.

1. A textbook matrix implementation (numpy/scipy.linalg, standard covariance update) must give the same
   sequences as ``kf_rate_batch`` (closed-form 2x2 algebra, Joseph update) and ``KFRateStream``.
2. nasa/PrognosticsAlgorithmLibrary MATLAB/+Observers/KalmanFilter.m, ported from READING (MATLAB is a spec only,
   no MATLAB is run): with the textbook innovation it reproduces our sequences exactly; the literal port (innovation
   from the previous posterior) does not, and is worse on a constant-velocity model (DISCREPANCY E9E10-PAL-KF,
   docs/ORACLE_FINDINGS.md).

Model: A = [[1, dt], [0, 1]], B = 0, C = H = [1, 0], D = 0, Q = CWNA(q, dt), R = r.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg

from rateest.filters import kf_rate as K

from ..conftest import NASA

pytestmark = pytest.mark.oracle
PAL_FILE = NASA / "nasa" / "PrognosticsAlgorithmLibrary" / "MATLAB" / "+Observers" / "KalmanFilter.m"


def textbook_kf(z, dt, q, r, x0, p0):
    """Plain textbook KF with full matrices and scipy.linalg.inv (first sample: update only)."""
    A = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = K.process_noise(q, dt)
    R = np.array([[r]])
    x, P = np.array(x0, float).reshape(2, 1), np.array(p0, float)
    xs = []
    for k, zk in enumerate(z):
        if k > 0:
            x = A @ x
            P = A @ P @ A.T + Q
        S = H @ P @ H.T + R
        Kk = P @ H.T @ linalg.inv(S)
        x = x + Kk @ (np.array([[zk]]) - H @ x)
        P = (np.eye(2) - Kk @ H) @ P
        xs.append(x.ravel().copy())
    return np.array(xs)


class PalKalmanFilter:
    """KalmanFilter.m ported line by line from reading (spec only). ``textbook=True`` changes ONE line: the
    innovation uses the prediction (C*xkk1) instead of the previous posterior (C*KF.x)."""

    def __init__(self, A, B, C, D, Q, R, textbook=False):
        self.A, self.B, self.C, self.D, self.Q, self.R = A, B, C, D, Q, R
        self.textbook = textbook

    def initialize(self, t0, x0, u0):
        self.t, self.x, self.u = t0, np.array(x0, float).reshape(-1, 1), np.array(u0, float).reshape(-1, 1)
        self.z = self.C @ self.x + self.D @ self.u
        self.P = self.Q.copy()                          # KF.P = KF.Q (as in the MATLAB file)

    def estimate(self, t, u, z):
        u = np.array(u, float).reshape(-1, 1)
        xkk1 = self.A @ self.x + self.B @ self.u
        Pkk1 = self.A @ self.P @ self.A.T + self.Q
        base = xkk1 if self.textbook else self.x
        zk = np.array([[z]]) - (self.C @ base + self.D @ u)
        Sk = self.C @ Pkk1 @ self.C.T + self.R
        Kk = Pkk1 @ self.C.T / Sk                         # MATLAB: Pkk1*KF.C'/Sk (Sk scalar here)
        self.x = xkk1 + Kk @ zk
        self.P = (np.eye(len(self.x)) - Kk @ self.C) @ Pkk1
        self.z = self.C @ self.x + self.D @ u
        self.t, self.u = t, u


def _data(n=1500, dt=0.01, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    truth = 0.4 * np.sin(2 * np.pi * 0.3 * t) + 0.2 * t
    return t, truth, truth + rng.normal(0, 2e-3, n)


def test_textbook_reference_equals_batch_and_stream():
    t, _, z = _data()
    q, r = 2.0, 4e-6
    x0, p0 = [z[0], 0.0], np.diag([r, K.DEFAULT_P0_RATE])
    ref = textbook_kf(z, 0.01, q, r, x0, p0)
    b = K.kf_rate_batch(t, z, q, r)
    s = K.kf_rate_stream(t, z, q, r)
    np.testing.assert_allclose(b.theta, ref[:, 0], rtol=0, atol=1e-11)
    np.testing.assert_allclose(b.omega, ref[:, 1], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(s.omega, ref[:, 1], rtol=1e-9, atol=1e-9)


def _pal_model(dt, q, r):
    return (np.array([[1.0, dt], [0.0, 1.0]]), np.zeros((2, 1)), np.array([[1.0, 0.0]]), np.zeros((1, 1)),
            K.process_noise(q, dt), np.array([[r]]))


def test_pal_with_textbook_innovation_equals_our_filter():
    if not PAL_FILE.exists():
        pytest.skip("unavailable-locally: nasa/PrognosticsAlgorithmLibrary KalmanFilter.m not found")
    src = PAL_FILE.read_text(encoding="utf-8", errors="replace")
    assert "xkk1 = KF.A*KF.x + KF.B*KF.u;" in src and "KF.P = KF.Q;" in src     # the lines we ported
    dt, q, r = 0.01, 2.0, 4e-6
    t, _, z = _data()
    A, B, C, D, Q, R = _pal_model(dt, q, r)
    pal = PalKalmanFilter(A, B, C, D, Q, R, textbook=True)
    x_init = np.array([z[0], 0.0])
    pal.initialize(t[0], x_init, [0.0])
    seq = []
    for tk, zk in zip(t[1:], z[1:]):
        pal.estimate(tk, [0.0], zk)
        seq.append(pal.x.ravel().copy())
    seq = np.array(seq)
    # ours, started with PAL's first prior: x0 = A x_init, P0 = A Q A^T + Q (PAL predicts before its first update)
    ours = K.kf_rate_batch(t[1:], z[1:], q, r, x0=A @ x_init, p0=A @ Q @ A.T + Q)
    np.testing.assert_allclose(ours.theta, seq[:, 0], rtol=0, atol=1e-11)
    np.testing.assert_allclose(ours.omega, seq[:, 1], rtol=1e-9, atol=1e-9)


def test_pal_literal_innovation_differs_and_is_worse():
    if not PAL_FILE.exists():
        pytest.skip("unavailable-locally: nasa/PrognosticsAlgorithmLibrary KalmanFilter.m not found")
    src = PAL_FILE.read_text(encoding="utf-8", errors="replace")
    assert "zk = z - (KF.C*KF.x + KF.D*u);" in src                  # the discrepancy is still in the file
    dt, q, r = 0.01, 2.0, 4e-6
    t, truth, z = _data()
    out = {}
    for tb in (False, True):
        pal = PalKalmanFilter(*_pal_model(dt, q, r), textbook=tb)
        pal.initialize(t[0], [z[0], 0.0], [0.0])
        xs = []
        for tk, zk in zip(t[1:], z[1:]):
            pal.estimate(tk, [0.0], zk)
            xs.append(pal.x.ravel().copy())
        out[tb] = np.array(xs)
    rate_true = 0.4 * 2 * np.pi * 0.3 * np.cos(2 * np.pi * 0.3 * t[1:]) + 0.2
    e_lit = np.sqrt(np.mean((out[False][200:, 1] - rate_true[200:]) ** 2))
    e_tb = np.sqrt(np.mean((out[True][200:, 1] - rate_true[200:]) ** 2))
    assert np.max(np.abs(out[False] - out[True])) > 1e-3
    assert e_lit > e_tb
