"""Constant-velocity Kalman filter for angular rate from angle-only measurements (task 10.2). No gyro input.

Model (Experiment 10 of the WSW 2026 brief), state x = [theta; omega]:

    A_k = [[1, dt_k], [0, 1]]          (no control input; dt_k = t_k - t_{k-1} taken from the TIMESTAMPS)
    H   = [1, 0]
    predict:  x_pred = A x[k-1],   P_pred = A P[k-1] A^T + Q_k
    update:   K = P_pred H^T (H P_pred H^T + R)^-1,   x[k] = x_pred + K (z[k] - H x_pred),
              P[k] = (I - K H) P_pred   (applied in the Joseph form for numerical symmetry)

Process noise, stated explicitly: the standard discretised continuous white-noise ACCELERATION model (angular
acceleration is white with power spectral density q, so the jerk is unbounded; Bar-Shalom, Li & Kirubarajan 2001,
sec. 6.2.2, "CWNA"):

    Q_k = q * [[dt^3/3, dt^2/2], [dt^2/2, dt]]          kind="cwna" (default), q in rad^2/s^3

and, for comparison, the simpler diagonal form Q_k = q * diag(dt^3/3, dt) (kind="diag": the same diagonal without
the angle/rate correlation). R is the angle measurement variance (rad^2), taken from the static (hover) segment of
the angle itself (:func:`r_from_static`).

Missing samples (NaN z) are handled by predicting without an update. Uneven dt is handled exactly because A and Q
are rebuilt from every timestamp difference.

Two implementations that must agree to machine precision (tests/unit/test_kf_rate.py):

* :func:`kf_rate_batch` vectorised over CHANNELS: z may be (N,) or (N, M) and q may be a scalar or (M,), so one
  call runs M filters at once (three axes, or a whole q sweep); the 2x2 algebra is written out in closed form;
* :class:`KFRateStream`: one filter, one sample at a time (what would run on board).

NASA-INSPIRATION:
  source:   nasa/PrognosticsAlgorithmLibrary@1a7b7171d1b38c87f17a47aa539fd179ca1bb1cf  MATLAB/+Observers/KalmanFilter.m::estimate
  licence:  NASA Open Source Agreement 1.3 (LICENSE.pdf)
  role:     ORACLE
  what we took:   nothing copied; the predict/update arithmetic is ported from reading (MATLAB spec only) into
                  tests/oracle/test_oracle_kalman.py and must reproduce our sequences.
  what we changed and why: PAL forms the innovation from the previous posterior (z - C x[k-1]) instead of the
                  prediction (z - C A x[k-1]); exact only when A = I. We use the textbook innovation (see
                  docs/ORACLE_FINDINGS.md, E9E10-PAL-KF) and also rebuild A and Q from every timestamp.
  verified by:    tests/oracle/test_oracle_kalman.py
NASA-INSPIRATION:
  source:   nasa/OnAIR@e8af1187203dbda3af00fbf3b1eec05103996e01  plugins/kalman/kalman_plugin.py::Plugin.__init__
  licence:  NASA Open Source Agreement 1.3 (GSC-19165-1)
  role:     DESIGN-REFERENCE
  what we took:   the same model structure: transition [[1, 1], [0, 1]] (dt = 1 sample) and measurement [1, 0].
  what we changed and why: dt from timestamps, CWNA process noise instead of 0.1 I, R measured, and the initial
                  state passed explicitly (OnAIR's initial value is discarded; tools/nasa_oracles finding).
  verified by:    tests/oracle/test_oracle_onair_structure.py
NASA-INSPIRATION:
  source:   nasa-itc/42@edc7457615c81e6b969a5c61c03aaf67df7e763d  Kit/Source/fswkit.c::UDUFactor, UDMeasUpdate, UDTimeUpdate
  licence:  NOSA-1.3 (License/NASA Open Source Software Agreement.pdf)
  role:     ORACLE
  what we took:   nothing copied; the Bierman U-D factorised filter is ported from reading into
                  tests/oracle/test_oracle_42_ud.py and must reproduce our diagonal-Q sequences.
  what we changed and why: we keep the plain covariance form (Joseph update) because a 2-state filter in float64
                  has no conditioning problem; 42's UDTimeUpdate needs two lines restored to work
                  (docs/ORACLE_FINDINGS.md, E10-42-UDTIME).
  verified by:    tests/oracle/test_oracle_42_ud.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_P0_RATE = np.radians(200.0) ** 2      # initial rate variance: (200 deg/s)^2, i.e. "unknown"


def process_noise(q, dt, kind: str = "cwna") -> np.ndarray:
    """Q for one step: (..., 2, 2). ``kind`` = "cwna" (full white-acceleration matrix) or "diag"."""
    q = np.asarray(q, float)
    dt = np.asarray(dt, float)
    q11 = q * dt ** 3 / 3.0
    q22 = q * dt
    q12 = q * dt ** 2 / 2.0 if kind == "cwna" else np.zeros(np.broadcast(q, dt).shape)
    if kind not in ("cwna", "diag"):
        raise ValueError(f"kind must be 'cwna' or 'diag', got {kind!r}")
    q11, q12, q22 = np.broadcast_arrays(q11, q12, q22)
    return np.stack([np.stack([q11, q12], -1), np.stack([q12, q22], -1)], -2)


def r_from_static(theta, mask=None, detrend: bool = True) -> float:
    """Measurement variance R (rad^2) from the static segment of the angle (``mask`` True = static). A linear trend
    is removed first so a slow drift of the reference is not counted as noise."""
    th = np.asarray(theta, float)
    if mask is not None:
        th = th[np.asarray(mask, bool)]
    th = th[np.isfinite(th)]
    if len(th) < 5:
        raise ValueError("need at least 5 finite static samples to estimate R")
    if detrend:
        k = np.arange(len(th), dtype=float)
        th = th - np.polyval(np.polyfit(k, th, 1), k)
    return float(np.var(th, ddof=1))


@dataclass
class KFResult:
    """Filter output; arrays are (N,) for one channel or (N, M) for M channels."""

    t: np.ndarray
    theta: np.ndarray
    omega: np.ndarray
    p_theta: np.ndarray        # P[0, 0]
    p_cross: np.ndarray        # P[0, 1]
    p_omega: np.ndarray        # P[1, 1]
    innovation: np.ndarray     # z - H x_pred (NaN where z was missing)
    s: np.ndarray              # innovation variance H P_pred H^T + R
    gain_theta: np.ndarray     # K[0]
    gain_omega: np.ndarray     # K[1]

    @property
    def nis(self) -> np.ndarray:
        """Normalised innovation squared nu^2 / S (chi-square with 1 dof when the filter is consistent)."""
        return self.innovation ** 2 / self.s


def _prep(t, z, q, r):
    t = np.asarray(t, float)
    z = np.asarray(z, float)
    single = z.ndim == 1
    z2 = z[:, None] if single else z
    m = z2.shape[1]
    qv = np.broadcast_to(np.asarray(q, float), (m,)).astype(float)
    rv = np.broadcast_to(np.asarray(r, float), (m,)).astype(float)
    if len(t) != len(z2):
        raise ValueError("t and z lengths differ")
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        raise ValueError("timestamps must be strictly increasing")
    return t, z2, qv, rv, single, m


def _scalar_loop(dts, zs, q, r, cw, th, om, a, b, c, out) -> None:
    rows = []
    for k, (dt, z) in enumerate(zip(dts, zs)):
        if k > 0:
            th = th + dt * om
            a, b, c = a + 2 * dt * b + dt * dt * c + q * dt ** 3 / 3.0, b + dt * c + cw * q * dt ** 2 / 2.0, c + q * dt
        s_ = a + r
        k0, k1 = a / s_, b / s_
        nu = z - th
        th, om = th + k0 * nu, om + k1 * nu
        a, b, c = ((1 - k0) ** 2 * a + k0 * k0 * r, (1 - k0) * (b - k1 * a) + k0 * k1 * r,
                   c - 2 * k1 * b + k1 * k1 * a + k1 * k1 * r)
        rows.append((th, om, a, b, c, nu, s_, k0, k1))
    arr = np.array(rows, float)
    for i, key in enumerate(("theta", "omega", "a", "b", "c", "nu", "s", "k0", "k1")):
        out[key][:, 0] = arr[:, i]


def kf_rate_batch(t, z, q, r, kind: str = "cwna", x0=None, p0=None) -> KFResult:
    """Run the constant-velocity KF over a whole series, vectorised over channels.

    t: (N,) seconds, strictly increasing (uneven spacing allowed). z: (N,) or (N, M) angles (rad; NaN = missing).
    q: process-noise PSD (rad^2/s^3), scalar or (M,). r: measurement variance (rad^2), scalar or (M,).
    x0: initial state (2,) or (M, 2); default [first finite z, 0]. p0: initial covariance (2, 2); default
    diag(r, (200 deg/s)^2).
    """
    t, z2, qv, rv, single, m = _prep(t, z, q, r)
    n = len(t)
    # state and covariance per channel, written out (P symmetric: a = P00, b = P01, c = P11)
    if p0 is None:
        p0a = None
    else:
        p0a = np.asarray(p0, float)
    a0 = rv.copy() if p0a is None else np.full(m, p0a[0, 0])
    b0 = np.zeros(m) if p0a is None else np.full(m, p0a[0, 1])
    c0 = np.full(m, DEFAULT_P0_RATE) if p0a is None else np.full(m, p0a[1, 1])
    a, b, c = a0.copy(), b0.copy(), c0.copy()
    if x0 is None:
        # each channel starts at its first finite sample: x = [z, 0] (NaN output before it)
        th, om = np.zeros(m), np.zeros(m)
        started = np.zeros(m, bool)
    else:
        x0a = np.broadcast_to(np.asarray(x0, float), (m, 2))
        th, om = x0a[:, 0].copy(), x0a[:, 1].copy()
        started = np.ones(m, bool)
    out = {k: np.full((n, m), np.nan) for k in ("theta", "omega", "a", "b", "c", "nu", "s", "k0", "k1")}
    if np.isfinite(z2).all():
        # fast path (no gaps): the same equations without the per-sample masking
        if x0 is None:
            th = z2[0].copy()
        dts = np.diff(t, prepend=t[0])
        cw = 1.0 if kind == "cwna" else 0.0
        if m == 1:   # one channel: plain floats are ~10x faster than size-1 arrays; identical equations
            _scalar_loop(dts.tolist(), z2[:, 0].tolist(), float(qv[0]), float(rv[0]), cw, float(th[0]),
                         float(om[0]), float(a[0]), float(b[0]), float(c[0]), out)
            n_vec = 0
        else:
            n_vec = n
        for k in range(n_vec):
            if k > 0:
                dt = dts[k]
                th = th + dt * om
                a, b, c = a + 2 * dt * b + dt * dt * c + qv * dt ** 3 / 3.0, b + dt * c + cw * qv * dt ** 2 / 2.0,                     c + qv * dt
            s_ = a + rv
            k0, k1 = a / s_, b / s_
            nu = z2[k] - th
            th, om = th + k0 * nu, om + k1 * nu
            a, b, c = ((1 - k0) ** 2 * a + k0 * k0 * rv, (1 - k0) * (b - k1 * a) + k0 * k1 * rv,
                       c - 2 * k1 * b + k1 * k1 * a + k1 * k1 * rv)
            out["theta"][k], out["omega"][k], out["a"][k], out["b"][k], out["c"][k] = th, om, a, b, c
            out["nu"][k], out["s"][k], out["k0"][k], out["k1"][k] = nu, s_, k0, k1
        loop = range(0)
    else:
        loop = range(n)
    for k in loop:
        zk = z2[k]
        ok = np.isfinite(zk)
        if k > 0:
            dt = t[k] - t[k - 1]
            q11, q12, q22 = qv * dt ** 3 / 3.0, (qv * dt ** 2 / 2.0 if kind == "cwna" else 0.0 * qv), qv * dt
            th = np.where(started, th + dt * om, th)
            a, b, c = (np.where(started, a + 2 * dt * b + dt * dt * c + q11, a),
                       np.where(started, b + dt * c + q12, b), np.where(started, c + q22, c))
        new = ~started & ok
        if new.any():
            th, om = np.where(new, np.where(ok, zk, 0.0), th), np.where(new, 0.0, om)
            started = started | new
        ok = ok & started
        s = a + rv
        k0, k1 = a / s, b / s
        nu = np.where(ok, zk - th, np.nan)
        nu0 = np.where(ok, nu, 0.0)
        th = th + np.where(ok, k0 * nu0, 0.0)
        om = om + np.where(ok, k1 * nu0, 0.0)
        # Joseph form for H = [1, 0]: P+ = (I-KH) P (I-KH)^T + K R K^T
        a_n = (1 - k0) ** 2 * a + k0 * k0 * rv
        b_n = (1 - k0) * (b - k1 * a) + k0 * k1 * rv
        c_n = c - 2 * k1 * b + k1 * k1 * a + k1 * k1 * rv
        a, b, c = np.where(ok, a_n, a), np.where(ok, b_n, b), np.where(ok, c_n, c)
        nan = np.full(m, np.nan)
        out["theta"][k], out["omega"][k] = np.where(started, th, nan), np.where(started, om, nan)
        out["a"][k], out["b"][k], out["c"][k] = (np.where(started, a, nan), np.where(started, b, nan),
                                                 np.where(started, c, nan))
        out["nu"][k], out["s"][k] = nu, np.where(started, s, nan)
        out["k0"][k], out["k1"][k] = (np.where(ok, k0, np.where(started, 0.0, nan)),
                                      np.where(ok, k1, np.where(started, 0.0, nan)))

    def sh(x):
        return x[:, 0] if single else x

    return KFResult(t, sh(out["theta"]), sh(out["omega"]), sh(out["a"]), sh(out["b"]), sh(out["c"]),
                    sh(out["nu"]), sh(out["s"]), sh(out["k0"]), sh(out["k1"]))


class KFRateStream:
    """Step-wise version (one channel): ``step(t, z) -> (theta, omega)``. Same arithmetic as the batch filter,
    written with explicit 2x2 matrices so it reads like the textbook equations."""

    H = np.array([[1.0, 0.0]])

    def __init__(self, q: float, r: float, kind: str = "cwna", x0=None, p0=None) -> None:
        self.q, self.r, self.kind = float(q), float(r), kind
        self.x = None if x0 is None else np.asarray(x0, float).reshape(2).copy()
        self.P = (np.diag([self.r, DEFAULT_P0_RATE]) if p0 is None else np.asarray(p0, float).copy())
        self.t: float | None = None
        self.last_innovation = float("nan")
        self.last_s = float("nan")
        self.last_gain = np.zeros(2)

    def step(self, t: float, z: float) -> tuple[float, float]:
        if self.x is None:
            if not np.isfinite(z):
                return float("nan"), float("nan")
            self.x = np.array([float(z), 0.0])
        if self.t is not None:
            dt = float(t) - self.t
            if dt <= 0:
                raise ValueError("timestamps must be strictly increasing")
            A = np.array([[1.0, dt], [0.0, 1.0]])
            self.x = A @ self.x
            self.P = A @ self.P @ A.T + process_noise(self.q, dt, self.kind)
        self.t = float(t)
        S = float((self.H @ self.P @ self.H.T)[0, 0] + self.r)
        self.last_s = S
        if np.isfinite(z):
            K = (self.P @ self.H.T / S).reshape(2)
            nu = float(z) - float((self.H @ self.x)[0])
            self.x = self.x + K * nu
            IKH = np.eye(2) - np.outer(K, self.H)
            self.P = IKH @ self.P @ IKH.T + np.outer(K, K) * self.r
            self.last_innovation, self.last_gain = nu, K
        else:
            self.last_innovation, self.last_gain = float("nan"), np.zeros(2)
        return float(self.x[0]), float(self.x[1])


def kf_rate_stream(t, z, q: float, r: float, kind: str = "cwna", x0=None, p0=None) -> KFResult:
    """Run :class:`KFRateStream` over a series (for the equivalence test and for streaming use)."""
    f = KFRateStream(q, r, kind, x0, p0)
    rows = []
    for tk, zk in zip(np.asarray(t, float), np.asarray(z, float)):
        if f.x is None and not np.isfinite(zk):
            rows.append([np.nan] * 9)
            continue
        th, om = f.step(tk, zk)
        rows.append([th, om, f.P[0, 0], f.P[0, 1], f.P[1, 1], f.last_innovation, f.last_s, *f.last_gain])
    a = np.array(rows, float).reshape(-1, 9)
    return KFResult(np.asarray(t, float), *[a[:, i] for i in range(9)])


# ------------------------------------------------------------------ consistency statistics
def nis_stats(result: KFResult, mask=None, window: int | None = None) -> dict[str, float]:
    """Innovation consistency (one channel): mean NIS and its two-sided 95 % chi-square band for the number of
    samples used, fraction of samples whose NIS lies inside the per-sample 95 % band [0.00098, 5.024] (1 dof), and
    the lag-1 autocorrelation of the normalised innovation (whiteness; |rho1| < 1.96/sqrt(N) when white)."""
    from scipy.stats import chi2

    nis = np.asarray(result.nis, float)
    nu = np.asarray(result.innovation, float) / np.sqrt(np.asarray(result.s, float))
    m = np.isfinite(nis)
    if mask is not None:
        m &= np.asarray(mask, bool)
    if window:
        m[:window] = False
    n = int(m.sum())
    if n < 3:
        return {"n": n, "mean_nis": float("nan"), "lo95": float("nan"), "hi95": float("nan"),
                "consistent": False, "frac_in_band": float("nan"), "rho1": float("nan"), "rho1_bound": float("nan")}
    mean = float(nis[m].mean())
    lo, hi = float(chi2.ppf(0.025, n) / n), float(chi2.ppf(0.975, n) / n)
    pl, ph = chi2.ppf(0.025, 1), chi2.ppf(0.975, 1)
    v = nu[m] - nu[m].mean()
    rho1 = float(np.dot(v[1:], v[:-1]) / np.dot(v, v)) if np.dot(v, v) > 0 else 0.0
    return {"n": n, "mean_nis": mean, "lo95": lo, "hi95": hi, "consistent": bool(lo <= mean <= hi),
            "frac_in_band": float(np.mean((nis[m] >= pl) & (nis[m] <= ph))), "rho1": rho1,
            "rho1_bound": float(1.96 / np.sqrt(n))}


# ------------------------------------------------------------------ steady state
def steady_state_riccati(q: float, r: float, dt: float, kind: str = "cwna", tol: float = 1e-15,
                         max_iter: int = 200000) -> dict[str, np.ndarray]:
    """Steady-state predicted covariance P_pred, gain K and posterior P by iterating the Riccati recursion
    P_pred = A P A^T + Q, K = P_pred H^T / (H P_pred H^T + r), P = (I - K H) P_pred until it stops changing."""
    A = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Qm = process_noise(q, dt, kind)
    P = np.diag([r, DEFAULT_P0_RATE])
    for _ in range(max_iter):
        Pp = A @ P @ A.T + Qm
        Kk = Pp @ H.T / float((H @ Pp @ H.T)[0, 0] + r)
        Pn = (np.eye(2) - Kk @ H) @ Pp
        if np.max(np.abs(Pn - P)) <= tol * max(1.0, float(np.max(np.abs(P)))):
            P = Pn
            break
        P = Pn
    Pp = A @ P @ A.T + Qm
    Kk = Pp @ H.T / float((H @ Pp @ H.T)[0, 0] + r)
    return {"P_pred": Pp, "K": Kk.reshape(2), "P": (np.eye(2) - Kk @ H) @ Pp}


def alpha_beta_from_kf(q: float, r: float, dt: float, kind: str = "cwna") -> tuple[float, float]:
    """(alpha, beta) of the alpha-beta filter equal to the steady-state KF: alpha = K0, beta = K1 * dt."""
    k = steady_state_riccati(q, r, dt, kind)["K"]
    return float(k[0]), float(k[1] * dt)
