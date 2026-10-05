"""Baseline rate estimators from angle samples (task 10.3). No gyro input.

(a) backward difference  w[k] = (theta[k] - theta[k-1]) / (t[k] - t[k-1])                     causal
(b) centred difference   w[k] = (theta[k+1] - theta[k-1]) / (t[k+1] - t[k-1])                 NON-causal:
                         it uses the next sample, so it is shown only as an upper bound on what differencing
                         can do with zero lag
(c) Savitzky-Golay first derivative of a cubic least-squares fit over a window of 2h+1 samples:
    * ``savgol_centred``: evaluated at the window centre (non-causal, lag-free; scipy.signal.savgol_filter);
    * ``savgol_causal``: the same cubic fit evaluated at the NEWEST sample (causal; scipy.signal.savgol_coeffs
      with pos = window-1), which is what an on-board smoother could do;
    * ``savgol_libsprite``: a re-implementation from reading of nasa/libSPRITE util/Smooth.cpp
      ``savgol_cubic_dx`` (see the provenance header and docs/ORACLE_FINDINGS.md: its weights are i / sum(i^2),
      which is the derivative of a LINEAR/QUADRATIC least-squares fit, not of a cubic one).
(d) alpha-beta filter: x_pred = x + dt v; r = z - x_pred; x = x_pred + alpha r; v = v + (beta / dt) r.

Alpha-beta equivalence (shown analytically here and by tests/unit/test_baselines.py): the Kalman update for
H = [1, 0] is x = x_pred + K (z - H x_pred) with K = [K0, K1]^T, i.e. theta = theta_pred + K0 r and
omega = omega_pred + K1 r with r = z - theta_pred. With constant dt the gain converges to the steady-state gain
K_inf of the discrete algebraic Riccati equation; with alpha = K0_inf and beta = K1_inf * dt the two recursions are
term-for-term identical. So the steady-state CV Kalman filter IS an alpha-beta filter whose (alpha, beta) are set
by q*dt^3/r (the tracking index); the Kalman machinery adds only the transient (time-varying K) and the
covariance (which gives NIS).

NASA-INSPIRATION:
  source:   nasa/libSPRITE@b49683d5727157945207a2cbf2b4a3ddee3fdfd3  util/Smooth.cpp::savgol_cubic_dx
  licence:  NASA Open Source Agreement 1.3 (license.pdf; the plan said "NASA Public License v1", the file says NOSA 1.3)
  role:     ORACLE
  what we took:   nothing copied; the weighting (sum of i * point divided by the table h[idx] = sum of i^2 over
                  the window, centre-of-window derivative, at most 25 points, odd count) re-implemented from reading.
  what we changed and why: per-second units (divide by dt) and a causal variant; the true cubic derivative comes
                  from scipy (savgol_coeffs, polyorder 3) because the libSPRITE weights are those of a linear fit.
  verified by:    tests/oracle/test_oracle_savgol.py
"""

from __future__ import annotations

import numpy as np


def _median_dt(t) -> float:
    d = np.diff(np.asarray(t, float))
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) == 0:
        raise ValueError("need at least two increasing timestamps")
    return float(np.median(d))


def backward_difference(t, theta) -> np.ndarray:
    """Causal first difference (rad/s); NaN at k = 0 and next to missing samples."""
    t = np.asarray(t, float)
    th = np.asarray(theta, float)
    out = np.full(th.shape, np.nan)
    out[1:] = (th[1:] - th[:-1]) / (t[1:] - t[:-1]).reshape((-1,) + (1,) * (th.ndim - 1))
    return out


def centred_difference(t, theta) -> np.ndarray:
    """Non-causal centred difference (rad/s); NaN at both ends. Upper bound only (uses the future sample)."""
    t = np.asarray(t, float)
    th = np.asarray(theta, float)
    out = np.full(th.shape, np.nan)
    out[1:-1] = (th[2:] - th[:-2]) / (t[2:] - t[:-2]).reshape((-1,) + (1,) * (th.ndim - 1))
    return out


def _check_window(window: int, polyorder: int) -> int:
    window = int(window)
    if window % 2 == 0:
        window += 1
    if window <= polyorder:
        raise ValueError(f"window {window} must exceed polyorder {polyorder}")
    return window


def savgol_centred(t, theta, window: int = 11, polyorder: int = 3) -> np.ndarray:
    """Savitzky-Golay derivative at the window centre (NON-causal), uniform dt assumed (median dt used)."""
    from scipy.signal import savgol_filter

    window = _check_window(window, polyorder)
    th = np.asarray(theta, float)
    if not np.isfinite(th).all():
        # missing samples (DEFECT-FIX, task 10.9): scipy's edge fit cannot take NaN; use the centre coefficients
        # in a sliding window instead, which gives NaN within half a window of a gap and of either end
        from numpy.lib.stride_tricks import sliding_window_view
        from scipy.signal import savgol_coeffs

        c = savgol_coeffs(window, polyorder, deriv=1, delta=_median_dt(t), use="dot")
        nan_out = np.full(th.shape, np.nan)
        if len(th) >= window:
            h = window // 2
            nan_out[h:len(th) - h] = sliding_window_view(th, window, axis=0) @ c
        return nan_out
    out = savgol_filter(th, window, polyorder, deriv=1, delta=_median_dt(t), axis=0, mode="interp")
    return np.asarray(out, float)


def savgol_causal(t, theta, window: int = 11, polyorder: int = 3) -> np.ndarray:
    """Causal Savitzky-Golay derivative: least-squares polynomial over the last ``window`` samples, differentiated
    at the newest sample. NaN for the first window-1 samples."""
    from scipy.signal import savgol_coeffs

    window = _check_window(window, polyorder)
    dt = _median_dt(t)
    # coefficients for samples ordered oldest..newest, derivative evaluated at the newest (pos = window - 1)
    c = savgol_coeffs(window, polyorder, deriv=1, delta=dt, pos=window - 1, use="dot")
    th = np.asarray(theta, float)
    out = np.full(th.shape, np.nan)
    if len(th) >= window:
        from numpy.lib.stride_tricks import sliding_window_view

        win = sliding_window_view(th, window, axis=0)         # (N - w + 1, ..., w)
        out[window - 1:] = win @ c
    return out


def libsprite_savgol_dx_window(points_newest_first) -> float:
    """One window, re-implemented from reading libSPRITE ``savgol_cubic_dx``: ``points(1)`` is the newest sample.

    Behaviour reproduced: np <= 1 -> 0; np < 5 -> (points(1) - points(np)) / 2; even np -> np - 1; np > 25 -> 25;
    sum over i = -idx..idx of i * points(np) with np counting down (so i = -idx pairs with the OLDEST sample),
    divided by h[idx] = sum of i^2. The result is a slope PER SAMPLE (no dt).
    """
    p = list(points_newest_first)
    npop = len(p)
    if npop <= 1:
        return 0.0
    if npop < 5:
        return (p[0] - p[npop - 1]) / 2.0
    if npop % 2 == 0:
        npop -= 1
    npop = min(npop, 25)
    idx = (npop - 1) // 2
    h = [0, 0, 10, 28, 60, 110, 182, 280, 408, 570, 770, 1012, 1300]
    total = 0.0
    k = npop
    for i in range(-idx, idx + 1):
        total += i * p[k - 1]
        k -= 1
    return total / float(h[idx])


def savgol_libsprite(t, theta, window: int = 11, causal: bool = True) -> np.ndarray:
    """libSPRITE-style derivative over a sliding window, in rad/s (per-sample slope / dt). ``causal``: the value is
    assigned to the newest sample of the window (what a flight loop calling it every cycle gets); otherwise to the
    window centre."""
    window = _check_window(window, 1)
    if window > 25:
        raise ValueError("libSPRITE uses at most 25 points")
    dt = _median_dt(t)
    th = np.asarray(theta, float)
    out = np.full(th.shape, np.nan)
    half = window // 2
    for k in range(window - 1, len(th)):
        seg = th[k - window + 1:k + 1][::-1]                  # newest first, as points(1) is the newest
        j = k if causal else k - half
        out[j] = libsprite_savgol_dx_window(seg) / dt
    return out


def alpha_beta(t, z, alpha: float, beta: float, x0=None) -> tuple[np.ndarray, np.ndarray]:
    """Alpha-beta tracker (theta, omega). x0 = (theta0, omega0); default (z[0], 0). Missing z -> predict only."""
    t = np.asarray(t, float)
    z = np.asarray(z, float)
    th_out, om_out = np.full(len(z), np.nan), np.full(len(z), np.nan)
    if x0 is None:
        th, om = float(z[0]), 0.0
        start = 1
        th_out[0], om_out[0] = th, om
    else:
        th, om = float(x0[0]), float(x0[1])
        start = 0
    dt0 = float(t[1] - t[0]) if len(t) > 1 else 1.0
    for k in range(start, len(z)):
        dt = t[k] - t[k - 1] if k > 0 else 0.0
        thp = th + dt * om
        if np.isfinite(z[k]):
            r = z[k] - thp
            th = thp + alpha * r
            om = om + (beta / (dt if dt > 0 else dt0)) * r     # k = 0 with x0 given: update only, nominal dt
        else:
            th = thp
        th_out[k], om_out[k] = th, om
    return th_out, om_out
