"""E10 metrics (task 10.4). The reference rate is the gyro (or the twin's truth rate); it is used here for SCORING
only, after estimation. Rates in, rates out in the caller's unit (the report uses deg/s).

* ``rmse``, ``bias``: against the reference on a mask (a segment);
* ``noise_std``: standard deviation of the ESTIMATE on the hover segment (no motion, so it is pure noise);
* ``lag_xcorr``: delay that maximises the cross-correlation of estimate and reference (parabolic peak
  interpolation; uncertainty from a block jackknife);
* ``lag_phase``: phase of the cross-spectrum at the dominant reference frequency converted to time,
  lag = -phase / (2 pi f), with the standard error from coherence, sigma_phi = sqrt(1 - g^2) / (|g| sqrt(2 n_d))
  (Bendat & Piersol, Random Data, 4th ed., eq. 9.52; n_d = number of Welch segments);
* ``step_response_10_90``: rise time of the estimate between 10 % and 90 % of a rate step (synthetic input);
* ``ramp_lag``: steady-state time lag when the reference rate is a ramp: (reference - estimate) / ramp slope.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _m(est, ref, mask=None):
    e, r = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(e) & np.isfinite(r)
    if mask is not None:
        ok &= np.asarray(mask, bool)
    return e[ok], r[ok]


def rmse(est, ref, mask=None) -> float:
    e, r = _m(est, ref, mask)
    return float(np.sqrt(np.mean((e - r) ** 2))) if len(e) else float("nan")


def bias(est, ref, mask=None) -> float:
    e, r = _m(est, ref, mask)
    return float(np.mean(e - r)) if len(e) else float("nan")


def noise_std(est, mask=None) -> float:
    e = np.asarray(est, float)
    ok = np.isfinite(e) if mask is None else np.isfinite(e) & np.asarray(mask, bool)
    return float(np.std(e[ok], ddof=1)) if ok.sum() > 2 else float("nan")


def _dt(t) -> float:
    d = np.diff(np.asarray(t, float))
    return float(np.median(d[d > 0]))


def _xcorr_lag(e: np.ndarray, r: np.ndarray, max_lag: int) -> float:
    from scipy.signal import correlate

    e = e - e.mean()
    r = r - r.mean()
    n = len(e)
    lags = np.arange(-max_lag, max_lag + 1)
    full = correlate(e, r, mode="full", method="fft")      # index n - 1 is lag 0; c[L] = sum e[i + L] r[i]
    c = full[n - 1 - max_lag:n + max_lag]
    i = int(np.argmax(c))
    frac = 0.0
    if 0 < i < len(c) - 1:
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        if den != 0:
            frac = 0.5 * (c[i - 1] - c[i + 1]) / den
    return float(lags[i] + frac)


def lag_xcorr(t, est, ref, mask=None, max_lag_s: float = 1.0, blocks: int = 6) -> dict[str, float]:
    """Delay (s) of the estimate behind the reference; positive = the estimate lags. Samples are assumed uniformly
    spaced (median dt); NaN and masked samples are replaced by the mean so the timeline stays intact."""
    dt = _dt(t)
    e, r = np.asarray(est, float).copy(), np.asarray(ref, float).copy()
    ok = np.isfinite(e) & np.isfinite(r)
    if mask is not None:
        ok &= np.asarray(mask, bool)
    if ok.sum() < 10 or np.std(r[ok]) == 0:
        return {"lag_s": float("nan"), "sigma_s": float("nan"), "n": int(ok.sum())}
    e[~ok], r[~ok] = e[ok].mean(), r[ok].mean()
    first, last = np.flatnonzero(ok)[[0, -1]]
    e, r = e[first:last + 1], r[first:last + 1]
    max_lag = max(1, int(round(max_lag_s / dt)))
    lag = _xcorr_lag(e, r, max_lag) * dt
    # block jackknife for the uncertainty
    n = len(e)
    edges = np.linspace(0, n, blocks + 1).astype(int)
    jk = []
    for b in range(blocks):
        keep = np.r_[0:edges[b], edges[b + 1]:n]
        if len(keep) > 4 * max_lag and np.std(r[keep]) > 0:
            jk.append(_xcorr_lag(e[keep], r[keep], max_lag) * dt)
    sig = float(np.sqrt((len(jk) - 1) / len(jk) * np.sum((np.array(jk) - np.mean(jk)) ** 2))) if len(jk) > 2 else float("nan")
    return {"lag_s": float(lag), "sigma_s": max(sig, dt / np.sqrt(12.0)), "n": int(ok.sum())}


def dominant_frequency(t, ref) -> float:
    r = np.asarray(ref, float)
    r = np.where(np.isfinite(r), r, np.nanmean(r))
    r = r - r.mean()
    f = np.fft.rfftfreq(len(r), _dt(t))
    p = np.abs(np.fft.rfft(r * np.hanning(len(r)))) ** 2
    p[0] = 0
    return float(f[int(np.argmax(p))])


def lag_phase(t, est, ref, freq: float | None = None, nperseg: int | None = None) -> dict[str, float]:
    """Lag (s) from the cross-spectrum phase at the dominant reference frequency (or ``freq``) with its standard
    error from the coherence. Positive = the estimate lags."""
    from scipy.signal import coherence, csd

    dt = _dt(t)
    e, r = np.asarray(est, float).copy(), np.asarray(ref, float).copy()
    ok = np.isfinite(e) & np.isfinite(r)
    e[~ok], r[~ok] = (np.mean(e[ok]) if ok.any() else 0.0), (np.mean(r[ok]) if ok.any() else 0.0)
    f0 = dominant_frequency(t, r) if freq is None else float(freq)
    if not np.isfinite(f0) or f0 <= 0:
        return {"lag_s": float("nan"), "sigma_s": float("nan"), "freq_hz": f0, "coherence": float("nan")}
    fs = 1.0 / dt
    if nperseg is None:
        nperseg = int(min(len(r), max(256, 4 * fs / f0)))
    nperseg = min(nperseg, len(r))
    f, pxy = csd(r, e, fs=fs, nperseg=nperseg)
    _, coh = coherence(r, e, fs=fs, nperseg=nperseg)
    k = int(np.argmin(np.abs(f - f0)))
    phase = float(np.angle(pxy[k]))           # phase of E relative to R: negative when E lags
    g2 = float(np.clip(coh[k], 1e-12, 1.0))
    nd = max(1, int(2 * len(r) / nperseg - 1))  # Welch with 50 % overlap
    sig_phi = float(np.sqrt(1 - g2) / (np.sqrt(g2) * np.sqrt(2 * nd)))
    w = 2 * np.pi * f[k]
    return {"lag_s": -phase / w, "sigma_s": sig_phi / w, "freq_hz": float(f[k]), "coherence": g2}


def step_response_10_90(t, est, t_step: float, before: float, after: float) -> dict[str, float]:
    """10-90 % rise time of ``est`` after a step in the reference at ``t_step`` from ``before`` to ``after``; also
    the delay to 50 % and the overshoot (fraction of the step)."""
    tt, e = np.asarray(t, float), np.asarray(est, float)
    span = after - before
    m = tt >= t_step
    frac = (e[m] - before) / span
    tm = tt[m]

    def first(level: float) -> float:
        idx = np.flatnonzero(frac >= level)
        if len(idx) == 0:
            return float("nan")
        i = idx[0]
        if i == 0:
            return float(tm[0])
        f0, f1 = frac[i - 1], frac[i]
        return float(tm[i - 1] + (level - f0) / (f1 - f0) * (tm[i] - tm[i - 1]))

    t10, t50, t90 = first(0.1), first(0.5), first(0.9)
    return {"rise_10_90_s": t90 - t10, "delay_50_s": t50 - t_step,
            "overshoot": float(np.nanmax(frac) - 1.0) if len(frac) else float("nan")}


def ramp_lag(t, est, ref, mask=None) -> float:
    """Steady time lag (s) for a ramp in the reference rate: mean of (ref - est) / d(ref)/dt on the mask."""
    tt, e, r = np.asarray(t, float), np.asarray(est, float), np.asarray(ref, float)
    slope = np.gradient(r, tt)
    ok = np.isfinite(e) & np.isfinite(r) & (np.abs(slope) > 1e-9)
    if mask is not None:
        ok &= np.asarray(mask, bool)
    return float(np.mean((r[ok] - e[ok]) / slope[ok])) if ok.any() else float("nan")


def score_segments(t, est, ref, labels, hover_label: str = "hover",
                   segments: tuple[str, ...] = ("hover", "slow", "fast")) -> dict[str, Any]:
    """Per-segment RMSE and bias, hover noise, and whole-run lag (xcorr and phase) for one estimator."""
    lab = np.asarray(labels, dtype=object)
    usable = lab != "translating"
    out: dict[str, Any] = {"segments": {}}
    for s in segments:
        m = lab == s
        out["segments"][s] = {"n": int(m.sum()), "rmse": rmse(est, ref, m), "bias": bias(est, ref, m)}
    out["noise_std_hover"] = noise_std(est, lab == hover_label)
    out["rmse_all"] = rmse(est, ref, usable)
    out["lag_xcorr"] = lag_xcorr(t, est, ref, usable)
    out["lag_phase"] = lag_phase(t, est, ref)
    return out
