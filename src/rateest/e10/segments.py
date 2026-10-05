"""Segment labelling (task 10.1): hover / slow rotation / fast rotation, and the translation exclusion rule.

The gyro is used HERE, for labelling only (which samples belong to which manoeuvre, so metrics can be reported
per segment). It never reaches the estimator: :mod:`rateest.e10.pipeline` builds the estimator input from the
accelerometer and magnetometer alone, and tests/unit/test_no_gyro_leak.py proves that perturbing the gyro leaves
the estimates bit-identical.

Rules (documented in docs/E10_METHOD.md):

* rotation rate magnitude |w| (deg/s), smoothed with a centred moving average of ``smooth_s``:
  hover if |w| < ``hover_max_dps`` (default 3), slow if < ``slow_max_dps`` (default 45), else fast;
* translation exclusion: the accelerometer angle is only valid when the specific force is gravity alone. A sample
  is marked ``translating`` (excluded from scoring) when the smoothed | |a| - g | exceeds ``accel_tol_mps2``
  (default 0.6 m/s^2, about 3.5 deg of apparent-vertical error for a horizontal acceleration: atan(0.6/9.81)).
  A pure in-place rotation about the sensor keeps |a| = g, so the rule does not reject it; a horizontal
  acceleration a_h raises |a| to sqrt(g^2 + a_h^2), so the rule catches a_h above ~3.5 m/s^2 directly and smaller
  ones only partly; the rule is a guard, not a guarantee, which is why the plan asks for in-place rotations.
* runs shorter than ``min_run_s`` are merged into their neighbour (no flicker labels).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.80665
LABELS = ("hover", "slow", "fast", "translating")


@dataclass(frozen=True)
class SegmentRule:
    hover_max_dps: float = 3.0
    slow_max_dps: float = 45.0
    accel_tol_mps2: float = 0.6
    smooth_s: float = 0.5
    min_run_s: float = 0.5


def _movavg(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x.copy()
    x = np.where(np.isfinite(x), x, 0.0)
    k = np.ones(n) / n
    pad = n // 2
    xp = np.pad(x, (pad, n - 1 - pad), mode="edge")
    return np.convolve(xp, k, mode="valid")


def _dt(t: np.ndarray) -> float:
    d = np.diff(np.asarray(t, float))
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if len(d) else 0.01


def translating_mask(t, acc, rule: SegmentRule = SegmentRule()) -> np.ndarray:
    """True where the accelerometer norm says the platform is accelerating (accel angle invalid)."""
    a = np.asarray(acc, float)
    dev = np.abs(np.linalg.norm(a, axis=1) - G)
    n = max(1, int(round(rule.smooth_s / _dt(t))))
    return _movavg(dev, n) > rule.accel_tol_mps2


def _merge_short(labels: np.ndarray, min_n: int) -> np.ndarray:
    out = labels.copy()
    if min_n <= 1 or len(out) == 0:
        return out
    changed = True
    while changed:
        changed = False
        starts = np.r_[0, np.flatnonzero(out[1:] != out[:-1]) + 1]
        ends = np.r_[starts[1:], len(out)]
        for s, e in zip(starts, ends):
            if e - s < min_n and (e - s) < len(out):
                left = out[s - 1] if s > 0 else None
                right = out[e] if e < len(out) else None
                out[s:e] = left if left is not None else right
                changed = True
                break
    return out


def label_from_gyro(t, gyro_dps, acc=None, rule: SegmentRule = SegmentRule()) -> np.ndarray:
    """Per-sample label in LABELS. LABELLING ONLY: never pass the result's source (the gyro) to an estimator."""
    w = np.linalg.norm(np.asarray(gyro_dps, float), axis=1)
    n = max(1, int(round(rule.smooth_s / _dt(t))))
    ws = _movavg(w, n)
    lab = np.where(ws < rule.hover_max_dps, "hover", np.where(ws < rule.slow_max_dps, "slow", "fast")).astype(object)
    lab = _merge_short(lab, max(1, int(round(rule.min_run_s / _dt(t)))))
    if acc is not None:
        lab = np.where(translating_mask(t, acc, rule), "translating", lab).astype(object)
    return lab


def label_from_plan(t, segments: list[dict], rates_dps: list[float] | None = None,
                    rule: SegmentRule = SegmentRule()) -> np.ndarray:
    """Labels from a scenario's motion plan ({kind, t_start, t_end[, rate_dps]}): hover/hold -> hover, rotations ->
    slow or fast by their commanded rate. Used for twin runs where the chip's gyro registers read zero (M4G)."""
    tt = np.asarray(t, float)
    out = np.full(tt.shape, "", dtype=object)
    for i, s in enumerate(segments):
        end = float(s["t_end"])
        m = (tt >= float(s["t_start"])) & ((tt < end) | ((i == len(segments) - 1) & (tt <= end + 1e-9)))
        kind = str(s["kind"])
        rate = s.get("rate_dps", rates_dps[i] if rates_dps else None)
        if kind in ("hover", "hold"):
            out[m] = "hover"
        elif kind in ("forward",):
            out[m] = "translating"
        elif rate is not None:
            out[m] = "slow" if abs(float(rate)) < rule.slow_max_dps else "fast"
        else:
            out[m] = "slow"
    return out


def runs(labels) -> list[tuple[str, int, int]]:
    """Contiguous runs (label, start, end_exclusive)."""
    lab = np.asarray(labels, dtype=object)
    if len(lab) == 0:
        return []
    starts = np.r_[0, np.flatnonzero(lab[1:] != lab[:-1]) + 1]
    ends = np.r_[starts[1:], len(lab)]
    return [(str(lab[s]), int(s), int(e)) for s, e in zip(starts, ends)]
