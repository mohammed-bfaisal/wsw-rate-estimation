"""Error statistics shared by E7-E10 (no experiment-specific logic)."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import quat as Q


def summary(x, percentile: float = 95.0) -> dict[str, Any]:
    """mean, RMS, std, p95, max (of |x| for p95/max) and n of a 1-D sample; NaN-safe; empty -> n = 0."""
    a = np.asarray(x, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "mean": None, "rms": None, "std": None, f"p{percentile:g}": None, "max": None}
    return {"n": int(a.size), "mean": float(a.mean()), "rms": float(np.sqrt(np.mean(a * a))),
            "std": float(a.std()), f"p{percentile:g}": float(np.percentile(np.abs(a), percentile)),
            "max": float(np.abs(a).max())}


def vector_residuals(pred, meas) -> dict[str, np.ndarray]:
    """Residual r = meas - pred per row, its norm, and the angle (degrees) between the two vectors."""
    p = np.asarray(pred, float)
    m = np.asarray(meas, float)
    r = m - p
    cr = np.linalg.norm(np.cross(p, m), axis=-1)
    dt = np.sum(p * m, axis=-1)
    return {"residual": r, "norm": np.linalg.norm(r, axis=-1), "angle_deg": np.degrees(np.arctan2(cr, dt))}


def residual_report(pred, meas) -> dict[str, Any]:
    """Statistics of :func:`vector_residuals`: norm and angle summaries plus per-axis bias and RMS."""
    v = vector_residuals(pred, meas)
    r = v["residual"]
    out: dict[str, Any] = {"norm_mps2": summary(v["norm"]), "angle_deg": summary(v["angle_deg"])}
    if r.size:
        out["bias_xyz"] = [float(x) for x in np.nanmean(r, axis=0)]
        out["rms_xyz"] = [float(x) for x in np.sqrt(np.nanmean(r * r, axis=0))]
    else:
        out["bias_xyz"] = out["rms_xyz"] = None
    return out


def attitude_error_deg(q_est, q_ref) -> np.ndarray:
    """Rotation angle between two attitude series (degrees)."""
    return np.degrees(Q.angle_between(q_est, q_ref))


def worst_median_spread(values) -> dict[str, float]:
    """For sweeps: median, worst (max, the metric is an error), spread (max - min)."""
    a = np.asarray(values, float)
    return {"median": float(np.median(a)), "worst": float(a.max()), "spread": float(a.max() - a.min()),
            "n": int(a.size)}
