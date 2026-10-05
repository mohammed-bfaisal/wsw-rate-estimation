"""Run every estimator on the same angle series and score each against the reference rate (task 10.4).

Estimation sees ONLY ``t`` and the accel/mag ``angles``; the reference (gyro or twin truth) enters afterwards in
:func:`score_estimator`. Every estimator produces Euler-angle rates, mapped to body rates with the measured
angles, so all are compared with the gyro in the same (body) frame. Rates are reported in deg/s.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..filters import baselines as B
from ..filters.kf_rate import alpha_beta_from_kf, kf_rate_batch
from . import metrics as M
from .angles import euler_rates_to_body

#: name -> (causal?, description)
ESTIMATORS: dict[str, tuple[bool, str]] = {
    "kf": (True, "constant-velocity Kalman filter (CWNA Q)"),
    "backward_diff": (True, "backward difference"),
    "centred_diff": (False, "centred difference (non-causal upper bound)"),
    "sg_causal": (True, "Savitzky-Golay cubic, newest-sample derivative"),
    "sg_centred": (False, "Savitzky-Golay cubic, centre derivative (non-causal)"),
    "sg_libsprite": (True, "libSPRITE savgol_cubic_dx weights (linear-fit slope), causal"),
    "alpha_beta": (True, "alpha-beta filter at the KF steady-state gains"),
}


def estimator_suite(t, angles, q: float, r, sg_window: int = 11,
                    names: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """Euler-rate estimates (N, 3) rad/s for each estimator from angles (N, 3) rad."""
    t = np.asarray(t, float)
    z = np.asarray(angles, float)
    rv = np.broadcast_to(np.asarray(r, float), (3,))
    names = names or tuple(ESTIMATORS)
    out: dict[str, np.ndarray] = {}
    for name in names:
        if name == "kf":
            out[name] = kf_rate_batch(t, z, q, rv).omega
        elif name == "backward_diff":
            out[name] = B.backward_difference(t, z)
        elif name == "centred_diff":
            out[name] = B.centred_difference(t, z)
        elif name == "sg_causal":
            out[name] = B.savgol_causal(t, z, sg_window)
        elif name == "sg_centred":
            out[name] = B.savgol_centred(t, z, sg_window)
        elif name == "sg_libsprite":
            out[name] = np.stack([B.savgol_libsprite(t, z[:, j], sg_window) for j in range(3)], -1)
        elif name == "alpha_beta":
            dt = float(np.median(np.diff(t)))
            cols = []
            for j in range(3):
                a, b = alpha_beta_from_kf(q, float(rv[j]), dt)
                cols.append(B.alpha_beta(t, z[:, j], a, b)[1])
            out[name] = np.stack(cols, -1)
        else:
            raise KeyError(f"unknown estimator {name!r}")
    return out


def to_body_dps(angles, euler_rates) -> np.ndarray:
    z = np.asarray(angles, float)
    return np.degrees(euler_rates_to_body(z[:, 0], z[:, 1], euler_rates))


def score_estimator(t, est_body_dps, ref_body_dps, labels, noise_mask=None) -> dict[str, Any]:
    """Scores (deg/s, s) of one estimator: per segment RMSE of the rate-vector error and bias on the dominant axis,
    hover noise (RMS over axes of the per-axis std of the ESTIMATE on ``noise_mask``, default every hover sample),
    lag (xcorr and phase) on the axis with the most motion."""
    e = np.asarray(est_body_dps, float)
    r = np.asarray(ref_body_dps, float)
    lab = np.asarray(labels, dtype=object)
    usable = lab != "translating"
    dom = int(np.nanargmax(np.nanvar(np.where(usable[:, None], r, np.nan), axis=0)))
    err = np.linalg.norm(e - r, axis=1)
    segs = {}
    for s in ("hover", "slow", "fast"):
        m = (lab == s) & np.isfinite(err)
        segs[s] = {"n": int(m.sum()),
                   "rmse": float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else float("nan"),
                   "bias": M.bias(e[:, dom], r[:, dom], lab == s)}
    hov = (lab == "hover") if noise_mask is None else np.asarray(noise_mask, bool)
    noise = float(np.sqrt(np.nanmean([M.noise_std(e[:, j], hov) ** 2 for j in range(3)]))) if hov.sum() > 3 \
        else float("nan")
    ok = usable & np.isfinite(err)
    return {"segments": segs, "noise_std_hover": noise,
            "rmse_all": float(np.sqrt(np.mean(err[ok] ** 2))) if ok.any() else float("nan"),
            "lag_xcorr": M.lag_xcorr(t, e[:, dom], r[:, dom], usable),
            "lag_phase": M.lag_phase(t, e[:, dom], r[:, dom]), "dominant_axis": "xyz"[dom]}


def evaluate(t, angles, ref_body_dps, labels, q_values, r, sg_window: int = 11,
             noise_mask=None) -> list[dict[str, Any]]:
    """One row per (estimator, q). Estimators that do not depend on q are scored once (q = None)."""
    rows: list[dict[str, Any]] = []
    fixed = ("backward_diff", "centred_diff", "sg_causal", "sg_centred", "sg_libsprite")
    est = estimator_suite(t, angles, float(q_values[0]), r, sg_window, names=fixed)
    for name, w in est.items():
        rows.append({"estimator": name, "q": None, "causal": ESTIMATORS[name][0],
                     **score_estimator(t, to_body_dps(angles, w), ref_body_dps, labels, noise_mask)})
    for q in q_values:
        w = estimator_suite(t, angles, float(q), r, sg_window, names=("kf",))["kf"]
        rows.append({"estimator": "kf", "q": float(q), "causal": True,
                     **score_estimator(t, to_body_dps(angles, w), ref_body_dps, labels, noise_mask)})
    return rows
