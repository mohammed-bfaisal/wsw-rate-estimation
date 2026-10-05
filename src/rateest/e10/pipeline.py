"""The gyro-free path from a log to angles (task 10.1) and, from task 10.2 on, to rate estimates.

``estimator_view`` is the ONLY door from an :class:`ImuLog` into the estimators: it copies out time, accelerometer,
magnetometer and (optionally) the accel/mag-only fused quaternion, and nothing else. The gyro columns are never
read here; tests/unit/test_no_gyro_leak.py perturbs them and checks bit-identical output, and checks that no
estimator function has a gyro parameter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .angles import AngleSet, accel_mag_angles, hard_iron_offset, quaternion_angles

#: the log columns the estimator path may read (anything else, in particular gx/gy/gz, is off limits)
ESTIMATOR_COLUMNS = ("t", "ax", "ay", "az", "mx", "my", "mz", "qw", "qx", "qy", "qz")


@dataclass
class EstimatorView:
    t: np.ndarray
    acc: np.ndarray
    mag: np.ndarray
    quat: np.ndarray | None
    source: str
    meta: dict[str, Any]


def estimator_view(log) -> EstimatorView:
    """Gyro-free copy of the columns the estimator may use."""
    cols = log.columns
    t = np.array(cols["t"], float)
    acc = np.stack([np.array(cols[c], float) for c in ("ax", "ay", "az")], axis=-1)
    mag = np.stack([np.array(cols[c], float) for c in ("mx", "my", "mz")], axis=-1)
    quat = (np.stack([np.array(cols[c], float) for c in ("qw", "qx", "qy", "qz")], axis=-1)
            if all(c in cols for c in ("qw", "qx", "qy", "qz")) else None)
    meta = {k: v for k, v in log.meta.items() if k in ("source", "provenance", "file", "sha256")}
    return EstimatorView(t, acc, mag, quat, str(log.meta.get("source", "SYNTHETIC")), meta)


def measure_angles(view: EstimatorView, method: str = "accel_mag", mag_offset: Any = "auto") -> AngleSet:
    """Angles from the gyro-free view.

    method ``accel_mag``: our own accelerometer tilt + tilt-compensated magnetometer yaw (default);
    method ``quaternion``: the chip's accel/mag-only fused quaternion (BNO055 M4G), when present.
    ``mag_offset``: ``"auto"`` = sphere-fit hard-iron offset from this log's own magnetometer (zeros if there is not
    enough rotation diversity), ``None`` = none, or a 3-vector.
    """
    if method == "quaternion":
        if view.quat is None:
            raise ValueError("log has no quaternion columns")
        return quaternion_angles(view.t, view.quat)
    if method != "accel_mag":
        raise ValueError(f"unknown angle method {method!r}")
    off = hard_iron_offset(view.mag) if isinstance(mag_offset, str) and mag_offset == "auto" else mag_offset
    return accel_mag_angles(view.t, view.acc, view.mag, off)


#: default process-noise PSD (rad^2/s^3) when the caller gives none; the trade-off sweep (task 10.5) chooses it
DEFAULT_Q = 1.0
#: protocol: every log starts with a hover; its first STATIC_S seconds give R when no static mask is passed
STATIC_S = 2.0


def static_mask_from_start(t, seconds: float = STATIC_S) -> np.ndarray:
    """Gyro-free static mask: the first ``seconds`` of the log (the protocol starts every log with a hover)."""
    tt = np.asarray(t, float)
    return tt <= tt[0] + seconds


def estimate_rates(view: EstimatorView, q: float | None = None, r: Any = None, kind: str = "cwna",
                   angle_method: str = "accel_mag", static_mask=None) -> dict[str, np.ndarray]:
    """Kalman rate estimates for roll, pitch and yaw from the gyro-free view.

    ``r``: measurement variance per axis (scalar or 3 values, rad^2); default from the static segment of each
    angle (``static_mask``; default the first 2 s). Returns arrays: ``t``, ``angles`` (N, 3), ``euler_rates``
    (N, 3, rad/s), ``body_rates`` (N, 3, rad/s, via the measured-angle kinematics), ``r`` (3,), ``q`` (1,).
    """
    from ..filters.kf_rate import kf_rate_batch, r_from_static
    from .angles import euler_rates_to_body

    ang = measure_angles(view, angle_method)
    z = ang.as_array()
    mask = static_mask_from_start(view.t) if static_mask is None else np.asarray(static_mask, bool)
    if r is None:
        rv = np.array([r_from_static(z[:, j], mask) for j in range(3)])
    else:
        rv = np.broadcast_to(np.asarray(r, float), (3,)).astype(float)
    qq = DEFAULT_Q if q is None else float(q)
    res = kf_rate_batch(view.t, z, qq, rv, kind=kind)
    body = euler_rates_to_body(z[:, 0], z[:, 1], res.omega)
    return {"t": view.t.copy(), "angles": z, "euler_rates": res.omega, "body_rates": body, "r": rv,
            "q": np.array([qq])}
