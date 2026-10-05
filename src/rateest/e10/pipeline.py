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
