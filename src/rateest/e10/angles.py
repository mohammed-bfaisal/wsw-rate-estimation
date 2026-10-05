"""Accelerometer/magnetometer angle measurement (task 10.1). NO gyro input anywhere in this module.

Geometry (written locally; the same convention as the vendored core, checked against it in
tests/unit/test_angles.py): body frame = BNO055 chip frame FLU (x forward, y left, z up when flat), reference
frame ENU, attitude body -> ENU = Rz(yaw) Ry(pitch) Rx(roll) (``_core.quat.from_euler_zyx``). The accelerometer
measures specific force f = R^T (0, 0, g) when not translating, so

    ax = -g sin(pitch),  ay = g cos(pitch) sin(roll),  az = g cos(pitch) cos(roll)
    roll  = atan2(ay, az)
    pitch = atan2(-ax, sqrt(ay^2 + az^2))

and the magnetometer, de-rotated by roll and pitch into the level frame, m_h = Ry(pitch) Rx(roll) m_body =
Rz(yaw)^T m_ENU. For a field with north component B_N (m_ENU = (0, B_N, B_U)): m_h = (B_N sin yaw, B_N cos yaw, .),
so

    yaw = atan2(m_h,x, m_h,y)              (ENU yaw: from east, counter-clockwise, as the core uses)
    heading (from north, clockwise) = 90 deg - yaw

Angles are in radians. ``unwrap`` removes the +-pi jumps so the derivative of a yaw crossing +-180 deg is finite.

Rates: the Kalman filter estimates Euler-angle rates (roll_dot, pitch_dot, yaw_dot). The gyro measures body rates.
``euler_rates_to_body`` maps one to the other with the ZYX kinematic matrix built from the MEASURED angles
(still no gyro): w_body = [[1, 0, -sin p], [0, cos r, sin r cos p], [0, -sin r, cos r cos p]] @ [r_dot, p_dot, y_dot].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.80665
AXES = ("roll", "pitch", "yaw")


def tilt_from_accel(acc) -> tuple[np.ndarray, np.ndarray]:
    """(roll, pitch) in rad from specific force (N, 3) in the FLU chip frame (any consistent unit)."""
    a = np.asarray(acc, float)
    roll = np.arctan2(a[..., 1], a[..., 2])
    pitch = np.arctan2(-a[..., 0], np.hypot(a[..., 1], a[..., 2]))
    return roll, pitch


def level_mag(mag, roll, pitch) -> np.ndarray:
    """Magnetometer de-rotated into the level frame: m_h = Ry(pitch) Rx(roll) m_body."""
    m = np.asarray(mag, float)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    # Rx(roll) m
    y1 = cr * m[..., 1] - sr * m[..., 2]
    z1 = sr * m[..., 1] + cr * m[..., 2]
    x1 = m[..., 0]
    # Ry(pitch) (x1, y1, z1)
    x2 = cp * x1 + sp * z1
    z2 = -sp * x1 + cp * z1
    return np.stack([x2, y1, z2], axis=-1)


def yaw_from_mag(mag, roll, pitch) -> np.ndarray:
    """ENU yaw (rad, from east counter-clockwise) from the tilt-compensated magnetometer."""
    mh = level_mag(mag, roll, pitch)
    return np.arctan2(mh[..., 0], mh[..., 1])


def unwrap(angle, axis: int = 0) -> np.ndarray:
    """Continuous angle: removes 2*pi jumps (yaw crossing +-180 deg). NaN samples are kept as NaN and skipped."""
    a = np.asarray(angle, float).copy()
    if a.ndim == 1:
        ok = np.isfinite(a)
        if ok.sum() > 1:
            a[ok] = np.unwrap(a[ok])
        return a
    return np.apply_along_axis(unwrap, axis, a)


def hard_iron_offset(mag, min_spread_ut: float = 5.0) -> np.ndarray:
    """Least-squares sphere-fit centre of magnetometer samples (hard-iron offset).

    A centre is only meaningful with rotation diversity. The spread is measured by the standard deviations of the
    samples along their principal axes: all three above ``min_spread_ut`` -> 3-D sphere fit; only the x-y plane
    spread (a yaw rotation) -> circle fit in x-y with z offset 0; otherwise zeros (no meaningful centre).
    """
    m = np.asarray(mag, float)
    m = m[np.all(np.isfinite(m), axis=1)]
    if len(m) < 10:
        return np.zeros(3)
    spread = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(m.T)), 0.0))
    if spread.min() > min_spread_ut:
        a = np.c_[2 * m, np.ones(len(m))]
        sol, *_ = np.linalg.lstsq(a, (m ** 2).sum(axis=1), rcond=None)
        return sol[:3]
    spread_xy = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(m[:, :2].T)), 0.0))
    if spread_xy.min() > min_spread_ut:
        a2 = np.c_[2 * m[:, :2], np.ones(len(m))]
        sol2, *_ = np.linalg.lstsq(a2, (m[:, :2] ** 2).sum(axis=1), rcond=None)
        return np.array([sol2[0], sol2[1], 0.0])
    return np.zeros(3)


@dataclass
class AngleSet:
    """Per-sample angles (rad, unwrapped) from the accelerometer and magnetometer only."""

    t: np.ndarray
    roll: np.ndarray
    pitch: np.ndarray
    yaw: np.ndarray
    method: str = "accel_mag"

    def axis(self, name: str) -> np.ndarray:
        return {"roll": self.roll, "pitch": self.pitch, "yaw": self.yaw}[name]

    def as_array(self) -> np.ndarray:
        return np.stack([self.roll, self.pitch, self.yaw], axis=-1)


def accel_mag_angles(t, acc, mag, mag_offset=None) -> AngleSet:
    """Angles from the accelerometer (roll, pitch) and the tilt-compensated magnetometer (yaw), unwrapped.

    ``mag_offset``: hard-iron offset subtracted first (``None`` = none; use :func:`hard_iron_offset` on a
    calibration rotation to estimate it).
    """
    m = np.asarray(mag, float)
    if mag_offset is not None:
        m = m - np.asarray(mag_offset, float)
    roll, pitch = tilt_from_accel(acc)
    yaw = yaw_from_mag(m, roll, pitch)
    return AngleSet(np.asarray(t, float), unwrap(roll), unwrap(pitch), unwrap(yaw), "accel_mag")


def quaternion_angles(t, q_wxyz) -> AngleSet:
    """Angles from an accel/mag-only fused quaternion (the BNO055 M4G mode: the chip's fusion WITHOUT the gyro).
    Quaternion: Hamilton scalar first, chip -> ENU. Sign flips are canonicalised by the shortest-rotation rule
    before conversion; the Euler angles are then unwrapped."""
    q = np.asarray(q_wxyz, float).copy()
    for i in range(1, len(q)):
        if np.all(np.isfinite(q[i])) and np.all(np.isfinite(q[i - 1])) and np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return AngleSet(np.asarray(t, float), unwrap(roll), unwrap(pitch), unwrap(yaw), "quaternion_m4g")


def euler_rates_to_body(roll, pitch, rates) -> np.ndarray:
    """Body rates (N, 3) from Euler-angle rates (N, 3) = (roll_dot, pitch_dot, yaw_dot), ZYX sequence."""
    r, p = np.asarray(roll, float), np.asarray(pitch, float)
    d = np.asarray(rates, float)
    wx = d[:, 0] - np.sin(p) * d[:, 2]
    wy = np.cos(r) * d[:, 1] + np.sin(r) * np.cos(p) * d[:, 2]
    wz = -np.sin(r) * d[:, 1] + np.cos(r) * np.cos(p) * d[:, 2]
    return np.stack([wx, wy, wz], axis=-1)
