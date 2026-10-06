"""Quaternion maths on plain NumPy arrays of shape (..., 4) in the library convention.

Library convention (see :mod:`bodyned.core.conventions`): Hamilton product, scalar first (w, x, y, z), ACTIVE
body -> reference, ``v_ref = q (x) v (x) q*``. Every function broadcasts over leading axes.

NASA-INSPIRATION:
  source:   nasa/COTS-Star-Tracker@unversioned  py_src/star_tracker/star_tracker/array_transformations.py::quat2attitude_matrix
  licence:  BSD-3-Clause
  role:     ORACLE
  what we took:   nothing copied; the attitude-matrix formula (Markley & Crassidis 2014 eq. 2.125) is the judge
                  for our to_dcm after an explicit scalar-last/passive conversion.
  what we changed and why: we work in active Hamilton scalar-first form (the BNO055 convention).
  verified by:    tests/oracle/test_oracle_cots_star_tracker.py
NASA-INSPIRATION:
  source:   nasa/gunns@unversioned  aspects/dynamics/GunnsDynEulerBase.cpp, GunnsDynEuler{123..321}.cpp
  licence:  NOSA-1.3
  role:     ORACLE
  what we took:   the singular-band behaviour of Euler extraction: within 1e-6 rad of the gimbal-lock value of the
                  second angle, the third angle is set to 0 and a singularity is reported.
  what we changed and why: a general quaternion-direct extraction (Bernardes & Viollet 2022) for all 12
                  sequences instead of per-sequence matrix formulas; the same band width and the same flag idea.
  verified by:    tests/oracle/test_oracle_gunns.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: half-width (rad) of the band around the gimbal-lock value of the second Euler angle inside which the
#: extraction is declared singular. GUNNS uses TOLSING = sin(pi/2 - 1e-6), i.e. a 1e-6 rad band.
SINGULAR_TOL_RAD = 1e-6

_AXIS = {"x": 0, "y": 1, "z": 2}
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _q(q) -> np.ndarray:
    a = np.asarray(q, dtype=float)
    if a.shape[-1] != 4:
        raise ValueError(f"quaternion arrays need a last axis of 4, got {a.shape}")
    return a


def _v(v) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.shape[-1] != 3:
        raise ValueError(f"vector arrays need a last axis of 3, got {a.shape}")
    return a


# ------------------------------------------------------------------ basics
def norm(q) -> np.ndarray:
    return np.linalg.norm(_q(q), axis=-1)


def normalize(q) -> np.ndarray:
    a = _q(q)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(n == 0) or not np.all(np.isfinite(n)):
        raise ValueError("cannot normalise a zero or non-finite quaternion")
    return a / n


def canonical(q) -> np.ndarray:
    """The representative with w >= 0 (q and -q are the same rotation)."""
    a = _q(q)
    return np.where(a[..., :1] < 0, -a, a)


def conjugate(q) -> np.ndarray:
    return _q(q) * np.array([1.0, -1.0, -1.0, -1.0])


def inverse(q) -> np.ndarray:
    a = _q(q)
    return conjugate(a) / np.sum(a * a, axis=-1, keepdims=True)


def multiply(p, q) -> np.ndarray:
    """Hamilton product p (x) q (apply q first, then p, for active rotations)."""
    a, b = np.broadcast_arrays(_q(p), _q(q))
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def rotate_active(q, v) -> np.ndarray:
    """Apply the rotation to a vector: ``q (x) v (x) q*`` (body -> reference for an attitude quaternion)."""
    a = _q(q)
    vv = _v(v)
    w = a[..., :1]
    u = a[..., 1:]
    t = 2.0 * np.cross(u, vv)
    return vv + w * t + np.cross(u, t)


def rotate_passive(q, v) -> np.ndarray:
    """Coordinates of a fixed vector in the rotated frame: ``q* (x) v (x) q`` (reference -> body)."""
    return rotate_active(conjugate(q), v)


# ------------------------------------------------------------------ DCM
def to_dcm(q) -> np.ndarray:
    """Active rotation matrix R(q) for a unit quaternion: ``v_ref = R @ v_body``. The passive attitude matrix
    (reference -> body coordinates, Markley's A) is its transpose."""
    a = normalize(q)
    w, x, y, z = np.moveaxis(a, -1, 0)
    r = np.empty(a.shape[:-1] + (3, 3))
    r[..., 0, 0] = 1 - 2 * (y * y + z * z)
    r[..., 0, 1] = 2 * (x * y - w * z)
    r[..., 0, 2] = 2 * (x * z + w * y)
    r[..., 1, 0] = 2 * (x * y + w * z)
    r[..., 1, 1] = 1 - 2 * (x * x + z * z)
    r[..., 1, 2] = 2 * (y * z - w * x)
    r[..., 2, 0] = 2 * (x * z - w * y)
    r[..., 2, 1] = 2 * (y * z + w * x)
    r[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return r


def from_dcm(r) -> np.ndarray:
    """Quaternion (w >= 0) of an active rotation matrix (Shepperd's method: largest-diagonal branch)."""
    m = np.asarray(r, dtype=float)
    if m.shape[-2:] != (3, 3):
        raise ValueError(f"expected (...,3,3), got {m.shape}")
    flat = m.reshape(-1, 3, 3)
    out = np.empty((flat.shape[0], 4))
    for i, c in enumerate(flat):
        tr = c[0, 0] + c[1, 1] + c[2, 2]
        k = int(np.argmax([tr, c[0, 0], c[1, 1], c[2, 2]]))
        if k == 0:
            s = 2.0 * np.sqrt(max(1.0 + tr, 0.0))
            q = [0.25 * s, (c[2, 1] - c[1, 2]) / s, (c[0, 2] - c[2, 0]) / s, (c[1, 0] - c[0, 1]) / s]
        elif k == 1:
            s = 2.0 * np.sqrt(max(1.0 + c[0, 0] - c[1, 1] - c[2, 2], 0.0))
            q = [(c[2, 1] - c[1, 2]) / s, 0.25 * s, (c[0, 1] + c[1, 0]) / s, (c[0, 2] + c[2, 0]) / s]
        elif k == 2:
            s = 2.0 * np.sqrt(max(1.0 - c[0, 0] + c[1, 1] - c[2, 2], 0.0))
            q = [(c[0, 2] - c[2, 0]) / s, (c[0, 1] + c[1, 0]) / s, 0.25 * s, (c[1, 2] + c[2, 1]) / s]
        else:
            s = 2.0 * np.sqrt(max(1.0 - c[0, 0] - c[1, 1] + c[2, 2], 0.0))
            q = [(c[1, 0] - c[0, 1]) / s, (c[0, 2] + c[2, 0]) / s, (c[1, 2] + c[2, 1]) / s, 0.25 * s]
        out[i] = q
    out = canonical(normalize(out))
    return out.reshape(m.shape[:-2] + (4,))


# ------------------------------------------------------------------ axis-angle / exponential map
def from_axis_angle(axis, angle) -> np.ndarray:
    ax = _v(axis)
    n = np.linalg.norm(ax, axis=-1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("zero rotation axis")
    half = 0.5 * np.asarray(angle, dtype=float)[..., None]
    return np.concatenate([np.cos(half), np.sin(half) * ax / n], axis=-1)


def exp_map(rotvec) -> np.ndarray:
    """Quaternion of a rotation vector (axis * angle, rad); exact, stable for tiny angles."""
    rv = _v(rotvec)
    th = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * th
    # sin(th/2)/th with a Taylor branch near zero
    k = np.where(th > 1e-8, np.sin(half) / np.where(th > 1e-8, th, 1.0), 0.5 - th * th / 48.0)
    return np.concatenate([np.cos(half), k * rv], axis=-1)


def log_map(q) -> np.ndarray:
    """Rotation vector of a unit quaternion (shortest rotation, angle in [0, pi])."""
    a = canonical(normalize(q))
    v = a[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(s, a[..., :1])
    k = np.where(s > 1e-12, ang / np.where(s > 1e-12, s, 1.0), 2.0)
    return k * v


def angle_between(q1, q2) -> np.ndarray:
    """Rotation angle (rad, 0..pi) of q1* (x) q2; insensitive to the sign of either quaternion."""
    d = multiply(conjugate(normalize(q1)), normalize(q2))
    return 2.0 * np.arctan2(np.linalg.norm(d[..., 1:], axis=-1), np.abs(d[..., 0]))


def slerp(q0, q1, t) -> np.ndarray:
    """Spherical linear interpolation along the shorter arc; ``t`` broadcasts (0 -> q0, 1 -> q1)."""
    a, b = normalize(q0), normalize(q1)
    d = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    tt = np.asarray(t, dtype=float)[..., None]
    rel = multiply(conjugate(a), b)
    return normalize(multiply(a, exp_map(tt * log_map(rel))))


# ------------------------------------------------------------------ rate integration
def integrate_rates_first_order(q, w_body, dt) -> np.ndarray:
    """One first-order step of qdot = 0.5 q (x) (0, w_body), then renormalise (body rates in rad/s)."""
    a = _q(q)
    w = _v(w_body)
    omega = np.concatenate([np.zeros(w.shape[:-1] + (1,)), w], axis=-1)
    return normalize(a + 0.5 * np.asarray(dt, dtype=float)[..., None] * multiply(a, omega))


def integrate_rates_exact(q, w_body, dt) -> np.ndarray:
    """Exact step for a rate constant over ``dt``: q (x) exp(w dt) (exponential map)."""
    w = _v(w_body)
    return normalize(multiply(_q(q), exp_map(w * np.asarray(dt, dtype=float)[..., None])))


def integrate_series(q0, w_body, dt, method: str = "exact") -> np.ndarray:
    """Integrate a series of body rates (N,3) with step(s) ``dt``; returns (N+1, 4) starting at q0."""
    w = _v(w_body)
    dts = np.broadcast_to(np.asarray(dt, dtype=float), (w.shape[0],))
    step = integrate_rates_exact if method == "exact" else integrate_rates_first_order
    out = np.empty((w.shape[0] + 1, 4))
    out[0] = normalize(q0)
    for i in range(w.shape[0]):
        out[i + 1] = step(out[i], w[i], dts[i])
    return out


# ------------------------------------------------------------------ Euler angles
def _parse_seq(seq: str) -> tuple[list[int], bool]:
    if len(seq) != 3 or not (seq.isupper() or seq.islower()):
        raise ValueError(f"sequence must be 3 letters, all upper (intrinsic) or all lower (extrinsic): {seq!r}")
    axes = [_AXIS[c] for c in seq.lower()]
    if axes[0] == axes[1] or axes[1] == axes[2]:
        raise ValueError(f"consecutive axes must differ: {seq!r}")
    return axes, seq.isupper()


def from_euler(angles, seq: str = "ZYX") -> np.ndarray:
    """Quaternion from three angles (rad). Upper-case = intrinsic (body axes, e.g. ``ZYX`` = yaw, pitch, roll),
    lower-case = extrinsic (fixed axes). Intrinsic ``ABC`` gives q = q_A(a0) (x) q_B(a1) (x) q_C(a2)."""
    axes, intrinsic = _parse_seq(seq)
    ang = np.asarray(angles, dtype=float)
    q = None
    for i, ax in enumerate(axes):
        e = np.zeros(3)
        e[ax] = 1.0
        qi = from_axis_angle(e, ang[..., i])
        if q is None:
            q = qi
        else:
            q = multiply(q, qi) if intrinsic else multiply(qi, q)
    assert q is not None
    return q


@dataclass
class EulerResult:
    """Angles (rad, ``(...,3)`` in the order of the sequence) and a singularity flag per row."""

    angles: np.ndarray
    singular: np.ndarray
    seq: str
    margin_rad: np.ndarray  # distance of the second angle from its gimbal-lock value


def to_euler(q, seq: str = "ZYX", singular_tol_rad: float = SINGULAR_TOL_RAD) -> EulerResult:
    """Euler angles of a unit quaternion for any of the 12 sequences, straight from the quaternion
    (Bernardes & Viollet 2022, PLoS ONE 17(11): e0276302; the method scipy uses).

    Gimbal lock: when the second angle is within ``singular_tol_rad`` of its singular value (+-90 deg for
    Tait-Bryan, 0 or 180 deg for proper Euler sequences) only the sum or difference of the first and third angle
    is defined. Then, as GUNNS does, the angle applied last about a body axis (the third angle of an intrinsic
    sequence; the first of an extrinsic one) is set to 0, the other carries the whole rotation, and ``singular``
    is True. The returned angles always rebuild the input rotation.
    """
    axes, intrinsic = _parse_seq(seq)
    a = normalize(q)
    i, j, k = axes
    if intrinsic:                       # intrinsic ABC == extrinsic cba with angles reversed
        i, k = k, i
    proper = i == k
    if proper:
        k = 3 - i - j
    sign = (i - j) * (j - k) * (k - i) // 2
    # quaternion components with the scalar at index 3 for the published formulas
    qs = np.concatenate([a[..., 1:], a[..., :1]], axis=-1)
    if proper:
        aa, bb, cc, dd = qs[..., 3], qs[..., i], qs[..., j], qs[..., k] * sign
    else:
        aa = qs[..., 3] - qs[..., j]
        bb = qs[..., i] + qs[..., k] * sign
        cc = qs[..., j] + qs[..., 3]
        dd = qs[..., k] * sign - qs[..., i]
    th1 = 2.0 * np.arctan2(np.hypot(cc, dd), np.hypot(aa, bb))
    near0 = np.abs(th1) <= singular_tol_rad
    nearpi = np.abs(th1 - np.pi) <= singular_tol_rad
    half_sum = np.arctan2(bb, aa)
    half_diff = np.arctan2(dd, cc)
    th0 = half_sum - half_diff
    th2 = half_sum + half_diff
    sing = near0 | nearpi
    # singular: the extrinsic-frame first angle (= intrinsic third angle after the reversal) is set to 0
    th0 = np.where(sing, 0.0, th0)
    th2 = np.where(near0, 2.0 * half_sum, np.where(nearpi, 2.0 * half_diff, th2))
    margin = np.minimum(np.abs(th1), np.abs(np.pi - th1))
    if not proper:
        th2 = th2 * sign
        th1 = th1 - np.pi / 2
    if intrinsic:
        th0, th2 = th2, th0
    ang = np.stack([th0, th1, th2], axis=-1)
    ang = (ang + np.pi) % (2.0 * np.pi) - np.pi
    return EulerResult(angles=ang, singular=np.asarray(sing), seq=seq, margin_rad=np.asarray(margin))


def euler_zyx(q, singular_tol_rad: float = SINGULAR_TOL_RAD) -> EulerResult:
    """(yaw, pitch, roll) of an active body -> reference quaternion, intrinsic Z-Y'-X''."""
    return to_euler(q, "ZYX", singular_tol_rad)


def from_euler_zyx(yaw, pitch, roll) -> np.ndarray:
    return from_euler(np.stack(np.broadcast_arrays(np.asarray(yaw, float), np.asarray(pitch, float),
                                                   np.asarray(roll, float)), axis=-1), "ZYX")
