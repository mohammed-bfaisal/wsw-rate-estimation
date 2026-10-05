"""Rate from successive vector measurements (task 10.7b): an extra gyro-free baseline. No gyro input.

Idea (first principles; inspired by, not copied from, nasa-itc/generic_adcs AD_rateEst / calc_wmag / calc_wsol):
a direction fixed in the world (gravity "up" from the accelerometer, the geomagnetic field from the magnetometer)
seen from a body rotating at w moves in the body frame as du/dt = u x w (body-frame kinematics of a constant
reference vector, u_b = R^T u_ref). Hence

* one vector gives only the rate component PERPENDICULAR to it: w_perp = (u_k x u_{k-1}) / |u_k x u_{k-1}| *
  angle(u_k, u_{k-1}) / dt  (this is the generic_adcs single-vector form; the component along u is unobservable);
* two non-parallel vectors give the full rate by least squares on [u_i]x w = du_i/dt, i = 1, 2 (six equations,
  three unknowns), with u_i at the interval midpoint. generic_adcs instead combines the sun-vector rate with the
  magnetometer rate's projection on the sun vector (w = w_sun + (w_mag . s) s); the least-squares form uses both
  vectors symmetrically and weights them by the given noise levels.

How it differs from the Kalman filter: it differentiates DIRECTIONS sample by sample with no model and no memory
(like the backward difference, so its noise grows as 1/dt), it needs no Euler angles (no gimbal lock, no unwrap,
and it returns body rates directly), and it cannot smooth or predict; generic_adcs smooths it afterwards with a
moving average (``AD->enable_filter``), which we expose as ``smooth_n``.

NASA-INSPIRATION:
  source:   nasa-itc/generic_adcs@09a604fc10c8c79981ffeb2ee1792c7719674a10  fsw/shared/generic_adcs_adac.c::AD_rateEst, calc_wmag, calc_wsol (lines ~791-978)
  licence:  none/all-rights-reserved (no licence file in the repository)
  role:     CITED-ONLY
  what we took:   the idea of a rate from the cross product of consecutive unit vectors divided by dt, and of
                  combining two sensors' vectors; NO code was copied (read and cite only).
  what we changed and why: derived from the body-frame kinematics du/dt = u x w; a symmetric weighted least-squares
                  combination of the two vectors instead of the sun-plus-projected-magnetometer rule.
  verified by:    tests/oracle/test_oracle_generic_adcs_rate.py
NASA-INSPIRATION:
  source:   nasa-itc/42@edc7457615c81e6b969a5c61c03aaf67df7e763d  Source/42fsw.c::SpinnerFSW (spin rate from the transverse magnetometer field)
  licence:  NOSA-1.3 (License/NASA Open Source Software Agreement.pdf)
  role:     ORACLE
  what we took:   nothing copied; the spinner's w = (B1 Bold2 - B2 Bold1) / DT is ported from reading into the test.
  what we changed and why: we use the angle between consecutive unit vectors (exact) instead of the cross product
                  (sin(w dt) / dt), and the full vector instead of a known spin plane.
  verified by:    tests/oracle/test_oracle_42_spinner.py
"""

from __future__ import annotations

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / n


def single_vector_rate(t, vec) -> np.ndarray:
    """Rate component perpendicular to the vector (rad/s, body frame); NaN at k = 0."""
    t = np.asarray(t, float)
    u = _unit(np.asarray(vec, float))
    out = np.full(u.shape, np.nan)
    c = np.cross(u[1:], u[:-1])
    s = np.linalg.norm(c, axis=1)
    ang = np.arctan2(s, np.einsum("ij,ij->i", u[1:], u[:-1]))
    axis = np.where(s[:, None] > 1e-12, c / np.where(s > 1e-12, s, 1.0)[:, None], 0.0)
    out[1:] = axis * (ang / np.diff(t))[:, None]
    return out


def _skew(u: np.ndarray) -> np.ndarray:
    z = np.zeros(len(u))
    return np.stack([np.stack([z, -u[:, 2], u[:, 1]], -1), np.stack([u[:, 2], z, -u[:, 0]], -1),
                     np.stack([-u[:, 1], u[:, 0], z], -1)], -2)


def two_vector_rate(t, vec_a, vec_b, sigma_a: float = 1.0, sigma_b: float = 1.0, smooth_n: int = 1) -> np.ndarray:
    """Full body rate (rad/s) from two direction sequences by weighted least squares; NaN at k = 0 and where the
    vectors are (nearly) parallel or missing. ``sigma_*``: direction noise (rad) used as weights."""
    t = np.asarray(t, float)
    ua, ub = _unit(np.asarray(vec_a, float)), _unit(np.asarray(vec_b, float))
    dt = np.diff(t)[:, None]
    ma, mb = _unit(ua[1:] + ua[:-1]), _unit(ub[1:] + ub[:-1])
    ya, yb = (ua[1:] - ua[:-1]) / dt, (ub[1:] - ub[:-1]) / dt
    M = np.concatenate([_skew(ma) / sigma_a, _skew(mb) / sigma_b], axis=1)          # (N-1, 6, 3)
    y = np.concatenate([ya / sigma_a, yb / sigma_b], axis=1)                         # (N-1, 6)
    out = np.full(ua.shape, np.nan)
    ok = np.all(np.isfinite(M), axis=(1, 2)) & np.all(np.isfinite(y), axis=1)
    sin_ab = np.linalg.norm(np.cross(ma, mb), axis=1)
    ok &= sin_ab > 0.1                                                               # > ~6 deg apart
    MtM = np.einsum("nij,nik->njk", M[ok], M[ok])
    Mty = np.einsum("nij,ni->nj", M[ok], y[ok])
    w = np.full((len(ok), 3), np.nan)
    w[ok] = np.linalg.solve(MtM, Mty[..., None])[..., 0]
    out[1:] = w
    if smooth_n > 1:                                   # trailing moving average (causal), as generic_adcs offers
        k = int(smooth_n)
        csum = np.nancumsum(np.where(np.isfinite(out), out, 0.0), axis=0)
        sm = np.full(out.shape, np.nan)
        sm[k:] = (csum[k:] - csum[:-k]) / k
        out = sm
    return out


def accel_mag_rate(t, acc, mag, sigma_acc_rad: float = 1e-3, sigma_mag_rad: float = 1e-2,
                   smooth_n: int = 1) -> np.ndarray:
    """Body rate (rad/s) from the accelerometer (gravity direction) and magnetometer vectors (valid only when the
    accelerometer measures gravity alone, i.e. not translating)."""
    return two_vector_rate(t, acc, mag, sigma_acc_rad, sigma_mag_rad, smooth_n)
