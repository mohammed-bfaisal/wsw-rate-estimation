"""Pure-Python BNO055-like streams for scripted motion (SIMULATED synthetic data; no satsim needed).

Motion: body frame FLU (x forward, y left, z up when level), reference ENU, attitude q body -> ENU built from
ZYX Euler angles (yaw from east, counter-clockwise), segment by segment:

    hover      {duration, jitter_deg}                  small first-order Gauss-Markov attitude jitter
    forward    {duration, pitch_deg, ramp_s}           pitch ramps in/out; horizontal acceleration g*tan(pitch)
                                                       (a constant-tilt multirotor accelerates)
    yaw_sweep  {duration, rate_dps}                    constant yaw rate at the current tilt
    pitch_ramp {duration, to_deg, hold_s}              linear pitch change then hold
    hold       {duration}

This mirrors the segment kinds of satsim's scenario ``e07_hover_forward_yaw.yaml`` so the experiment can run
without satsim; it is our own implementation, not satsim's code.

Sensor model (datasheet-level typical values, BNO055 BST-BNO055-DS000 section 1; ``noise_scale`` multiplies
every noise term, as satsim's profiles nominal x1 / quiet x0.5 / harsh x2 / worst x4 do):

* accelerometer = specific force f_body = R^T (a_ENU + (0, 0, g)) + white noise, quantised to 0.01 m/s^2;
* gyroscope = body rate + constant bias + white noise (deg/s), quantised to 1/16 dps;
* magnetometer = R^T m_ENU + noise (uT), quantised to 1/16 uT;
* fused quaternion = truth (x) exp(e) where e is a slow tilt/heading error random walk plus, under linear
  acceleration, a tilt toward the apparent vertical (``accel_leak``: what a complementary filter does);
  quantised to 2^-14;
* gravity register = the fused orientation's "up" in the chip frame times g (the chip derives it from its own
  fused attitude; same sign as the accelerometer), quantised to 0.01 m/s^2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import quat as Q
from ..data.schema import ImuLog, label_segments

G = 9.80665

E07_SEGMENTS: list[dict[str, Any]] = [
    {"kind": "hover", "duration": 10, "jitter_deg": 0.3},
    {"kind": "forward", "duration": 10, "pitch_deg": 10, "ramp_s": 2},
    {"kind": "yaw_sweep", "duration": 12, "rate_dps": 30},
    {"kind": "pitch_ramp", "duration": 8, "to_deg": 85, "hold_s": 2},
    {"kind": "pitch_ramp", "duration": 6, "to_deg": 0},
    {"kind": "pitch_ramp", "duration": 8, "to_deg": -85, "hold_s": 2},
    {"kind": "pitch_ramp", "duration": 6, "to_deg": 0},
]


@dataclass
class SensorModel:
    accel_noise_mps2: float = 0.0104       # 150 ug/sqrt(Hz) x sqrt(50 Hz)
    gyro_noise_dps: float = 0.10           # 0.014 dps/sqrt(Hz) x sqrt(50 Hz)
    gyro_bias_dps: tuple[float, float, float] = (0.2, -0.15, 0.1)
    mag_noise_ut: float = 0.3
    fusion_tilt_rw_deg: float = 0.05       # random-walk step scale of the fused tilt error, deg/sqrt(s)
    fusion_tilt_max_deg: float = 0.5
    heading_error_deg: float = 2.0
    accel_leak: float = 0.3                # share of the apparent-vertical deviation that leaks into the tilt
    noise_scale: float = 1.0
    mag_enu_ut: tuple[float, float, float] = (0.0, 30.0, -35.0)   # north + down component, uT (ENU)


@dataclass
class Synthetic:
    log: ImuLog
    truth: dict[str, np.ndarray] = field(default_factory=dict)   # scoring only: q_true (FLU->ENU), w, f


def _euler_q(yaw: float, pitch: float, roll: float) -> np.ndarray:
    return Q.from_euler_zyx(yaw, pitch, roll)


def scripted_attitude(segments: list[dict[str, Any]], rate_hz: float = 100.0, heading_deg: float = 0.0,
                      seed: int = 7) -> dict[str, np.ndarray]:
    """Truth time series: t, q (FLU->ENU), a_enu (linear acceleration), segment label."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / rate_hz
    total = float(sum(float(s["duration"]) for s in segments))
    n = int(round(total * rate_hz))
    t = np.arange(n) * dt
    yaw, pitch, roll = np.radians(90.0 - heading_deg), 0.0, 0.0
    q = np.empty((n, 4))
    a = np.zeros((n, 3))
    starts = np.cumsum([0.0] + [float(s["duration"]) for s in segments])
    jit = np.zeros(3)
    seg_i = -1
    e0 = (yaw, pitch, roll)
    for i, ti in enumerate(t):
        k = min(int(np.searchsorted(starts, ti, side="right") - 1), len(segments) - 1)
        if k != seg_i:
            seg_i = k
            e0 = (yaw, pitch, roll)
        s = segments[k]
        tau = ti - starts[k]
        dur = float(s["duration"])
        y0, p0, r0 = e0
        kind = s["kind"]
        if kind == "hover":
            j = np.radians(float(s.get("jitter_deg", 0.0)))
            al = np.exp(-dt / 1.0)
            jit = al * jit + np.sqrt(1 - al * al) * j * rng.standard_normal(3)
            yaw, pitch, roll = y0 + jit[2], p0 + jit[1], r0 + jit[0]
        elif kind == "forward":
            ramp = max(1e-3, float(s.get("ramp_s", 2.0)))
            frac = max(0.0, min(1.0, tau / ramp, (dur - tau) / ramp))
            target = np.radians(float(s.get("pitch_deg", 8.0)))
            yaw, pitch, roll = y0, p0 + (target - p0) * frac, r0
            a[i] = G * np.tan(pitch) * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        elif kind == "yaw_sweep":
            yaw, pitch, roll = y0 + np.radians(float(s["rate_dps"])) * tau, p0, r0
        elif kind == "pitch_ramp":
            hold = float(s.get("hold_s", 0.0))
            frac = min(1.0, tau / max(1e-3, dur - hold))
            yaw, pitch, roll = y0, p0 + (np.radians(float(s["to_deg"])) - p0) * frac, r0
        elif kind == "hold":
            yaw, pitch, roll = y0, p0, r0
        else:
            raise ValueError(f"unknown segment kind {kind!r}")
        q[i] = _euler_q(yaw, pitch, roll)
    q = _continuous(q)
    segs = [{"kind": s["kind"], "t_start": float(starts[i]), "t_end": float(starts[i + 1])}
            for i, s in enumerate(segments)]
    return {"t": t, "q": q, "a_enu": a, "segments": segs}  # type: ignore[dict-item]


def _continuous(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    for i in range(1, len(out)):
        if np.dot(out[i], out[i - 1]) < 0:
            out[i] = -out[i]
    return out


def body_rates(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Body rates (rad/s) from consecutive attitudes: log(q_i* q_{i+1}) / dt (first sample repeats)."""
    if len(t) < 2:
        return np.zeros((len(t), 3))
    d = Q.multiply(Q.conjugate(q[:-1]), q[1:])
    w = Q.log_map(d) / np.diff(t)[:, None]
    return np.vstack([w[:1], w])


def _quant(x: np.ndarray, lsb: float) -> np.ndarray:
    return np.round(x / lsb) * lsb


def generate(segments: list[dict[str, Any]] | None = None, rate_hz: float = 100.0, seed: int = 7,
             model: SensorModel | None = None, heading_deg: float = 0.0) -> Synthetic:
    """BNO055-like log (SYNTHETIC) for the scripted motion, plus truth for scoring."""
    model = model or SensorModel()
    segs_in = segments if segments is not None else E07_SEGMENTS
    tr = scripted_attitude(segs_in, rate_hz, heading_deg, seed)
    t, q, a_enu = tr["t"], tr["q"], tr["a_enu"]
    n = len(t)
    rng = np.random.default_rng(seed + 1000)
    k = model.noise_scale
    w = body_rates(t, q)
    f_body = Q.rotate_passive(q, a_enu + np.array([0.0, 0.0, G]))
    acc = f_body + rng.normal(0, model.accel_noise_mps2 * k, (n, 3))
    gyr = np.degrees(w) + np.array(model.gyro_bias_dps) * k + rng.normal(0, model.gyro_noise_dps * k, (n, 3))
    mag = Q.rotate_passive(q, np.array(model.mag_enu_ut)) + rng.normal(0, model.mag_noise_ut * k, (n, 3))
    # fused attitude error: random-walk tilt (bounded), constant heading error, apparent-vertical leak
    dt = 1.0 / rate_hz
    steps = rng.normal(0, np.radians(model.fusion_tilt_rw_deg * k) * np.sqrt(dt), (n, 2))
    tilt = np.clip(np.cumsum(steps, axis=0), -np.radians(model.fusion_tilt_max_deg * k),
                   np.radians(model.fusion_tilt_max_deg * k))
    err = np.zeros((n, 3))
    err[:, :2] = tilt
    err[:, 2] = np.radians(model.heading_error_deg)
    # apparent vertical in the body frame vs true vertical: rotate the estimate toward it by accel_leak
    up_true = Q.rotate_passive(q, np.array([0.0, 0.0, 1.0]))
    up_app = f_body / np.linalg.norm(f_body, axis=1, keepdims=True)
    lean = np.cross(up_app, up_true)                     # small-angle rotation (body frame) from app to true
    q_fused = Q.multiply(q, Q.exp_map(err * np.array([1, 1, 0])))
    q_fused = Q.multiply(Q.exp_map(np.array([0.0, 0.0, err[0, 2]])), q_fused)   # heading error about ENU up
    q_fused = Q.multiply(q_fused, Q.exp_map(-model.accel_leak * lean))
    q_fused = Q.normalize(_quant(Q.canonical(q_fused), 1 / 16384.0))
    grav = _quant(Q.rotate_passive(q_fused, np.array([0.0, 0.0, G])), 0.01)
    cols = {"t": t, "ax": _quant(acc[:, 0], 0.01), "ay": _quant(acc[:, 1], 0.01), "az": _quant(acc[:, 2], 0.01),
            "gx": _quant(gyr[:, 0], 1 / 16), "gy": _quant(gyr[:, 1], 1 / 16), "gz": _quant(gyr[:, 2], 1 / 16),
            "mx": _quant(mag[:, 0], 1 / 16), "my": _quant(mag[:, 1], 1 / 16), "mz": _quant(mag[:, 2], 1 / 16),
            "qw": q_fused[:, 0], "qx": q_fused[:, 1], "qy": q_fused[:, 2], "qz": q_fused[:, 3],
            "gravx": grav[:, 0], "gravy": grav[:, 1], "gravz": grav[:, 2],
            "linx": _quant(acc[:, 0] - grav[:, 0], 0.01), "liny": _quant(acc[:, 1] - grav[:, 1], 0.01),
            "linz": _quant(acc[:, 2] - grav[:, 2], 0.01),
            "segment": label_segments(t, tr["segments"])}  # type: ignore[arg-type]
    meta = {"source": "SYNTHETIC", "segments": tr["segments"],
            "provenance": {"source": "SYNTHETIC", "generator": "bodyned.core.sim.trajectory", "seed": seed,
                           "noise_scale": k, "rate_hz": rate_hz}}
    return Synthetic(ImuLog(cols, meta), {"t": t, "q_true": q, "w_true": w, "f_true": f_body})


def static_pose(q_flu2enu, n: int = 200, rate_hz: float = 100.0, seed: int = 3,
                model: SensorModel | None = None) -> Synthetic:
    """A static pose (no motion) at the given FLU->ENU attitude."""
    model = model or SensorModel(heading_error_deg=0.0, fusion_tilt_max_deg=0.0, fusion_tilt_rw_deg=0.0)
    q = np.tile(Q.normalize(q_flu2enu), (n, 1))
    rng = np.random.default_rng(seed)
    t = np.arange(n) / rate_hz
    f = Q.rotate_passive(q, np.array([0.0, 0.0, G]))
    acc = f + rng.normal(0, model.accel_noise_mps2 * model.noise_scale, (n, 3))
    grav = _quant(Q.rotate_passive(q, np.array([0.0, 0.0, G])), 0.01)
    gyr = rng.normal(0, model.gyro_noise_dps, (n, 3))
    mag = Q.rotate_passive(q, np.array(model.mag_enu_ut))
    cols = {"t": t, "ax": acc[:, 0], "ay": acc[:, 1], "az": acc[:, 2], "gx": gyr[:, 0], "gy": gyr[:, 1],
            "gz": gyr[:, 2], "mx": mag[:, 0], "my": mag[:, 1], "mz": mag[:, 2], "qw": q[:, 0], "qx": q[:, 1],
            "qy": q[:, 2], "qz": q[:, 3], "gravx": grav[:, 0], "gravy": grav[:, 1], "gravz": grav[:, 2]}
    return Synthetic(ImuLog(cols, {"source": "SYNTHETIC"}), {"t": t, "q_true": q})


def pitch_sweep_quats(pitch_deg, yaw_deg: float = 30.0, roll_deg: float = 20.0) -> np.ndarray:
    """FRD -> NED quaternions (ZYX) for a sweep of pitch at fixed yaw and roll (gimbal-lock demonstrations)."""
    p = np.radians(np.asarray(pitch_deg, float))
    return Q.from_euler_zyx(np.full_like(p, np.radians(yaw_deg)), p, np.full_like(p, np.radians(roll_deg)))
