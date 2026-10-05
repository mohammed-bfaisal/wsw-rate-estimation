"""Synthetic truth for E10 (tasks 10.5 and 10.6). Everything produced here is SIMULATED.

Motion is defined by Euler angles (ZYX, body FLU -> ENU, the vendored core's convention) as smooth functions of
time with ANALYTIC derivatives, so the true body rate is exact (no finite-difference lag in the truth):
w_body = W(roll, pitch) @ [roll_dot, pitch_dot, yaw_dot] (``angles.euler_rates_to_body``, itself tested against
the core).

Sensor model: BNO055 datasheet-level values (BST-BNO055-DS000 sec. 1, the same numbers as the vendored
``_core.sim.trajectory.SensorModel``): accelerometer white noise 0.0104 m/s^2 (150 ug/sqrt(Hz) at 50 Hz bandwidth),
quantised 0.01 m/s^2; magnetometer 0.3 uT, quantised 1/16 uT; gyroscope 0.10 dps white noise plus a constant bias,
quantised 1/16 dps (the gyro is the REFERENCE channel; the estimators never see it). ``noise_scale`` multiplies
every noise term (satsim profiles: quiet x0.5, nominal x1, harsh x2, worst x4).

The E10 protocol (``e10_protocol``): hover, slow in-place yaw oscillation, hover, fast yaw oscillation, hover,
slow roll oscillation, hover; oscillations start and end at zero rate (whole cycles), so there is no translation
and |a| = g throughout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._core import quat as Q
from .._core.data.schema import ImuLog, label_segments
from .angles import euler_rates_to_body

G = 9.80665
M_ENU = np.array([0.0, 30.0, -35.0])        # uT, north + down (as the core's sensor model)


@dataclass
class NoiseModel:
    accel_mps2: float = 0.0104
    mag_ut: float = 0.3
    gyro_dps: float = 0.10
    gyro_bias_dps: tuple[float, float, float] = (0.2, -0.15, 0.1)
    noise_scale: float = 1.0
    quantise: bool = True


@dataclass
class Motion:
    """A segment: kind in {hover, osc, ramp, step, const}; axis in {roll, pitch, yaw}."""

    kind: str
    duration: float
    axis: str = "yaw"
    freq_hz: float = 0.0
    peak_dps: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)


E10_PROTOCOL: list[Motion] = [
    Motion("hover", 6.0),
    Motion("osc", 10.0, "yaw", freq_hz=0.2, peak_dps=20.0),      # slow
    Motion("hover", 3.0),
    Motion("osc", 6.0, "yaw", freq_hz=1.0, peak_dps=90.0),       # fast
    Motion("hover", 3.0),
    Motion("osc", 10.0, "roll", freq_hz=0.3, peak_dps=25.0),     # slow, tilt axis
    Motion("hover", 4.0),
]

_AX = {"roll": 0, "pitch": 1, "yaw": 2}


def euler_truth(motions: list[Motion], rate_hz: float = 100.0, yaw0_deg: float = 30.0,
                t_jitter_s: float = 0.0, seed: int = 0) -> dict[str, Any]:
    """Euler angles, Euler rates (analytic) and labels. ``t_jitter_s`` adds uniform timestamp jitter (uneven dt)."""
    rng = np.random.default_rng(seed)
    total = sum(m.duration for m in motions)
    n = int(round(total * rate_hz))
    t = np.arange(n) / rate_hz
    if t_jitter_s > 0:
        t = t + rng.uniform(-t_jitter_s, t_jitter_s, n)
        t[0] = 0.0
        t = np.maximum.accumulate(t + np.arange(n) * 1e-9)
    ang = np.zeros((n, 3))
    rate = np.zeros((n, 3))
    ang[:, 2] = np.radians(yaw0_deg)
    starts = np.cumsum([0.0] + [m.duration for m in motions])
    offset = np.array([0.0, 0.0, np.radians(yaw0_deg)])
    segs = []
    for i, m in enumerate(motions):
        sel = (t >= starts[i]) & (t < starts[i + 1]) if i < len(motions) - 1 else (t >= starts[i])
        tau = t[sel] - starts[i]
        j = _AX.get(m.axis, 2)
        a = np.zeros((sel.sum(), 3)) + offset
        w = np.zeros((sel.sum(), 3))
        pk = np.radians(m.peak_dps)
        if m.kind == "osc":                      # theta = (pk / W) sin(W tau): rate = pk cos(W tau)
            W = 2 * np.pi * m.freq_hz
            a[:, j] += pk / W * np.sin(W * tau)
            w[:, j] = pk * np.cos(W * tau)
            end_inc = pk / W * np.sin(W * m.duration)
        elif m.kind == "const":                  # constant rate (angle ramp)
            a[:, j] += pk * tau
            w[:, j] = pk
            end_inc = pk * m.duration
        elif m.kind == "step":                   # rate step at params["at"] from 0 to pk
            at = float(m.params.get("at", m.duration / 2))
            on = tau >= at
            a[:, j] += np.where(on, pk * (tau - at), 0.0)
            w[:, j] = np.where(on, pk, 0.0)
            end_inc = pk * max(0.0, m.duration - at)
        elif m.kind == "ramp":                   # rate ramp: w = slope * tau (slope in deg/s^2 in params)
            sl = np.radians(float(m.params.get("slope_dps2", 10.0)))
            a[:, j] += 0.5 * sl * tau ** 2
            w[:, j] = sl * tau
            end_inc = 0.5 * sl * m.duration ** 2
        elif m.kind == "hover":
            end_inc = 0.0
        else:
            raise ValueError(f"unknown motion kind {m.kind!r}")
        ang[sel], rate[sel] = a, w
        offset = offset.copy()
        offset[j] += end_inc
        label = "hover" if m.kind == "hover" else ("fast" if m.peak_dps >= 45 else "slow")
        segs.append({"kind": label, "t_start": float(starts[i]), "t_end": float(starts[i + 1]),
                     "motion": m.kind, "axis": m.axis, "freq_hz": m.freq_hz, "peak_dps": m.peak_dps})
    return {"t": t, "euler": ang, "euler_rates": rate, "segments": segs}


def _quant(x, lsb, on):
    return np.round(x / lsb) * lsb if on else x


def make_log(truth: dict[str, Any], noise: NoiseModel | None = None, seed: int = 1) -> tuple[ImuLog, dict[str, Any]]:
    """BNO055-like ImuLog (source SYNTHETIC) from Euler truth, plus the truth dict (scoring only)."""
    noise = noise or NoiseModel()
    rng = np.random.default_rng(seed)
    t, e, er = truth["t"], truth["euler"], truth["euler_rates"]
    n = len(t)
    k = noise.noise_scale
    q = Q.from_euler_zyx(e[:, 2], e[:, 1], e[:, 0])
    w_body = euler_rates_to_body(e[:, 0], e[:, 1], er)
    f = Q.rotate_passive(q, np.array([0.0, 0.0, G])) + rng.normal(0, noise.accel_mps2 * k, (n, 3))
    m = Q.rotate_passive(q, M_ENU) + rng.normal(0, noise.mag_ut * k, (n, 3))
    g = np.degrees(w_body) + np.array(noise.gyro_bias_dps) * k + rng.normal(0, noise.gyro_dps * k, (n, 3))
    qz = noise.quantise
    f, m, g = _quant(f, 0.01, qz), _quant(m, 1 / 16, qz), _quant(g, 1 / 16, qz)
    cols = {"t": t, "ax": f[:, 0], "ay": f[:, 1], "az": f[:, 2], "gx": g[:, 0], "gy": g[:, 1], "gz": g[:, 2],
            "mx": m[:, 0], "my": m[:, 1], "mz": m[:, 2], "qw": q[:, 0], "qx": q[:, 1], "qy": q[:, 2], "qz": q[:, 3],
            "gravx": np.full(n, np.nan), "gravy": np.full(n, np.nan), "gravz": np.full(n, np.nan),
            "segment": label_segments(t, truth["segments"])}
    meta = {"source": "SYNTHETIC", "segments": truth["segments"],
            "provenance": {"source": "SYNTHETIC", "generator": "rateest.e10.synthetic", "seed": seed,
                           "noise_scale": k, "label": "SIMULATED"}}
    tr = {"t": t, "w_body_dps": np.degrees(w_body), "euler": e, "euler_rates": er, "q": q,
          "segments": truth["segments"]}
    return ImuLog(cols, meta), tr


def e10_dataset(seed: int = 7, noise_scale: float = 1.0, rate_hz: float = 100.0,
                motions: list[Motion] | None = None, t_jitter_s: float = 0.0) -> tuple[ImuLog, dict[str, Any]]:
    """The E10 protocol as a SIMULATED log plus truth."""
    tr = euler_truth(motions or E10_PROTOCOL, rate_hz, t_jitter_s=t_jitter_s, seed=seed)
    return make_log(tr, NoiseModel(noise_scale=noise_scale), seed=seed + 1)
