"""Data-quality flags for an E10 log (task 10.11, fault rehearsal; PLAN_00 Appendix T8). Gyro-free: only time,
accelerometer and magnetometer are read, so the checks also run on hardware logs and in M4G mode.

Each flag says what was seen and where; nothing is repaired here (gaps are bridged by the filter's prediction,
translating samples are excluded from scoring by the segment rule, and the report prints these flags).

* ``gaps``: timestamp steps longer than 1.5 x the median dt (dropped samples, NACK bursts);
* ``reordered`` / ``duplicates``: timestamps going backwards or repeating (before cleaning);
* ``missing_rows``: rows whose accelerometer or magnetometer is NaN (a failed register read);
* ``accel_norm``: samples where | |a| - g | exceeds 3 m/s^2 (a knock or an accelerometer spike; such samples are
  already excluded from scoring by the translation rule with its 0.6 m/s^2 threshold);
* ``mag_step``: sample-to-sample magnetometer jumps larger than 8 uT (an external field switching on or off, or
  the chip applying a new hard-iron calibration); a rotation at 90 deg/s moves a 50 uT field by < 1 uT per 10 ms
  sample and the noise of the worst satsim profile is 1.2 uT, so 8 uT is far outside both. The yaw angle is
  unreliable after a step until the cause is known. (A norm check does not work here: with an uncalibrated hard
  iron the norm itself changes with orientation.)
"""

from __future__ import annotations

from typing import Any

import numpy as np

G = 9.80665
GAP_FACTOR = 1.5
ACCEL_SPIKE_MPS2 = 3.0
MAG_STEP_UT = 8.0


def _runs(mask: np.ndarray, t: np.ndarray) -> list[list[float]]:
    out: list[list[float]] = []
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return out
    starts = np.r_[idx[0], idx[1:][np.diff(idx) > 1]]
    ends = np.r_[idx[:-1][np.diff(idx) > 1], idx[-1]]
    return [[round(float(t[s]), 3), round(float(t[e]), 3)] for s, e in zip(starts, ends)]


def quality_flags(log) -> dict[str, Any]:
    cols = log.columns
    t_raw = np.asarray(cols["t"], float)
    fin = np.isfinite(t_raw)
    d_raw = np.diff(t_raw[fin])
    order = np.argsort(np.where(fin, t_raw, np.inf), kind="stable")
    t = t_raw[order]
    acc = np.stack([np.asarray(cols[c], float)[order] for c in ("ax", "ay", "az")], -1)
    mag = np.stack([np.asarray(cols[c], float)[order] for c in ("mx", "my", "mz")], -1)
    d = np.diff(t[np.isfinite(t)])
    dpos = d[d > 0]
    med = float(np.median(dpos)) if len(dpos) else float("nan")
    tt = t[np.isfinite(t)]
    gap_idx = np.flatnonzero(d > GAP_FACTOR * med) if np.isfinite(med) else np.array([], int)
    gaps = [[round(float(tt[i]), 3), round(float(tt[i + 1]), 3)] for i in gap_idx]
    missing = ~np.all(np.isfinite(np.c_[acc, mag]), axis=1)
    an = np.linalg.norm(acc, axis=1)
    spike = np.isfinite(an) & (np.abs(an - G) > ACCEL_SPIKE_MPS2)
    dm = np.r_[0.0, np.linalg.norm(np.diff(mag, axis=0), axis=1)]
    mag_bad = np.isfinite(dm) & (dm > MAG_STEP_UT)
    flags = {
        "n": int(len(t_raw)),
        "dt_median_s": med,
        "gaps": gaps,
        "gap_samples_missing": int(sum(round((b - a) / med) - 1 for a, b in gaps)) if gaps else 0,
        "reordered": int((d_raw < 0).sum()),
        "duplicates": int((d_raw == 0).sum()),
        "missing_rows": int(missing.sum()),
        "accel_norm": {"n": int(spike.sum()), "runs": _runs(spike, t)},
        "mag_step": {"n": int(mag_bad.sum()), "times": [round(float(x), 3) for x in t[mag_bad][:20]]},
    }
    flags["any"] = bool(gaps or flags["reordered"] or flags["duplicates"] or flags["missing_rows"]
                        or spike.any() or mag_bad.any())
    return flags


def describe(flags: dict[str, Any]) -> str:
    """One line for the report."""
    if not flags.get("any"):
        return "no data-quality flags (no gaps, no reordering, no NaN rows, no accelerometer spikes, no magnetometer steps)"
    parts = []
    if flags["gaps"]:
        parts.append(f"{len(flags['gaps'])} timestamp gaps (~{flags['gap_samples_missing']} samples missing)")
    if flags["reordered"] or flags["duplicates"]:
        parts.append(f"{flags['reordered']} reordered and {flags['duplicates']} duplicate timestamps")
    if flags["missing_rows"]:
        parts.append(f"{flags['missing_rows']} rows with NaN accelerometer/magnetometer")
    if flags["accel_norm"]["n"]:
        parts.append(f"accelerometer norm off by > {ACCEL_SPIKE_MPS2:g} m/s^2 in {flags['accel_norm']['n']} samples "
                     f"(at {', '.join(f'{a}-{b} s' for a, b in flags['accel_norm']['runs'][:3])})")
    if flags["mag_step"]["n"]:
        parts.append(f"{flags['mag_step']['n']} magnetometer steps > {MAG_STEP_UT:g} uT "
                     f"(at {', '.join(f'{x} s' for x in flags['mag_step']['times'][:4])})")
    return "; ".join(parts)
