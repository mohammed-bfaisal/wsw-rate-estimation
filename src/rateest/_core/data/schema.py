"""Canonical IMU log (BNO055-shaped) shared by E7-E10.

Columns (chip frame for vectors; the BNO055 quaternion is chip -> world, Hamilton scalar first):

    t                      s       sample time (sensor clock)
    ax ay az               m/s^2   accelerometer (specific force: +9.81 on z when the board lies flat)
    gx gy gz               deg/s   gyroscope
    mx my mz               uT      magnetometer
    qw qx qy qz            1       fused quaternion (BNO055 registers 0x20-0x27)
    gravx gravy gravz      m/s^2   fused gravity vector (registers 0x2E-0x33; same sign as the accelerometer)

Optional: eh er ep (Euler heading/roll/pitch, deg), linx liny linz (linear acceleration, m/s^2), temp_c,
cal_sys cal_gyr cal_acc cal_mag (0-3), segment (text label). Units travel in a sidecar ``<file>.units.json``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "bodyned-imu-log-v1"
REQUIRED = ["t", "ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz", "qw", "qx", "qy", "qz",
            "gravx", "gravy", "gravz"]
OPTIONAL = ["eh", "er", "ep", "linx", "liny", "linz", "temp_c", "cal_sys", "cal_gyr", "cal_acc", "cal_mag",
            "segment"]
UNITS = {"t": "s", "ax": "m/s^2", "ay": "m/s^2", "az": "m/s^2", "gx": "deg/s", "gy": "deg/s", "gz": "deg/s",
         "mx": "uT", "my": "uT", "mz": "uT", "qw": "1", "qx": "1", "qy": "1", "qz": "1",
         "gravx": "m/s^2", "gravy": "m/s^2", "gravz": "m/s^2", "eh": "deg", "er": "deg", "ep": "deg",
         "linx": "m/s^2", "liny": "m/s^2", "linz": "m/s^2", "temp_c": "degC", "cal_sys": "0-3",
         "cal_gyr": "0-3", "cal_acc": "0-3", "cal_mag": "0-3", "segment": "label"}
FRAMES = {
    "vectors": "BNO055 chip frame (x, y on the board, z out of the top; satsim mounts it x forward, y left, z up)",
    "quaternion": "Hamilton scalar first (w, x, y, z), chip -> BNO055 world frame (ENU in satsim)",
    "gravity_sign": "gravity register has the accelerometer's sign: +9.81 on z when flat (points up)",
}
#: allowed values of meta["source"] (PLAN_00 Appendix T3 plus pure-Python synthetic data)
SOURCES = ("TWIN", "REPLAY", "REAL", "SYNTHETIC")
SOURCE_LABEL = {
    "TWIN": "SIMULATED via satsim (digital twin)",
    "REPLAY": "REPLAY of a recorded dataset",
    "REAL": "REAL log",
    "SYNTHETIC": "SIMULATED synthetic (pure-Python generator)",
}
TWIN_SENTENCE = "This result is from the digital twin; it has not been measured on hardware."


@dataclass
class ImuLog:
    """Columns keyed by canonical name (numpy arrays of equal length) plus metadata.

    ``meta`` keys used across the repos: ``source`` (one of :data:`SOURCES`), ``provenance`` (dict),
    ``file`` and ``sha256`` (for file-backed logs), ``segments`` (list of {kind, t_start, t_end}).
    """

    columns: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        lens = {k: len(v) for k, v in self.columns.items()}
        if len(set(lens.values())) > 1:
            raise ValueError(f"columns have different lengths: {lens}")
        src = str(self.meta.get("source", "SYNTHETIC")).upper()
        if src not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {src!r}")
        self.meta["source"] = src

    # ------------------------------------------------------------ accessors
    def __len__(self) -> int:
        return len(next(iter(self.columns.values()))) if self.columns else 0

    def has(self, *names: str) -> bool:
        return all(n in self.columns for n in names)

    def _vec(self, *names: str) -> np.ndarray:
        missing = [n for n in names if n not in self.columns]
        if missing:
            raise KeyError(f"log has no column(s) {missing}")
        return np.stack([np.asarray(self.columns[n], float) for n in names], axis=-1)

    @property
    def t(self) -> np.ndarray:
        return np.asarray(self.columns["t"], float)

    @property
    def accel(self) -> np.ndarray:
        return self._vec("ax", "ay", "az")

    @property
    def gyro_dps(self) -> np.ndarray:
        return self._vec("gx", "gy", "gz")

    @property
    def mag(self) -> np.ndarray:
        return self._vec("mx", "my", "mz")

    @property
    def quat(self) -> np.ndarray:
        return self._vec("qw", "qx", "qy", "qz")

    @property
    def grav(self) -> np.ndarray:
        return self._vec("gravx", "gravy", "gravz")

    @property
    def segment(self) -> np.ndarray | None:
        s = self.columns.get("segment")
        return None if s is None else np.asarray(s, dtype=object)

    @property
    def source(self) -> str:
        return str(self.meta["source"])

    @property
    def label(self) -> str:
        return SOURCE_LABEL[self.source]

    def select(self, mask) -> "ImuLog":
        m = mask if isinstance(mask, slice) else np.asarray(mask)
        return ImuLog({k: np.asarray(v)[m] for k, v in self.columns.items()}, dict(self.meta))

    def missing_required(self) -> list[str]:
        return [c for c in REQUIRED if c not in self.columns]

    def provenance_line(self) -> str:
        """One line for reports: source label, file and hash when file-backed, TWIN sentence when twin."""
        parts = [self.label]
        if self.meta.get("file"):
            parts.append(f"file {Path(str(self.meta['file'])).name} sha256 {str(self.meta.get('sha256', ''))[:16]}")
        prov = self.meta.get("provenance") or {}
        for k in ("scenario", "seed", "profile", "satsim_commit"):
            if prov.get(k) is not None:
                parts.append(f"{k} {prov[k]}")
        if self.source == "TWIN":
            parts.append(TWIN_SENTENCE)
        elif self.source == "SYNTHETIC":
            parts.append("Synthetic data; not measured on hardware.")
        return "; ".join(parts)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label_segments(t, segments: list[dict[str, Any]] | None) -> np.ndarray:
    """Per-sample segment label from [{kind, t_start, t_end}, ...] (the last segment includes its end time);
    samples outside every segment get ''."""
    tt = np.asarray(t, float)
    out = np.full(tt.shape, "", dtype=object)
    segs = list(segments or [])
    for i, s in enumerate(segs):
        end = float(s["t_end"])
        m = (tt >= float(s["t_start"])) & ((tt < end) | ((i == len(segs) - 1) & (tt <= end + 1e-9)))
        out[m] = str(s.get("kind", s.get("label", "")))
    return out
