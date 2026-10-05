"""Loaders and writers for the canonical IMU log: CSV and JSON lines, with tolerant column mapping.

Column names are matched in this order: an explicit mapping (dict or YAML file: ``columns: {canonical: theirs}``),
then the exact canonical name, then a built-in alias table (case-insensitive, ignoring spaces, dashes and
underscores). Units come from the sidecar ``<file>.units.json`` or the mapping's ``units:`` block and are
converted to the canonical units (see :data:`CONVERSIONS`).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .schema import FRAMES, OPTIONAL, REQUIRED, SCHEMA, UNITS, ImuLog, sha256_file

#: alias -> canonical (keys are normalised: lower case, no spaces, dashes or underscores)
ALIASES: dict[str, str] = {}
for _canon, _names in {
    "t": ["time", "timestamp", "ts", "tsec", "times", "timesensor", "tsensor"],
    "ax": ["accx", "accelx", "accelerationx", "linaccx_raw"], "ay": ["accy", "accely", "accelerationy"],
    "az": ["accz", "accelz", "accelerationz"],
    "gx": ["gyrx", "gyrox", "gyroxdps", "gxdps"], "gy": ["gyry", "gyroy", "gyroydps", "gydps"],
    "gz": ["gyrz", "gyroz", "gyrozdps", "gzdps"],
    "mx": ["magx", "magxut", "mxut"], "my": ["magy", "magyut", "myut"], "mz": ["magz", "magzut", "mzut"],
    "qw": ["quatw", "quaternionw", "q0", "w"], "qx": ["quatx", "quaternionx", "q1"],
    "qy": ["quaty", "quaterniony", "q2"], "qz": ["quatz", "quaternionz", "q3"],
    "gravx": ["gravityx", "grvx", "gx_grav"], "gravy": ["gravityy", "grvy"], "gravz": ["gravityz", "grvz"],
    "eh": ["heading", "headingdeg", "yaw", "euler_h", "eulerh"], "er": ["roll", "rolldeg", "eulerr"],
    "ep": ["pitch", "pitchdeg", "eulerp"],
    "linx": ["linaccx", "linearaccelx", "liax"], "liny": ["linaccy", "linearaccely", "liay"],
    "linz": ["linaccz", "linearaccelz", "liaz"],
    "temp_c": ["temp", "temperature", "tempc"],
    "cal_sys": ["calsys", "syscal", "calibsys"], "cal_gyr": ["calgyr", "calgyro", "gyrocal"],
    "cal_acc": ["calacc", "calaccel", "accelcal"], "cal_mag": ["calmag", "magcal"],
    "segment": ["label", "phase", "segmentlabel"],
}.items():
    for _n in _names:
        ALIASES[re.sub(r"[\s_\-]", "", _n.lower())] = _canon

#: (canonical unit, given unit) -> factor; value_canonical = value_given * factor
CONVERSIONS: dict[tuple[str, str], float] = {
    ("s", "ms"): 1e-3, ("s", "us"): 1e-6, ("s", "ns"): 1e-9,
    ("m/s^2", "g"): 9.80665, ("m/s^2", "mg"): 9.80665e-3, ("m/s^2", "lsb_bno055"): 0.01,
    ("deg/s", "rad/s"): 180.0 / np.pi, ("deg/s", "rps"): 180.0 / np.pi, ("deg/s", "lsb_bno055"): 1 / 16.0,
    ("uT", "mT"): 1e3, ("uT", "gauss"): 100.0, ("uT", "lsb_bno055"): 1 / 16.0,
    ("1", "lsb_bno055"): 1 / 16384.0,
    ("deg", "rad"): 180.0 / np.pi, ("deg", "lsb_bno055"): 1 / 16.0,
}
TEXT_COLUMNS = {"segment"}


def _norm(name: str) -> str:
    return re.sub(r"[\s_\-]", "", str(name).strip().lower())


def load_mapping(mapping: str | Path | dict[str, Any] | None, profile: str | None = None) -> dict[str, Any]:
    """A mapping dict ``{columns: {canonical: theirs}, units: {canonical: unit}, scale: {canonical: k}}``.

    A YAML file may hold several named mappings under ``mappings:``; pick one with ``profile``.
    """
    if mapping is None:
        return {}
    if isinstance(mapping, dict):
        m = mapping
    else:
        import yaml

        m = yaml.safe_load(Path(mapping).read_text(encoding="utf-8")) or {}
    if "mappings" in m:
        maps = m["mappings"] or {}
        if profile is None:
            if len(maps) != 1:
                raise ValueError(f"mapping file has {len(maps)} profiles {list(maps)}; choose one")
            profile = next(iter(maps))
        m = maps[profile] or {}
    return {"columns": dict(m.get("columns") or {}), "units": dict(m.get("units") or {}),
            "scale": dict(m.get("scale") or {}), "segments": m.get("segments")}


def resolve_columns(header: list[str], mapping: dict[str, Any] | None = None) -> dict[str, str]:
    """canonical -> header name for every canonical column that can be found."""
    mapping = mapping or {}
    explicit = mapping.get("columns", {})
    by_norm = {_norm(h): h for h in header}
    out: dict[str, str] = {}
    for canon in REQUIRED + OPTIONAL:
        theirs = explicit.get(canon)
        if theirs:
            if theirs not in header:
                raise KeyError(f"mapping says {canon} <- {theirs!r}, but the file has no such column")
            out[canon] = theirs
        elif canon in header:
            out[canon] = canon
        elif _norm(canon) in by_norm:
            out[canon] = by_norm[_norm(canon)]
    for nh, h in by_norm.items():
        c = ALIASES.get(nh)
        if c and c not in out and h not in out.values():
            out[c] = h
    return out


def _sidecar(path: Path) -> dict[str, Any]:
    p = path.with_name(path.name + ".units.json")
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _convert(columns: dict[str, np.ndarray], units: dict[str, str], scale: dict[str, float]) -> list[str]:
    notes = []
    for c, given in (units or {}).items():
        if c not in columns or c in TEXT_COLUMNS:
            continue
        canon = UNITS.get(c)
        if canon is None or given == canon:
            continue
        k = CONVERSIONS.get((canon, given))
        if k is None:
            raise ValueError(f"no conversion for column {c} from {given!r} to {canon!r}")
        columns[c] = columns[c] * k
        notes.append(f"{c}: {given} -> {canon} (x{k:g})")
    for c, k in (scale or {}).items():
        if c in columns and c not in TEXT_COLUMNS:
            columns[c] = columns[c] * float(k)
            notes.append(f"{c}: scaled x{float(k):g}")
    return notes


def _finish(raw: dict[str, list[Any]], header: list[str], path: Path, mapping, source: str | None,
            meta_extra: dict[str, Any] | None) -> ImuLog:
    m = mapping or {}
    side = _sidecar(path)
    cols = resolve_columns(header, m)
    columns: dict[str, np.ndarray] = {}
    for canon, theirs in cols.items():
        vals = raw[theirs]
        if canon in TEXT_COLUMNS:
            columns[canon] = np.array(["" if v is None else str(v) for v in vals], dtype=object)
        else:
            columns[canon] = np.array([np.nan if v in ("", None) else float(v) for v in vals], dtype=float)
    units = dict(side.get("units") or {})
    units.update((m or {}).get("units") or {})
    notes = _convert(columns, units, (m or {}).get("scale") or {})
    meta: dict[str, Any] = {"file": str(path), "sha256": sha256_file(path), "unit_conversions": notes,
                            "column_map": cols}
    if side.get("provenance"):
        meta["provenance"] = side["provenance"]
    if side.get("segments"):
        meta["segments"] = side["segments"]
    if (m or {}).get("segments"):
        meta["segments"] = m["segments"]
    src = source or side.get("source") or (side.get("provenance") or {}).get("source") or "REAL"
    meta["source"] = str(src).upper()
    meta.update(meta_extra or {})
    return ImuLog(columns, meta)


def load_csv(path: str | Path, mapping: str | Path | dict[str, Any] | None = None, source: str | None = None,
             mapping_profile: str | None = None) -> ImuLog:
    """Load a CSV log. ``source`` defaults to the sidecar's, else REAL (a file of unknown origin is treated as a
    real log; pass ``source=`` to say otherwise)."""
    p = Path(path)
    with open(p, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(row for row in f if not row.lstrip().startswith("#")))
    if not rows:
        raise ValueError(f"{p}: empty file")
    header = [h.strip() for h in rows[0]]
    raw: dict[str, list[Any]] = {h: [] for h in header}
    for r in rows[1:]:
        if not r:
            continue
        for h, v in zip(header, r):
            raw[h].append(v.strip())
    m = load_mapping(mapping, mapping_profile) if mapping is not None else {}
    return _finish(raw, header, p, m, source, None)


def load_jsonl(path: str | Path, mapping: str | Path | dict[str, Any] | None = None, source: str | None = None,
               mapping_profile: str | None = None) -> ImuLog:
    """Load JSON lines (one object per sample; nested lists like ``"accel": [x, y, z]`` are flattened to
    ``accel_x``... before mapping)."""
    p = Path(path)
    recs = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            recs.append(_flatten(json.loads(line)))
    if not recs:
        raise ValueError(f"{p}: no records")
    header = list(dict.fromkeys(k for r in recs for k in r))
    raw = {h: [r.get(h) for r in recs] for h in header}
    m = load_mapping(mapping, mapping_profile) if mapping is not None else {}
    return _finish(raw, header, p, m, source, None)


_QUAT_SUFFIX = ("w", "x", "y", "z")


def _flatten(rec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in rec.items():
        if isinstance(v, (list, tuple)):
            names = _QUAT_SUFFIX if len(v) == 4 else ("x", "y", "z") if len(v) == 3 else range(len(v))
            for n, x in zip(names, v):
                out[f"{k}_{n}"] = x
        else:
            out[k] = v
    return out


def load_any(path: str | Path, **kw: Any) -> ImuLog:
    p = Path(path)
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        return load_jsonl(p, **kw)
    return load_csv(p, **kw)


def write_units_sidecar(path: str | Path, log: ImuLog) -> Path:
    p = Path(path)
    side = p.with_name(p.name + ".units.json")
    payload = {"schema": SCHEMA, "units": {c: UNITS[c] for c in log.columns if c in UNITS}, "frames": FRAMES,
               "source": log.source, "provenance": log.meta.get("provenance", {}),
               "segments": log.meta.get("segments", [])}
    side.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return side


def save_csv(path: str | Path, log: ImuLog, float_fmt: str = "%.6g") -> Path:
    """Write the canonical CSV (canonical column order) plus the units sidecar."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    order = [c for c in REQUIRED + OPTIONAL if c in log.columns]
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(order)
        cols = [log.columns[c] for c in order]
        for i in range(len(log)):
            w.writerow([str(c[i]) if order[j] in TEXT_COLUMNS else
                        ("" if not np.isfinite(c[i]) else float_fmt % c[i]) for j, c in enumerate(cols)])
    write_units_sidecar(p, log)
    return p


def save_jsonl(path: str | Path, log: ImuLog) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    order = [c for c in REQUIRED + OPTIONAL if c in log.columns]
    with open(p, "w", encoding="utf-8") as f:
        for i in range(len(log)):
            rec = {c: (str(log.columns[c][i]) if c in TEXT_COLUMNS else float(log.columns[c][i])) for c in order}
            f.write(json.dumps(rec) + "\n")
    write_units_sidecar(p, log)
    return p
