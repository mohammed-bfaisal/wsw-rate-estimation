"""BNO055 data from the satsim digital twin, read at register level (the same bytes a real chip returns).

satsim is OPTIONAL: nothing here imports it at module import time. Every entry point raises
:class:`SatsimUnavailable` with a clear message when satsim is not installed.

Register map and scale factors (BNO055 datasheet BST-BNO055-DS000 section 3.6.5 / 4.3; the same values are
coded in satsim ``src/satsim/devices/bno055.py`` (writer) and ``src/satsim/hal/imu.py`` (reader), which is
where they were taken from for this module; UNIT_SEL = 0x80: m/s^2, dps, degrees, Celsius, Android):

    0x08 ACC_DATA  3 x int16 LE   1 m/s^2 = 100 LSB
    0x0E MAG_DATA  3 x int16 LE   1 uT    = 16 LSB
    0x14 GYR_DATA  3 x int16 LE   1 dps   = 16 LSB
    0x1A EUL_DATA  3 x int16 LE   1 deg   = 16 LSB   (heading, roll, pitch)
    0x20 QUA_DATA  4 x int16 LE   1       = 2^14 LSB (w, x, y, z)
    0x28 LIA_DATA  3 x int16 LE   1 m/s^2 = 100 LSB
    0x2E GRV_DATA  3 x int16 LE   1 m/s^2 = 100 LSB
    0x34 TEMP      int8           1 C
    0x35 CALIB_STAT               sys<<6 | gyr<<4 | acc<<2 | mag

Three ways in:

* :func:`record_scenario` runs a satsim scenario on a PRIVATE in-process twin (event clock, deterministic, does
  not touch the shared twin) and reads the register block on every 100 Hz sample. It returns the log and,
  separately, the truth sidecar (for scoring only; the algorithm never receives it).
* :func:`record_device` reads an opened HAL device (``satsim_client.kit.connect("imu")``): twin, replay or real
  driver from the site file, so the same code runs on hardware day.
* :func:`peek_shared_twin` reads the shared ``satsim up`` twin over the I2C bridge READ-ONLY (no mode or unit
  writes), with the port taken from ``config/satsim_endpoints.json``.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .schema import ImuLog, label_segments

BLOCK_START, BLOCK_LEN = 0x08, 46
REG = {"ACC": 0x08, "MAG": 0x0E, "GYR": 0x14, "EUL": 0x1A, "QUA": 0x20, "LIA": 0x28, "GRV": 0x2E, "TEMP": 0x34,
       "CALIB": 0x35, "UNIT_SEL": 0x3B, "OPR_MODE": 0x3D, "PAGE_ID": 0x07, "CHIP_ID": 0x00}
SCALE = {"acc": 100.0, "mag": 16.0, "gyr": 16.0, "eul": 16.0, "qua": 16384.0, "lia": 100.0, "grv": 100.0}
CHIP_ID = 0xA0
FUSION_MODES = {0x08, 0x09, 0x0A, 0x0B, 0x0C}
UNIT_SEL_EXPECTED = 0x80


class SatsimUnavailable(RuntimeError):
    """satsim (or satsim_client) cannot be imported."""


def satsim_available() -> bool:
    try:
        import satsim  # noqa: F401
        import satsim_client  # noqa: F401
    except Exception:
        return False
    return True


def _need_satsim() -> None:
    if not satsim_available():
        raise SatsimUnavailable("satsim not installed (add ..\\wsw-satsim\\src to PYTHONPATH or install it)")


# ------------------------------------------------------------------ registers
def decode_block(raw: bytes) -> dict[str, Any]:
    """Decode the 46-byte block 0x08..0x35 into physical values (UNIT_SEL = 0x80)."""
    if len(raw) < BLOCK_LEN:
        raise ValueError(f"need {BLOCK_LEN} bytes from 0x08, got {len(raw)}")
    v = struct.unpack("<3h3h3h3h4h3h3h", bytes(raw[:44]))
    c = raw[45]
    return {"acc": np.array(v[0:3]) / SCALE["acc"], "mag": np.array(v[3:6]) / SCALE["mag"],
            "gyr": np.array(v[6:9]) / SCALE["gyr"], "eul": np.array(v[9:12]) / SCALE["eul"],
            "qua": np.array(v[12:16]) / SCALE["qua"], "lia": np.array(v[16:19]) / SCALE["lia"],
            "grv": np.array(v[19:22]) / SCALE["grv"], "temp": struct.unpack("b", bytes(raw[44:45]))[0],
            "calib": (c >> 6 & 3, c >> 4 & 3, c >> 2 & 3, c & 3)}


def read_block(bus, addr: int = 0x28) -> bytes:
    return bytes(bus.read_i2c_block_data(addr, BLOCK_START, BLOCK_LEN))


_COLS = ["t", "ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz", "qw", "qx", "qy", "qz", "gravx", "gravy",
         "gravz", "eh", "er", "ep", "linx", "liny", "linz", "temp_c", "cal_sys", "cal_gyr", "cal_acc", "cal_mag"]


def _row(t: float, d: dict[str, Any]) -> list[float]:
    return [t, *d["acc"], *d["gyr"], *d["mag"], *d["qua"], *d["grv"], *d["eul"], *d["lia"], d["temp"], *d["calib"]]


def rows_to_log(rows: list[list[float]], meta: dict[str, Any]) -> ImuLog:
    a = np.array(rows, dtype=float).reshape(-1, len(_COLS))
    return ImuLog({c: a[:, i] for i, c in enumerate(_COLS)}, meta)


# ------------------------------------------------------------------ endpoints and site
def endpoint(name: str, path: str | Path = "config/satsim_endpoints.json") -> tuple[str, int]:
    """(host, port) of a satsim endpoint from the file written by ``satsim endpoints --write`` (never hard-coded)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run `satsim endpoints --write {p.as_posix()}`")
    doc = json.loads(p.read_text(encoding="utf-8"))
    for e in doc.get("endpoints", []):
        if e.get("name") == name:
            return str(e["host"]), int(e["port"])
    raise KeyError(f"no endpoint {name!r} in {p}")


def site_with_endpoints(site_path: str | Path | None = "config/site.yaml",
                        endpoints_path: str | Path = "config/satsim_endpoints.json") -> dict[str, Any]:
    """The HAL site dict from our ``config/site.yaml`` with the IMU twin port taken from the endpoints file."""
    _need_satsim()
    from satsim.hal.site import load_site

    site = load_site(site_path if site_path and Path(site_path).exists() else None)
    site = json.loads(json.dumps(site))
    try:
        host, port = endpoint("bno055_i2c", endpoints_path)
        site["devices"]["imu"].setdefault("twin", {}).update({"host": host, "port": port})
    except (FileNotFoundError, KeyError):
        pass
    return site


def connect_imu(site: dict[str, Any] | str | Path | None = None, twin=None, driver: str | None = None, clock=None):
    """``satsim_client.kit.connect("imu", ...)`` with our site/endpoints; returns the (not yet opened) device."""
    _need_satsim()
    from satsim_client import kit

    if site is None or isinstance(site, (str, Path)):
        site = site_with_endpoints(site if site is not None else "config/site.yaml")
    return kit.connect("imu", site_config=site, driver=driver, twin=twin, clock=clock)


# ------------------------------------------------------------------ recording
def record_device(device, n_samples: int, scenario: str | None = None, seed: int | None = None,
                  profile: str | None = None) -> ImuLog:
    """Read ``n_samples`` from an opened and started HAL BNO055 device; each sample's full register image is read
    in ONE block transfer right after the HAL's fresh-sample read, so all columns come from the same image."""
    rows, sources = [], set()
    for _ in range(int(n_samples)):
        s = device.read()
        sources.add(str(s.prov.source))
        bus = getattr(device, "bus", None)
        if bus is not None and getattr(device, "addr", None) is not None:
            d = decode_block(read_block(bus, device.addr))
        else:  # replay driver: no registers; gravity is not in the trace (see docs/SATSIM_REQUESTS.md)
            d = {"acc": np.array(s.accel_mps2), "gyr": np.array(s.gyro_dps), "mag": np.array(s.mag_ut),
                 "qua": np.array(s.quat_wxyz or (np.nan,) * 4), "grv": np.full(3, np.nan),
                 "eul": np.array(s.euler_deg or (np.nan,) * 3), "lia": np.full(3, np.nan),
                 "temp": s.temp_c if s.temp_c is not None else np.nan, "calib": s.calib or (np.nan,) * 4}
        rows.append(_row(float(s.prov.t_sensor), d))
    src = {"twin": "TWIN", "replay": "REPLAY", "real": "REAL"}.get(sources.pop() if len(sources) == 1 else "twin",
                                                                    "TWIN")
    return rows_to_log(rows, {"source": src, "provenance": _prov(src, scenario, seed, profile)})


def _prov(source: str, scenario: str | None, seed: int | None, profile: str | None, **extra: Any) -> dict[str, Any]:
    try:
        from satsim_client import kit

        return kit.provenance(source.lower(), scenario=scenario, seed=seed, profile=profile, **extra)
    except Exception:  # noqa: BLE001 - provenance never fails the recording
        return {"source": source, "scenario": scenario, "seed": seed, "profile": profile, **extra}


def scenario_segments(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Segment labels from the scenario's own motion plan (the flight plan the experimenter wrote), NOT from the
    truth sidecar: ``motion.segments[*].duration`` accumulated from t = 0."""
    segs, t0 = [], 0.0
    for s in (doc.get("motion") or {}).get("segments", []):
        d = float(s["duration"])
        segs.append({"kind": s["kind"], "t_start": t0, "t_end": t0 + d})
        t0 += d
    return segs


def record_scenario(scenario: str | Path | dict[str, Any], duration_s: float | None = None,
                    profile: str | None = None, seed: int | None = None, faults: list[dict[str, Any]] | None = None,
                    name: str | None = None) -> tuple[ImuLog, dict[str, Any] | None]:
    """Run a satsim scenario on a private in-process twin (event clock) and read the BNO055 register block on
    every published IMU sample. Returns ``(log, truth)``; ``truth`` is the satsim-truth-v1 sidecar (or None) and
    is meant for scoring only.

    The bus subscription is attached the way ``satsim dataset record`` attaches its sink (wrapping
    ``satsim.scenario.extensions.attach`` for the duration of the run, then restoring it).
    """
    _need_satsim()
    import yaml
    from satsim.devices.i2c import SimSMBus
    from satsim.scenario import extensions
    from satsim.scenario.runner import ScenarioRunner

    if isinstance(scenario, dict):
        doc = json.loads(json.dumps(scenario))
        stem = name or str(doc.get("twin", {}).get("name", "scenario"))
        scen_path = None
    else:
        scen_path = Path(scenario)
        doc = yaml.safe_load(scen_path.read_text(encoding="utf-8")) or {}
        stem = name or scen_path.stem
    doc.pop("probe", None)
    doc.pop("probes13", None)
    doc.setdefault("truth", {})
    if profile:
        doc["profile"] = profile
    if seed is not None:
        doc.setdefault("twin", {})["seed"] = int(seed)
    if duration_s is not None:
        doc["duration_s"] = float(duration_s)
        doc.pop("checks", None)
    if faults:
        doc["faults"] = list(doc.get("faults", [])) + list(faults)
    runner = ScenarioRunner(doc, stem)
    rows: list[list[float]] = []
    orig = extensions.attach

    def attach(r):
        bus = SimSMBus(r.twin.i2c)

        def on_imu(topic: str, s: Any) -> None:
            if getattr(s, "kind", "") != "imu":
                return
            try:
                raw = read_block(bus, 0x28)
            except OSError:          # NACK (booting or an injected bus fault): record a gap, not a crash
                rows.append([float(s.prov.t_sensor)] + [np.nan] * (len(_COLS) - 1))
                return
            rows.append(_row(float(s.prov.t_sensor), decode_block(raw)))

        r.twin.bus.subscribe("imu", on_imu)
        return orig(r)

    extensions.attach = attach
    try:
        rep = runner.run()
    finally:
        extensions.attach = orig
    prof = doc.get("profile", "nominal")
    segments = scenario_segments(doc)
    meta: dict[str, Any] = {"source": "TWIN",
            "provenance": _prov("TWIN", stem, int(runner.cfg.seed), str(prof), output_hash=rep.output_hash,
                                scenario_path=None if scen_path is None else scen_path.as_posix()),
            "segments": segments}
    log = rows_to_log(rows, meta)
    if segments:
        log.columns["segment"] = label_segments(log.t, segments)
    return log, getattr(runner, "truth", None)


def peek_shared_twin(n_samples: int = 5, endpoints_path: str | Path = "config/satsim_endpoints.json",
                     timeout_s: float = 2.0) -> dict[str, Any]:
    """Read-only look at the shared twin's BNO055 over the I2C bridge: chip id, mode, units, and a few blocks.
    Writes nothing to the device (the shared twin is used by other repos)."""
    _need_satsim()
    from satsim.devices.i2c import I2CBridgeClient

    host, port = endpoint("bno055_i2c", endpoints_path)
    bus = I2CBridgeClient(host, port, timeout=timeout_s)
    chip = bus.read_byte_data(0x28, REG["CHIP_ID"])
    mode = bus.read_byte_data(0x28, REG["OPR_MODE"]) & 0x0F
    units = bus.read_byte_data(0x28, REG["UNIT_SEL"])
    blocks = [decode_block(read_block(bus, 0x28)) for _ in range(int(n_samples))]
    return {"host": host, "port": port, "chip_id": chip, "mode": mode, "unit_sel": units,
            "fusion_mode": mode in FUSION_MODES, "units_ok": units == UNIT_SEL_EXPECTED,
            "quat_norm": [float(np.linalg.norm(b["qua"])) for b in blocks],
            "grav_norm": [float(np.linalg.norm(b["grv"])) for b in blocks],
            "acc_norm": [float(np.linalg.norm(b["acc"])) for b in blocks]}
