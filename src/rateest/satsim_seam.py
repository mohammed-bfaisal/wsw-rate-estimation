"""Hook for satsim's all-repos integration check (``satsim scenario run scenarios/all_repos.yaml``):
``rateest.satsim_seam.probe(twin) -> {"ok": bool, "detail": str}``. satsim imports it only when present.

What it runs (this repo's real code, nothing mocked):

1. Against the twin it is given, READ-ONLY: ``satsim_client.kit.connect("imu", twin=twin).open()`` (open only
   reads the chip id and revision; no mode or unit writes, the twin is not advanced), then one register-block read
   through the HAL's own bus, decoded by ``rateest._core.data.satsim_loader.decode_block``; the accel/mag angle of
   that block is computed with our own E10 angle code (a free-falling LEO twin has no gravity in the accelerometer,
   which is reported, not failed: the accelerometer tilt is then undefined).
2. A private in-process run of the e10 scenario shortened to its first 31 s (hover, slow and fast yaw rotation;
   BNO055 in M4G mode, event clock) through ``rateest.e10.run.analyse`` with a 12-value q sweep: it must produce the
   lag-versus-noise trade-off ("No q ...") and a finite NIS-consistent tuning.
"""

from __future__ import annotations

from typing import Any

import numpy as np

PROBE_DURATION_S = 31.0


def _given_twin(twin) -> str:
    from satsim_client import kit

    from ._core.data.satsim_loader import CHIP_ID, decode_block, read_block
    from .e10.angles import accel_mag_angles

    dev = kit.connect("imu", twin=twin)
    dev.open()
    try:
        d = decode_block(read_block(dev.bus, dev.addr))
    finally:
        dev.close()
    qn = float(np.linalg.norm(d["qua"]))
    an = float(np.linalg.norm(d["acc"]))
    mn = float(np.linalg.norm(d["mag"]))
    if not np.isfinite(mn) or mn <= 0:
        raise AssertionError(f"BNO055 at 0x{dev.addr:02x}: no magnetometer field (|m| = {mn})")
    if an > 5.0:
        a = accel_mag_angles([0.0], d["acc"][None, :], d["mag"][None, :])
        tail = (f"accel/mag angles roll {np.degrees(a.roll[0]):.1f}, pitch {np.degrees(a.pitch[0]):.1f}, "
                f"yaw {np.degrees(a.yaw[0]):.1f} deg")
    else:
        tail = f"|accel| {an:.2f} m/s^2 (free fall: tilt undefined, no angle check on this twin)"
    return f"given twin: chip 0x{CHIP_ID:02X} at 0x{dev.addr:02x}, |q| {qn:.4f}, |m| {mn:.1f} uT, {tail}"


def _private_e10() -> str:
    from .e10 import run as RUN

    ds = RUN.load_satsim(duration_s=PROBE_DURATION_S)
    rr = RUN.analyse(ds, q_grid=tuple(float(x) for x in np.logspace(-3, 4, 12)))
    res = rr.tradeoff
    nis = res.marks["nis_consistent"]
    if not res.headline.startswith("[TWIN] No q"):
        raise AssertionError(f"e10 run: no trade-off reported: {res.headline[:160]}")
    if not np.isfinite(nis["mean_nis"]):
        raise AssertionError("e10 run: NIS not finite")
    bf = res.marks["best_fast"]
    return (f"e10 {PROBE_DURATION_S:g} s TWIN (M4G): trade-off shown; NIS-consistent q {nis['q']:.3g} "
            f"(mean NIS {nis['mean_nis']:.2f}), best fast q {bf['q']:.3g} at {bf['lag_ms']:.0f} ms lag / "
            f"{bf['noise_dps']:.2f} deg/s noise")


def probe(twin) -> dict[str, Any]:
    try:
        a = _given_twin(twin)
        b = _private_e10()
    except Exception as e:  # noqa: BLE001 - the hook reports, satsim decides the row
        return {"ok": False, "detail": f"{type(e).__name__}: {e}"[:300]}
    return {"ok": True, "detail": f"{a}; {b}"}
