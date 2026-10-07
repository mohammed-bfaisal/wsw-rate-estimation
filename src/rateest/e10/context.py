"""Real-spacecraft context (task 10.8): why spacecraft carry a dedicated rate gyro.

Differentiating an angle measured with white noise sigma_theta by a backward difference gives a rate noise
sigma_w = sqrt(2) * sigma_theta / dt: the faster you sample (to cut lag), the noisier the rate, as 1/dt. A
Kalman/alpha-beta filter buys the noise back only by adding lag (task 10.5). A rate gyro measures w directly: its
noise is set by its own noise density (BNO055: 0.014 dps/sqrt(Hz), datasheet) times sqrt(bandwidth), and does
not grow when you sample faster for less lag. This module measures the amplification on SIMULATED static logs at
several sample rates and compares it with the theory.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..filters.baselines import backward_difference
from ..filters.kf_rate import kf_rate_batch, r_from_static
from .synthetic import Motion, e10_dataset
from .theory import backward_difference_noise_gain, rate_noise_std

GYRO_DENSITY_DPS_RTHZ = 0.014       # BNO055 datasheet (BST-BNO055-DS000, table 1-3) rate noise density
RATES_HZ = (12.5, 25.0, 50.0, 100.0, 200.0, 400.0)


def noise_amplification(rates_hz=RATES_HZ, seed: int = 31, duration_s: float = 20.0,
                        kf_q: float | None = None) -> list[dict[str, Any]]:
    """Per sample rate: measured angle noise (yaw from the magnetometer; roll from the accelerometer), measured and
    theoretical backward-difference rate noise, the KF's noise at fixed q (theory), and the gyro's noise."""
    rows = []
    for fs in rates_hz:
        log, _ = e10_dataset(seed=seed, rate_hz=fs, motions=[Motion("hover", duration_s)])
        from .pipeline import estimator_view, measure_angles

        ang = measure_angles(estimator_view(log), mag_offset=None)
        t = log.t
        dt = 1.0 / fs
        row: dict[str, Any] = {"rate_hz": fs, "dt_s": dt}
        for name in ("yaw", "roll"):
            z = ang.axis(name)
            sig = float(np.sqrt(r_from_static(z)))
            bd = backward_difference(t, z)
            row[f"{name}_angle_noise_deg"] = float(np.degrees(sig))
            row[f"{name}_bd_theory_dps"] = float(np.degrees(backward_difference_noise_gain(dt) * sig))
            row[f"{name}_bd_measured_dps"] = float(np.degrees(np.nanstd(bd)))
            if kf_q is not None:
                row[f"{name}_kf_theory_dps"] = float(np.degrees(rate_noise_std(kf_q, sig ** 2, dt)))
                row[f"{name}_kf_measured_dps"] = float(np.degrees(np.std(kf_rate_batch(t, z, kf_q, sig ** 2).omega[int(2 * fs):])))
        row["noise_gain_theory"] = backward_difference_noise_gain(dt)
        row["gyro_noise_dps"] = GYRO_DENSITY_DPS_RTHZ * np.sqrt(fs / 2.0)
        rows.append(row)
    return rows


def plot_context(rows: list[dict[str, Any]], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fs = np.array([r["rate_hz"] for r in rows])
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    for name, col in (("yaw", "#b02a2a"), ("roll", "#1f5a99")):
        src = "magnetometer" if name == "yaw" else "accelerometer"
        ax.plot(fs, [r[f"{name}_bd_theory_dps"] for r in rows], "-", color=col,
                label=f"{name} ({src}) backward difference: theory sqrt(2) sigma/dt")
        ax.plot(fs, [r[f"{name}_bd_measured_dps"] for r in rows], "o", color=col, label=f"{name}: measured (SIMULATED)")
        if f"{name}_kf_theory_dps" in rows[0]:
            ax.plot(fs, [r[f"{name}_kf_theory_dps"] for r in rows], "--", color=col, alpha=0.7,
                    label=f"{name}: Kalman filter, fixed q (theory)")
    ax.plot(fs, [r["gyro_noise_dps"] for r in rows], "-", color="black", lw=2,
            label="rate gyro (BNO055 0.014 dps/sqrt(Hz), Nyquist bandwidth)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("sample rate (Hz)  ->  less lag")
    ax.set_ylabel("rate noise std at rest (deg/s)")
    ax.set_title("Differentiating an angle amplifies its noise as 1/dt; a gyro does not (SIMULATED)", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xticks(list(fs))
    ax.set_xticklabels([f"{x:g}" for x in fs])
    ax.minorticks_off()
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def paragraph(rows: list[dict[str, Any]], dt_ref: float = 0.01) -> str:
    """The report paragraph, with numbers generated from ``rows``."""
    r = min(rows, key=lambda x: abs(x["dt_s"] - dt_ref))
    lo, hi = rows[0], rows[-1]
    return (
        "Why real spacecraft carry a rate gyro: a rate obtained by differentiating an attitude angle inherits the "
        f"angle noise multiplied by sqrt(2)/dt (SIMULATED data, per-sample angle noise held fixed across sample rates; "
        f"for a real sensor whose noise density is fixed the per-sample noise itself grows with bandwidth, so the "
        f"growth is steeper). At our dt = {r['dt_s'] * 1000:.0f} ms that gain is "
        f"{r['noise_gain_theory']:.0f} per second, so the magnetometer yaw noise of {r['yaw_angle_noise_deg']:.2f} deg "
        f"becomes {r['yaw_bd_theory_dps']:.0f} deg/s of rate noise (measured {r['yaw_bd_measured_dps']:.0f} deg/s on "
        f"SIMULATED static data) and the accelerometer tilt noise of {r['roll_angle_noise_deg']:.3f} deg becomes "
        f"{r['roll_bd_theory_dps']:.1f} deg/s (measured {r['roll_bd_measured_dps']:.1f}). Sampling faster to reduce lag "
        f"makes it worse: from {lo['rate_hz']:g} Hz to {hi['rate_hz']:g} Hz the yaw-rate noise grows from "
        f"{lo['yaw_bd_measured_dps']:.0f} to {hi['yaw_bd_measured_dps']:.0f} deg/s, while a BNO055-class gyro stays at "
        f"{lo['gyro_noise_dps']:.2f}-{hi['gyro_noise_dps']:.2f} deg/s over the same range. Filtering (the Kalman filter "
        "of this experiment) can only trade that noise for lag, which is the trade-off measured above; a gyro removes "
        "the trade-off because it measures the rate itself. This is why attitude-control systems from CubeSats to "
        "large observatories carry rate gyros and use vector sensors (sun sensors, magnetometers, star trackers) to "
        "correct the gyro's slow drift rather than to supply the rate.")
