"""Twin tuning for E10 (task 10.11; PLAN_00 Appendix T5 and T8). Everything here is TWIN data from PRIVATE
in-process satsim twins (event clock); the shared twin is never touched.

* :func:`sensitivity`: the e10 scenario on every satsim profile (nominal x1, quiet x0.5, harsh x2, worst x4 of every
  noise-like knob) and several seeds; per run the RMSE, hover noise, lag and NIS of the Kalman filter for every q,
  then the median / worst case / spread per profile. The process noise q is CHOSEN BY THE WORST CASE (the q that
  minimises the largest RMSE over all runs), never by the nominal twin alone; the profile-mismatch result tunes q
  on nominal and evaluates on worst.
* :func:`one_knob`: one satsim knob at a time (x4) to say which twin parameters the result depends on. The gyro
  knobs must change nothing: the estimator never sees the gyro and the reference is the truth sidecar.
* :func:`fault_rehearsal`: the E10 faults of satsim docs/FAULTS_BY_EXPERIMENT.md injected one at a time.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ..filters.kf_rate import kf_rate_batch
from . import evaluate as E
from . import run as RUN
from .pipeline import estimator_view, measure_angles

PROFILES = ("quiet", "nominal", "harsh", "worst")
SEEDS = (101, 102, 103)
Q_GRID = tuple(float(x) for x in np.logspace(-3, 4, 15))
#: E10 faults (satsim docs/FAULTS_BY_EXPERIMENT.md, row E10), injected during the fast rotation (26-30 s) or,
#: for the magnetometer disturbance, during the slow rotation
E10_FAULTS: dict[str, dict[str, Any]] = {
    "imu_drop": {"kind": "imu_drop", "at": 26.5, "duration": 3.0, "params": {"prob": 0.5}},
    "imu_delay": {"kind": "imu_delay", "at": 26.5, "duration": 3.0, "params": {"samples": 5}},
    "imu_reorder": {"kind": "imu_reorder", "at": 26.5, "duration": 3.0},
    "bus_nack": {"kind": "bus_nack", "at": 26.5, "duration": 1.0, "params": {"prob": 0.5}},
    "imu_mag_disturbance": {"kind": "imu_mag_disturbance", "at": 12.0, "duration": 4.0,
                            "params": {"ut": [30.0, -10.0, 15.0]}},
    "imu_accel_spike": {"kind": "imu_accel_spike", "at": 27.0, "duration": 0.3, "params": {"accel_mps2": [0, 0, 30]}},
}


def score_q_grid(ds: RUN.Dataset, q_grid=Q_GRID) -> dict[str, Any]:
    """KF scores for every q, plus the backward difference (one KF run per q gives both scores and NIS)."""
    from ..filters.kf_rate import r_from_static
    from .tradeoff import SETTLE_S, static_window

    log, ref, lab, info = RUN.clean_log(ds.log, ds.ref_body_dps, ds.labels)
    assert ref is not None and lab is not None
    view = estimator_view(log)
    t = view.t
    ang = measure_angles(view).as_array()
    static = static_window(t, lab)
    r = [max(r_from_static(ang[:, j], static), RUN.R_FLOOR_RAD2) for j in range(3)]
    usable = (lab != "translating") & (t >= t[0] + SETTLE_S)
    rows = []
    for q in q_grid:
        res = kf_rate_batch(t, ang, q, r)
        sc = E.score_estimator(t, E.to_body_dps(ang, res.omega), ref, lab, static)
        nis = np.asarray(res.nis, float)[usable]
        rows.append({"q": float(q), "rmse_all": sc["rmse_all"], "rmse_slow": sc["segments"]["slow"]["rmse"],
                     "rmse_fast": sc["segments"]["fast"]["rmse"], "noise": sc["noise_std_hover"],
                     "lag_ms": sc["lag_xcorr"]["lag_s"] * 1000, "mean_nis": float(np.nanmean(nis))})
    from ..filters.baselines import backward_difference

    bd = E.score_estimator(t, E.to_body_dps(ang, backward_difference(t, ang)), ref, lab, static)
    return {"rows": rows, "r_deg": [float(np.degrees(np.sqrt(x))) for x in r], "cleaning": info,
            "backward_diff": {"rmse_all": bd["rmse_all"], "noise": bd["noise_std_hover"],
                              "lag_ms": bd["lag_xcorr"]["lag_s"] * 1000}}


def _run(profile: str | Path, seed: int, duration_s: float | None, q_grid, faults=None) -> dict[str, Any]:
    ds = RUN.load_satsim(profile=str(profile), seed=seed, duration_s=duration_s, faults=faults)
    out = score_q_grid(ds, q_grid)
    out.update({"profile": Path(str(profile)).name, "seed": seed, "provenance": ds.provenance})
    return out


def _agg(values: list[float]) -> dict[str, float]:
    v = np.asarray(values, float)
    return {"median": float(np.nanmedian(v)), "worst": float(np.nanmax(v)), "spread": float(np.nanmax(v) - np.nanmin(v))}


def choose_q(runs: list[dict[str, Any]], q_grid, rule: str = "worst") -> float:
    """q minimising the worst-case (or median) overall RMSE across ``runs``."""
    m = np.array([[r["rows"][i]["rmse_all"] for i in range(len(q_grid))] for r in runs])
    stat = np.nanmax(m, axis=0) if rule == "worst" else np.nanmedian(m, axis=0)
    return float(q_grid[int(np.nanargmin(stat))])


def sensitivity(profiles=PROFILES, seeds=SEEDS, duration_s: float | None = None, q_grid=Q_GRID) -> dict[str, Any]:
    runs = [_run(p, s, duration_s, q_grid) for p in profiles for s in seeds]
    q_list = list(q_grid)
    q_worst = choose_q(runs, q_list, "worst")
    q_median = choose_q(runs, q_list, "median")
    nominal = [r for r in runs if r["profile"] == "nominal"] or runs[:1]
    q_nom = choose_q(nominal, q_list, "median")
    i_w, i_n = q_list.index(q_worst), q_list.index(q_nom)
    per_profile = {}
    for p in profiles:
        rr = [r for r in runs if r["profile"] == p]
        per_profile[p] = {
            "rmse_at_q_worst": _agg([r["rows"][i_w]["rmse_all"] for r in rr]),
            "noise_at_q_worst": _agg([r["rows"][i_w]["noise"] for r in rr]),
            "lag_ms_at_q_worst": _agg([r["rows"][i_w]["lag_ms"] for r in rr]),
            "best_q": _agg([q_list[int(np.nanargmin([x["rmse_all"] for x in r["rows"]]))] for r in rr]),
            "r_yaw_deg": _agg([r["r_deg"][2] for r in rr]),
            "r_roll_deg": _agg([r["r_deg"][0] for r in rr]),
            "backward_diff_noise": _agg([r["backward_diff"]["noise"] for r in rr]),
        }
    worst_name = profiles[-1]
    wr = [r for r in runs if r["profile"] == worst_name]
    mism_nom = float(np.nanmedian([r["rows"][i_n]["rmse_all"] for r in wr]))
    mism_rob = float(np.nanmedian([r["rows"][i_w]["rmse_all"] for r in wr]))
    return {"schema": "rateest-twin-sensitivity-v1", "source": "TWIN", "sentence": RUN.SOURCE_SENTENCE["TWIN"],
            "profiles": list(profiles), "seeds": list(seeds), "q_grid": q_list, "duration_s": duration_s,
            "q_worst_case": q_worst, "q_median": q_median, "q_tuned_on_nominal": q_nom,
            "profile_mismatch": {"tuned_on": "nominal", "evaluated_on": worst_name,
                                 "rmse_with_nominal_q": mism_nom, "rmse_with_worst_case_q": mism_rob,
                                 "degradation_pct": 100.0 * (mism_nom - mism_rob) / mism_rob if mism_rob else float("nan")},
            "per_profile": per_profile, "runs": runs}


def one_knob(knobs=("gyro_noise", "gyro_bias", "accel_noise", "mag_noise", "mag_hard_iron"), scale: float = 4.0,
             seed: int = 101, q: float = 1.0, duration_s: float | None = None) -> list[dict[str, Any]]:
    """Each knob x``scale`` alone (profile folders written to a temporary directory, not into satsim)."""
    from satsim import profiles as SP

    out = []
    with tempfile.TemporaryDirectory(prefix="rateest_knob_") as tmp:
        base = _run("nominal", seed, duration_s, (q,))
        for knob in knobs:
            SP.make(f"knob_{knob}", scales={knob: scale}, out_dir=Path(tmp))
            r = _run(Path(tmp) / f"knob_{knob}", seed, duration_s, (q,))
            b0, b1 = base["rows"][0], r["rows"][0]
            out.append({"knob": knob, "scale": scale, "q": q,
                        "rmse_nominal": b0["rmse_all"], "rmse_knob": b1["rmse_all"],
                        "noise_nominal": b0["noise"], "noise_knob": b1["noise"],
                        "r_deg_nominal": base["r_deg"], "r_deg_knob": r["r_deg"],
                        "rmse_change_pct": 100.0 * (b1["rmse_all"] - b0["rmse_all"]) / b0["rmse_all"]})
    return out


def fault_rehearsal(kinds=tuple(E10_FAULTS), seed: int = 101, q: float = 1.0) -> list[dict[str, Any]]:
    """Each E10 fault alone: no crash, the quality flags that detect it, and the RMSE change vs the clean run."""
    from .quality import quality_flags

    clean = RUN.load_satsim(seed=seed)
    c_sc = score_q_grid(clean, (q,))["rows"][0]
    rows = []
    for k in kinds:
        spec = dict(E10_FAULTS[k])
        row: dict[str, Any] = {"fault": k, "spec": spec}
        try:
            ds = RUN.load_satsim(seed=seed, faults=[spec])
            flags = quality_flags(ds.log)
            sc = score_q_grid(ds, (q,))
            r0 = sc["rows"][0]
            row.update({"crashed": False, "n_samples": len(ds.labels), "flags": flags,
                        "rmse_clean": c_sc["rmse_all"], "rmse_fault": r0["rmse_all"],
                        "rmse_fast_clean": c_sc["rmse_fast"], "rmse_fast_fault": r0["rmse_fast"],
                        "finite_estimate": bool(np.isfinite(r0["rmse_all"]))})
        except Exception as e:  # noqa: BLE001 - a crash is the result being rehearsed; it is reported, not hidden
            row.update({"crashed": True, "error": f"{type(e).__name__}: {e}"})
        rows.append(row)
    return rows


# ------------------------------------------------------------------ text outputs
def sensitivity_markdown(res: dict[str, Any]) -> str:
    lines = ["# E10 twin sensitivity (TWIN)", "", f"**{res['sentence']}**", "",
             f"Scenario e10_slow_fast_rotation_magcal, profiles {', '.join(res['profiles'])}, seeds "
             f"{', '.join(map(str, res['seeds']))}; Kalman q swept over {len(res['q_grid'])} values. q chosen by the "
             f"WORST case over all runs: **q = {res['q_worst_case']:.3g}** (median rule: {res['q_median']:.3g}; "
             f"tuned on nominal alone: {res['q_tuned_on_nominal']:.3g}).", "",
             "| profile | overall RMSE at q_worst (median / worst / spread, deg/s) | hover noise (deg/s) | lag (ms) | "
             "best q per run (median) | yaw angle noise (deg) | roll angle noise (deg) | backward-diff noise (deg/s) |",
             "|---|---|---|---|---|---|---|---|"]
    for p, a in res["per_profile"].items():
        r = a["rmse_at_q_worst"]
        lines.append(f"| {p} | {r['median']:.2f} / {r['worst']:.2f} / {r['spread']:.2f} | "
                     f"{a['noise_at_q_worst']['median']:.2f} | {a['lag_ms_at_q_worst']['median']:.0f} | "
                     f"{a['best_q']['median']:.3g} | {a['r_yaw_deg']['median']:.3f} | {a['r_roll_deg']['median']:.3f} | "
                     f"{a['backward_diff_noise']['median']:.1f} |")
    m = res["profile_mismatch"]
    lines += ["", f"Profile mismatch: q tuned on {m['tuned_on']} ({res['q_tuned_on_nominal']:.3g}) and evaluated on "
              f"{m['evaluated_on']} gives RMSE {m['rmse_with_nominal_q']:.2f} deg/s against {m['rmse_with_worst_case_q']:.2f} "
              f"with the worst-case q: {m['degradation_pct']:+.1f} %."]
    return "\n".join(lines) + "\n"


def faults_markdown(rows: list[dict[str, Any]]) -> str:
    from .quality import describe

    lines = ["# E10 fault rehearsal (TWIN)", "", f"**{RUN.SOURCE_SENTENCE['TWIN']}**", "",
             "Scenario e10_slow_fast_rotation_magcal (seed 101), one satsim fault at a time (satsim docs/FAULTS_BY_EXPERIMENT.md "
             "row E10); Kalman q = 1 rad^2/s^3; RMSE of the body-rate vector against the truth sidecar over the "
             "slow and fast segments.", "",
             "| fault | when | crashed | detected by (quality flags) | RMSE clean -> fault (deg/s) | fast RMSE clean -> fault |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        s = r["spec"]
        when = f"{s['at']:g}-{s['at'] + s['duration']:g} s"
        if r.get("crashed"):
            lines.append(f"| {r['fault']} | {when} | YES: {r['error']} | | | |")
            continue
        lines.append(f"| {r['fault']} | {when} | no | {describe(r['flags'])} | {r['rmse_clean']:.2f} -> "
                     f"{r['rmse_fault']:.2f} | {r['rmse_fast_clean']:.2f} -> {r['rmse_fast_fault']:.2f} |")
    return "\n".join(lines) + "\n"


def plot_sensitivity(res: dict[str, Any], path) -> None:
    """Robustness plot: overall RMSE against q for each profile (median over seeds, band = min..max), the
    worst-case q marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = np.asarray(res["q_grid"], float)
    colours = {"quiet": "#2a8a3a", "nominal": "#1f5a99", "harsh": "#c07a00", "worst": "#b02a2a"}
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for p in res["profiles"]:
        m = np.array([[row["rmse_all"] for row in r["rows"]] for r in res["runs"] if r["profile"] == p])
        c = colours.get(p, "#555555")
        ax.plot(q, np.nanmedian(m, axis=0), "-o", ms=3, color=c, label=f"{p} (median of {len(m)} seeds)")
        ax.fill_between(q, np.nanmin(m, axis=0), np.nanmax(m, axis=0), color=c, alpha=0.15, lw=0)
    ax.axvline(res["q_worst_case"], color="black", ls="--", lw=1, label=f"q by worst case = {res['q_worst_case']:.3g}")
    ax.set_xscale("log")
    ax.set_xlabel("Kalman process noise q (rad^2/s^3)")
    ax.set_ylabel("overall rate RMSE vs truth (deg/s)")
    ax.set_title("E10 twin sensitivity across satsim profiles (TWIN)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
