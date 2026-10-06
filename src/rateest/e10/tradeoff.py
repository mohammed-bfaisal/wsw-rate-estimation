"""The central E10 deliverable (task 10.5): the lag-versus-noise trade-off of the angle-only Kalman rate filter.

Sweep the process-noise PSD q over >= 12 log-spaced values with R fixed (from the static segment), and for each q
measure the hover noise (std of the estimate on the static segment, deg/s), the lag (cross-correlation delay
against the reference, ms) and the RMSE on the slow and the fast rotation. Mark the NIS-consistent tuning (mean
normalised innovation squared closest to 1), the backward-difference point and the best-RMSE q for slow and for
fast rotation. The headline sentence is GENERATED from those numbers (``headline``), never typed by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..filters.kf_rate import kf_rate_batch, r_from_static
from . import evaluate as E
from .pipeline import estimator_view, measure_angles

DEFAULT_Q_GRID = tuple(float(x) for x in np.logspace(-3, 4, 15))     # 15 values, 1e-3 .. 1e4 rad^2/s^3
SETTLE_S = 2.0          # filter start-up excluded from the static-noise window


@dataclass
class TradeoffResult:
    rows: list[dict[str, Any]]                     # one per estimator (q None) and per KF q
    q_grid: list[float]
    r: list[float]
    nis: list[dict[str, Any]]                      # per q: mean NIS over the three axes and its 95 % band
    marks: dict[str, Any] = field(default_factory=dict)
    headline: str = ""
    source: str = "SYNTHETIC"
    provenance: dict[str, Any] = field(default_factory=dict)

    def kf_rows(self) -> list[dict[str, Any]]:
        return [r for r in self.rows if r["estimator"] == "kf"]

    def row(self, name: str) -> dict[str, Any]:
        return next(r for r in self.rows if r["estimator"] == name)


def static_window(t, labels, settle_s: float = SETTLE_S) -> np.ndarray:
    """The first hover run, minus its first ``settle_s`` seconds (filter start-up)."""
    tt = np.asarray(t, float)
    lab = np.asarray(labels, dtype=object)
    m = np.zeros(len(tt), bool)
    idx = np.flatnonzero(lab == "hover")
    if len(idx) == 0:
        return m
    end = idx[0]
    while end + 1 < len(lab) and lab[end + 1] == "hover":
        end += 1
    m[idx[0]:end + 1] = True
    return m & (tt >= tt[idx[0]] + settle_s)


def _nis_all_axes(t, z, q, r, mask) -> dict[str, Any]:
    from scipy.stats import chi2

    res = kf_rate_batch(t, z, q, r)
    nis = np.asarray(res.nis, float)                   # (N, 3)
    mk = np.asarray(mask, bool)
    per_axis = [float(np.nanmean(nis[mk, j])) for j in range(3)]
    m = np.all(np.isfinite(nis), axis=1) & np.asarray(mask, bool)
    n = int(m.sum())
    mean = float(nis[m].mean()) if n else float("nan")
    dof = 3 * n
    return {"q": float(q), "mean_nis": mean, "per_axis": per_axis, "n": n,
            "lo95": float(chi2.ppf(0.025, dof) / dof) if n else float("nan"),
            "hi95": float(chi2.ppf(0.975, dof) / dof) if n else float("nan")}


def sweep(t, angles, ref_body_dps, labels, q_grid=DEFAULT_Q_GRID, r=None, sg_window: int = 11,
          source: str = "SYNTHETIC", provenance: dict[str, Any] | None = None) -> TradeoffResult:
    """Run the sweep. ``angles`` from the accel/mag only; ``ref_body_dps`` (gyro or truth) used for scoring only."""
    t = np.asarray(t, float)
    z = np.asarray(angles, float)
    lab = np.asarray(labels, dtype=object)
    q_grid = [float(q) for q in q_grid]
    if len(q_grid) < 12:
        raise ValueError("the trade-off sweep needs at least 12 q values")
    static = static_window(t, lab)
    if r is None:
        rmask = static if static.sum() >= 20 else (lab == "hover")
        r = [r_from_static(z[:, j], rmask) for j in range(3)]
    r = [float(x) for x in np.broadcast_to(np.asarray(r, float), (3,))]
    rows = E.evaluate(t, z, ref_body_dps, lab, q_grid, r, sg_window, noise_mask=static)
    usable = lab != "translating"
    nis = [_nis_all_axes(t, z, q, r, usable & (t >= t[0] + SETTLE_S)) for q in q_grid]
    res = TradeoffResult(rows, q_grid, r, nis, source=source, provenance=dict(provenance or {}))
    res.marks = marks(res)
    res.headline = headline(res)
    return res


def sweep_log(log, ref_body_dps, labels, q_grid=DEFAULT_Q_GRID, angle_method: str = "accel_mag",
              sg_window: int = 11) -> TradeoffResult:
    """Sweep straight from an ImuLog: the estimator side goes through the gyro-free ``estimator_view``."""
    view = estimator_view(log)
    ang = measure_angles(view, angle_method).as_array()
    return sweep(view.t, ang, ref_body_dps, labels, q_grid, sg_window=sg_window, source=view.source,
                 provenance=dict(view.meta.get("provenance") or {}, angle_method=angle_method))


def pareto_front(points: list[tuple[float, float]]) -> list[int]:
    """Indices of non-dominated (noise, lag) points (both to be minimised)."""
    keep = []
    for i, (n_i, l_i) in enumerate(points):
        if not np.isfinite(n_i) or not np.isfinite(l_i):
            continue
        dominated = any((n_j <= n_i and l_j <= l_i) and (n_j < n_i or l_j < l_i)
                        for j, (n_j, l_j) in enumerate(points) if j != i and np.isfinite(n_j) and np.isfinite(l_j))
        if not dominated:
            keep.append(i)
    return keep


def marks(res: TradeoffResult) -> dict[str, Any]:
    kf = res.kf_rows()
    noise = [r["noise_std_hover"] for r in kf]
    lag = [r["lag_xcorr"]["lag_s"] * 1000 for r in kf]
    i_nis = int(np.nanargmin([abs(np.log(max(x["mean_nis"], 1e-12))) for x in res.nis]))
    n_nis = res.nis[i_nis]
    slow = [r["segments"]["slow"]["rmse"] for r in kf]
    fast = [r["segments"]["fast"]["rmse"] for r in kf]
    i_slow = int(np.nanargmin(slow)) if np.isfinite(slow).any() else None
    i_fast = int(np.nanargmin(fast)) if np.isfinite(fast).any() else None
    bd = res.row("backward_diff")
    return {
        "nis_consistent": {"index": i_nis, "q": res.q_grid[i_nis], "mean_nis": n_nis["mean_nis"],
                           "in_band": bool(n_nis["lo95"] <= n_nis["mean_nis"] <= n_nis["hi95"]),
                           "noise_dps": noise[i_nis], "lag_ms": lag[i_nis]},
        "best_slow": None if i_slow is None else {"index": i_slow, "q": res.q_grid[i_slow], "rmse_dps": slow[i_slow],
                                                  "noise_dps": noise[i_slow], "lag_ms": lag[i_slow]},
        "best_fast": None if i_fast is None else {"index": i_fast, "q": res.q_grid[i_fast], "rmse_dps": fast[i_fast],
                                                  "noise_dps": noise[i_fast], "lag_ms": lag[i_fast]},
        "backward_diff": {"noise_dps": bd["noise_std_hover"], "lag_ms": bd["lag_xcorr"]["lag_s"] * 1000,
                          "rmse_slow_dps": bd["segments"]["slow"]["rmse"], "rmse_fast_dps": bd["segments"]["fast"]["rmse"]},
        "pareto": pareto_front(list(zip(noise, lag))),
    }


def _fmt(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}" if abs(x) >= 0.1 or x == 0 else f"{x:.2g}"


def headline(res: TradeoffResult) -> str:
    """One sentence generated from the sweep numbers.

    X = the lag of the best-RMSE setting for FAST rotation (good tracking), Y = the hover noise of the best-RMSE
    setting for SLOW rotation (clean signal). If no swept q has lag < X and noise < Y at the same time, the
    sentence states the trade-off; otherwise it says that a setting meets both, and which.
    """
    mk = res.marks
    if not mk.get("best_fast") or not mk.get("best_slow"):
        return "Trade-off not evaluated: the data has no slow or no fast rotation segment."
    X, Y = mk["best_fast"]["lag_ms"], mk["best_slow"]["noise_dps"]
    kf = res.kf_rows()
    both = [i for i, r in enumerate(kf) if r["lag_xcorr"]["lag_s"] * 1000 < X and r["noise_std_hover"] < Y]
    bd = mk["backward_diff"]
    label = {"SYNTHETIC": "SIMULATED", "TWIN": "TWIN", "REPLAY": "REPLAY", "REAL": "REAL"}.get(res.source, res.source)
    if both:
        q = res.q_grid[both[0]]
        return (f"[{label}] q = {q:.3g} gives lag under {_fmt(X)} ms and hover noise under {_fmt(Y, 2)} deg/s "
                f"simultaneously, so on this data the angle-only filter does not show the expected trade-off.")
    return (f"[{label}] No q in {len(kf)} log-spaced values from {res.q_grid[0]:.3g} to {res.q_grid[-1]:.3g} "
            f"gives lag under {_fmt(X)} ms and hover noise under {_fmt(Y, 2)} deg/s simultaneously: the setting "
            f"that tracks the fast rotation best (q = {mk['best_fast']['q']:.3g}) has {_fmt(mk['best_fast']['noise_dps'], 2)} "
            f"deg/s of hover noise, the one that is best on the slow rotation (q = {mk['best_slow']['q']:.3g}) lags "
            f"{_fmt(mk['best_slow']['lag_ms'])} ms, and the backward difference has {_fmt(bd['noise_dps'], 2)} deg/s "
            f"of noise at {_fmt(bd['lag_ms'])} ms lag.")


# ------------------------------------------------------------------ outputs
def table_markdown(res: TradeoffResult) -> str:
    mk = res.marks
    lines = [f"Source: {res.source} ({'SIMULATED' if res.source in ('SYNTHETIC', 'TWIN') else res.source}); "
             f"R per axis (deg^2): " + ", ".join(f"{np.degrees(np.sqrt(x)):.3f}^2" for x in res.r), "",
             "| estimator | q (rad^2/s^3) | causal | hover noise (deg/s) | lag xcorr (ms) | lag phase (ms) | "
             "RMSE slow (deg/s) | RMSE fast (deg/s) | mean NIS | marks |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    kf_i = 0
    for r in res.rows:
        tags = []
        nis = ""
        if r["estimator"] == "kf":
            if kf_i == mk["nis_consistent"]["index"]:
                tags.append("NIS-consistent")
            if mk["best_slow"] and kf_i == mk["best_slow"]["index"]:
                tags.append("best slow")
            if mk["best_fast"] and kf_i == mk["best_fast"]["index"]:
                tags.append("best fast")
            if kf_i in mk["pareto"]:
                tags.append("Pareto")
            nis = f"{res.nis[kf_i]['mean_nis']:.3g}"
            kf_i += 1
        lp = r["lag_phase"]
        qs = "" if r["q"] is None else f"{r['q']:.3g}"
        lines.append(
            f"| {r['estimator']} | {qs} | {'yes' if r['causal'] else 'NO'} | "
            f"{r['noise_std_hover']:.3f} | {r['lag_xcorr']['lag_s'] * 1000:.1f} +- {r['lag_xcorr']['sigma_s'] * 1000:.1f} | "
            f"{lp['lag_s'] * 1000:.1f} +- {lp['sigma_s'] * 1000:.1f} @ {lp['freq_hz']:.2f} Hz | "
            f"{r['segments']['slow']['rmse']:.2f} | {r['segments']['fast']['rmse']:.2f} | {nis} | {', '.join(tags)} |")
    return "\n".join(lines)


def to_json(res: TradeoffResult) -> dict[str, Any]:
    return {"schema": "rateest-tradeoff-v1", "source": res.source, "label": "SIMULATED" if res.source in (
        "SYNTHETIC", "TWIN") else res.source, "provenance": res.provenance, "q_grid": res.q_grid, "r": res.r,
        "rows": res.rows, "nis": res.nis, "marks": res.marks, "headline": res.headline}


def plot(res: TradeoffResult, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kf = res.kf_rows()
    noise = np.array([r["noise_std_hover"] for r in kf])
    lag = np.array([r["lag_xcorr"]["lag_s"] * 1000 for r in kf])
    mk = res.marks
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(noise, lag, "-o", color="#1f5a99", ms=4, label="Kalman filter, q swept")
    for q, x, y in zip(res.q_grid, noise, lag):
        ax.annotate(f"{q:.2g}", (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7, color="#1f5a99")
    i = mk["nis_consistent"]["index"]
    ax.plot(noise[i], lag[i], "s", ms=11, mfc="none", mec="#2a8a3a", mew=2, label=f"NIS-consistent (q={res.q_grid[i]:.2g})")
    if mk["best_slow"]:
        j = mk["best_slow"]["index"]
        ax.plot(noise[j], lag[j], "o", ms=13, mfc="none", mec="#c07a00", mew=2, label=f"best RMSE slow (q={res.q_grid[j]:.2g})")
    if mk["best_fast"]:
        j = mk["best_fast"]["index"]
        ax.plot(noise[j], lag[j], "D", ms=11, mfc="none", mec="#b02a2a", mew=2, label=f"best RMSE fast (q={res.q_grid[j]:.2g})")
    bd = mk["backward_diff"]
    ax.plot(bd["noise_dps"], bd["lag_ms"], "X", ms=11, color="black", label="backward difference")
    for name, mstyle, text in (("sg_causal", "^", "Savitzky-Golay cubic, causal"),
                               ("sg_libsprite", "v", "libSPRITE slope weights, causal")):
        r = res.row(name)
        ax.plot(r["noise_std_hover"], r["lag_xcorr"]["lag_s"] * 1000, mstyle, ms=8, color="#777777", label=text)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("hover noise: std of the rate estimate at rest (deg/s)")
    ax.set_ylabel("lag behind the reference rate (ms, cross-correlation)")
    lab = "SIMULATED" if res.source in ("SYNTHETIC", "TWIN") else res.source
    ax.set_title(f"E10 lag vs noise, angle-only rate ({res.source}, {lab})", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
