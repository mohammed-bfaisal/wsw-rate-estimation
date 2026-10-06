"""End-to-end E10 run (task 10.9): load a dataset from one source, clean it, run the lag-versus-noise sweep and
write the evidence plus a two-page report.

Sources (``rateest run --source ...``):

* ``synthetic``       the SIMULATED E10 protocol (:mod:`rateest.e10.synthetic`); reference = the analytic truth rate;
* ``satsim``          a private in-process satsim twin running ``scenarios/e10_slow_fast_rotation_magcal.yaml``
                      (BNO055 in M4G mode: the gyro registers read zero; it boots with its magnetometer calibration
                      complete, satsim rateest-02, so no hard-iron step appears mid-run); reference = the scenario's
                      truth sidecar body rate, labels = the scenario's motion PLAN (never the truth);
* ``csv:<path>``      a recorded log (CSV or JSONL, canonical columns; units sidecar honoured). Reference = the gyro
                      columns; if the gyro reads zero everywhere (an M4G recording) and ``<file>.truth.json``
                      (satsim-truth-v1) lies next to the file, the truth rate is used instead. Labels = the
                      ``segment`` column if it holds hover/slow/fast labels, else derived from the reference.

The estimator side is unchanged: it goes through the gyro-free :func:`rateest.e10.pipeline.estimator_view`; the
reference enters only after estimation, for scoring.

Edge cases handled here (each covered by tests/unit/test_run.py):

* non-increasing or duplicate timestamps: sorted, duplicates dropped (counted in ``cleaning``);
* missing samples (NaN accelerometer/magnetometer rows): kept; the Kalman filter predicts through them without an
  update and the baselines return NaN around them; scores ignore NaN;
* uneven dt: the filter rebuilds A and Q from every timestamp difference (task 10.2);
* angle wrap: yaw is unwrapped across +-180 deg (task 10.1);
* flat measurement (an angle that does not move at all, e.g. a stuck or saturated sensor): the static variance
  would be 0 and the filter would trust the measurement completely; R is floored at the variance of a uniform
  quantiser with the BNO055 Euler resolution, (1/16 deg)^2 / 12 (BST-BNO055-DS000 table 3-29, 16 LSB per degree).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .._core.data.schema import TWIN_SENTENCE, ImuLog
from ..filters.kf_rate import r_from_static
from . import tradeoff as TR
from .pipeline import estimator_view, measure_angles
from .segments import label_from_gyro, label_from_plan

#: R floor (rad^2): uniform quantisation of the BNO055 Euler output, 1/16 deg per LSB
R_FLOOR_RAD2 = float(np.radians(1.0 / 16.0) ** 2 / 12.0)
#: the satsim scenario for E10 (path relative to the satsim checkout)
E10_SCENARIO = "scenarios/e10_slow_fast_rotation_magcal.yaml"
SCORING_LABELS = ("hover", "slow", "fast", "translating")
SOURCE_SENTENCE = {
    "TWIN": TWIN_SENTENCE,
    "SYNTHETIC": "This result is from a pure-Python simulation; it has not been measured on hardware.",
    "REPLAY": "This result is a replay of a recorded dataset; its origin is given in the provenance line.",
    "REAL": "This result is from a real log.",
}


@dataclass
class Dataset:
    log: ImuLog
    ref_body_dps: np.ndarray            # (N, 3) reference body rate, deg/s (SCORING ONLY)
    labels: np.ndarray                  # (N,) hover / slow / fast / translating
    source: str                         # TWIN | REPLAY | REAL | SYNTHETIC
    reference: str                      # what the reference is ("gyro", "truth sidecar", "analytic truth")
    provenance: dict[str, Any] = field(default_factory=dict)
    cleaning: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ cleaning
def clean_log(log: ImuLog, ref=None, labels=None) -> tuple[ImuLog, np.ndarray | None, np.ndarray | None,
                                                            dict[str, Any]]:
    """Sort by time and drop samples whose timestamp is not finite or repeats an earlier one."""
    t = np.asarray(log.columns["t"], float)
    n0 = len(t)
    order = np.argsort(np.where(np.isfinite(t), t, np.inf), kind="stable")
    ts = t[order]
    keep = np.isfinite(ts)
    keep[1:] &= np.diff(ts) > 0
    idx = order[keep]
    cols = {k: np.asarray(v)[idx] for k, v in log.columns.items()}
    acc_ok = np.all(np.isfinite(np.stack([cols[c] for c in ("ax", "ay", "az", "mx", "my", "mz")], -1)), axis=1)
    dts = np.diff(cols["t"])
    info = {"n_in": n0, "n_out": int(len(idx)), "dropped_bad_time": int(n0 - len(idx)),
            "reordered": bool(np.any(np.diff(t[np.isfinite(t)]) < 0)), "missing_rows": int((~acc_ok).sum()),
            "dt_median_s": float(np.median(dts)) if len(dts) else float("nan"),
            "dt_max_s": float(np.max(dts)) if len(dts) else float("nan"),
            "dt_cv": float(np.std(dts) / np.mean(dts)) if len(dts) > 1 else 0.0}
    out = ImuLog(cols, dict(log.meta))
    return (out, None if ref is None else np.asarray(ref, float)[idx],
            None if labels is None else np.asarray(labels, dtype=object)[idx], info)


# ------------------------------------------------------------------ loaders
def load_synthetic(seed: int = 7, noise_scale: float = 1.0) -> Dataset:
    from .synthetic import e10_dataset

    log, truth = e10_dataset(seed=seed, noise_scale=noise_scale)
    return Dataset(log, truth["w_body_dps"], np.asarray(log.segment, dtype=object), "SYNTHETIC",
                   "analytic truth rate", dict(log.meta.get("provenance") or {}))


def truth_rate_dps(truth: dict[str, Any], t) -> np.ndarray:
    """Body rate (deg/s) from a satsim-truth-v1 sidecar, linearly interpolated to the times ``t``."""
    att = truth["attitude"]
    cols = list(att["columns"])
    rows = np.asarray(att["rows"], float)
    tt = rows[:, cols.index("t")]
    w = rows[:, [cols.index(c) for c in ("wx", "wy", "wz")]]
    return np.degrees(np.stack([np.interp(np.asarray(t, float), tt, w[:, j]) for j in range(3)], -1))


def plan_labels(t, scenario_doc: dict[str, Any]) -> np.ndarray:
    """Labels from the scenario's motion plan (its own rate_dps per segment), not from the truth."""
    segs, t0 = [], 0.0
    for s in (scenario_doc.get("motion") or {}).get("segments", []):
        d = float(s["duration"])
        segs.append({"kind": s["kind"], "t_start": t0, "t_end": t0 + d, "rate_dps": s.get("rate_dps")})
        t0 += d
    return label_from_plan(t, segs)


def satsim_root() -> Path:
    """The satsim checkout (the parent of the imported ``satsim`` package's ``src``)."""
    import satsim

    return Path(satsim.__file__).resolve().parents[2]


def load_satsim(scenario: str | Path | None = None, profile: str | None = None, seed: int | None = None,
                duration_s: float | None = None, faults: list[dict[str, Any]] | None = None) -> Dataset:
    """Private in-process twin run (event clock; the shared twin is not touched)."""
    import yaml

    from .._core.data.satsim_loader import record_scenario

    path = Path(scenario) if scenario else satsim_root() / E10_SCENARIO
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    log, truth = record_scenario(path, duration_s=duration_s, profile=profile, seed=seed, faults=faults)
    if truth is None or "attitude" not in truth:
        raise RuntimeError(f"{path.name}: the scenario produced no truth sidecar (needed for the reference rate)")
    ref = truth_rate_dps(truth, log.t)
    labels = plan_labels(log.t, doc)
    prov = dict(log.meta.get("provenance") or {})
    prov["chip_mode"] = str((doc.get("bno055") or {}).get("mode", "NDOF"))
    return Dataset(log, ref, labels, "TWIN", "satsim truth sidecar body rate (satsim-truth-v1)", prov)


def load_file(path: str | Path) -> Dataset:
    from .._core.data.loaders import load_any

    p = Path(path)
    log = load_any(p)
    src = str(log.meta.get("source", "REAL")).upper()
    gyro = np.stack([np.asarray(log.columns[c], float) for c in ("gx", "gy", "gz")], -1) \
        if all(c in log.columns for c in ("gx", "gy", "gz")) else None
    side = p.with_name(p.name + ".truth.json")
    reference = "gyro"
    if gyro is None or not np.any(np.nan_to_num(gyro) != 0):
        if not side.exists():
            raise ValueError(f"{p}: no usable gyro reference (absent or all zero) and no {side.name} truth sidecar")
        ref = truth_rate_dps(json.loads(side.read_text(encoding="utf-8")), log.columns["t"])
        reference = "truth sidecar body rate (satsim-truth-v1)"
    else:
        ref = gyro
    seg = log.columns.get("segment")
    if seg is not None and set(map(str, seg)) <= set(SCORING_LABELS) and len(set(map(str, seg)) - {"hover"}) > 0:
        labels = np.asarray(seg, dtype=object)
    elif log.meta.get("segments") and any("rate_dps" in s for s in log.meta["segments"]):
        labels = label_from_plan(log.columns["t"], log.meta["segments"])
    else:
        acc = np.stack([np.asarray(log.columns[c], float) for c in ("ax", "ay", "az")], -1)
        labels = label_from_gyro(log.columns["t"], ref, acc)
    prov = dict(log.meta.get("provenance") or {})
    prov.update({"file": p.as_posix(), "sha256": log.meta.get("sha256")})
    if src == "TWIN":       # a twin recording read back from a file is a REPLAY (Appendix T3)
        prov["recorded_source"] = "TWIN"
        src = "REPLAY"
    return Dataset(log, ref, labels, src, reference, prov)


def load_source(spec: str, **kw: Any) -> Dataset:
    """``synthetic`` | ``satsim`` | ``csv:<path>`` (also ``replay:<path>``, the same loader)."""
    if spec == "synthetic":
        return load_synthetic(seed=kw.get("seed", 7) if kw.get("seed") is not None else 7,
                              noise_scale=kw.get("noise_scale", 1.0))
    if spec == "satsim":
        return load_satsim(kw.get("scenario"), kw.get("profile"), kw.get("seed"))
    for pre in ("csv:", "replay:"):
        if spec.startswith(pre):
            return load_file(spec[len(pre):])
    raise ValueError(f"unknown source {spec!r}: use synthetic, satsim or csv:<path>")


# ------------------------------------------------------------------ analysis
@dataclass
class RunResult:
    dataset: Dataset
    tradeoff: TR.TradeoffResult
    angles: np.ndarray
    r: list[float]
    r_floored: list[bool]
    angle_method: str
    quality: dict[str, Any] = field(default_factory=dict)


def analyse(ds: Dataset, angle_method: str = "accel_mag", q_grid=TR.DEFAULT_Q_GRID) -> RunResult:
    from .quality import quality_flags

    qflags = quality_flags(ds.log)
    log, ref_c, lab_c, info = clean_log(ds.log, ds.ref_body_dps, ds.labels)
    assert ref_c is not None and lab_c is not None
    ref: np.ndarray = ref_c
    lab: np.ndarray = lab_c
    ds = Dataset(log, ref, lab, ds.source, ds.reference, ds.provenance, info)
    view = estimator_view(log)
    ang = measure_angles(view, angle_method).as_array()
    static = TR.static_window(view.t, lab)
    rmask = static if static.sum() >= 20 else np.asarray(lab == "hover", bool)
    if rmask.sum() < 5:
        rmask = np.ones(len(lab), bool)
    r_raw = []
    for j in range(3):
        try:
            r_raw.append(r_from_static(ang[:, j], rmask))
        except ValueError:
            r_raw.append(0.0)
    r = [max(float(x), R_FLOOR_RAD2) for x in r_raw]
    floored = [float(x) < R_FLOOR_RAD2 for x in r_raw]
    prov = dict(ds.provenance, angle_method=angle_method, reference=ds.reference)
    res = TR.sweep(view.t, ang, ref, lab, q_grid, r=r, source=ds.source, provenance=prov)
    return RunResult(ds, res, ang, r, floored, angle_method, qflags)


# ------------------------------------------------------------------ outputs
def plot_timeseries(rr: RunResult, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import evaluate as E

    t = rr.dataset.log.columns["t"]
    res = rr.tradeoff
    ref = rr.dataset.ref_body_dps
    dom = "xyz".index(res.rows[0]["dominant_axis"])
    mk = res.marks
    picks = [("backward_diff", None, "backward difference", "#999999")]
    for key, colour in (("best_fast", "#b02a2a"), ("best_slow", "#c07a00")):
        if mk.get(key):
            picks.append(("kf", mk[key]["q"], f"KF q={mk[key]['q']:.2g} ({key.replace('_', ' ')})", colour))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for name, q, text, colour in picks:
        w = E.estimator_suite(t, rr.angles, q if q is not None else 1.0, rr.r, names=(name,))[name]
        ax.plot(t, E.to_body_dps(rr.angles, w)[:, dom], lw=0.7, color=colour, label=text)
    ax.plot(t, ref[:, dom], lw=1.2, color="black", label=f"reference ({rr.dataset.reference.split(' (')[0]})")
    lab = rr.dataset.labels
    for s, colour in (("slow", "#c07a00"), ("fast", "#b02a2a")):
        m = lab == s
        if m.any():
            ax.fill_between(t, 0, 1, where=m, transform=ax.get_xaxis_transform(), color=colour, alpha=0.06, lw=0)
    lim = np.nanmax(np.abs(ref[:, dom])) if np.isfinite(ref[:, dom]).any() else 1.0
    ax.set_ylim(-1.6 * max(lim, 1.0), 1.6 * max(lim, 1.0))
    ax.set_xlabel("time (s)")
    ax.set_ylabel(f"body rate {'xyz'[dom]} (deg/s)")
    ax.set_title(f"E10 rate estimates vs reference ({rr.dataset.source})", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.5, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _compact_table(res: TR.TradeoffResult) -> str:
    """Report table: the baselines plus the marked KF settings (the full table is in tradeoff.md)."""
    mk = res.marks
    rows = []
    for name in ("backward_diff", "centred_diff", "sg_causal", "sg_libsprite"):
        r = res.row(name)
        rows.append((name, "", r))
    kf = res.kf_rows()
    seen = set()
    for key in ("nis_consistent", "best_slow", "best_fast"):
        m = mk.get(key)
        if m and m["index"] not in seen:
            seen.add(m["index"])
            tags = [t for k, t in (("nis_consistent", "NIS-consistent"), ("best_slow", "best slow"),
                                   ("best_fast", "best fast")) if mk.get(k) and mk[k]["index"] == m["index"]]
            rows.append((f"kf ({', '.join(tags)})", f"{res.q_grid[m['index']]:.3g}", kf[m["index"]]))
    out = ["| estimator | q | hover noise (deg/s) | lag (ms) | RMSE slow (deg/s) | RMSE fast (deg/s) |",
           "|---|---|---|---|---|---|"]
    for name, q, r in rows:
        out.append(f"| {name} | {q} | {r['noise_std_hover']:.3f} | {r['lag_xcorr']['lag_s'] * 1000:.1f} | "
                   f"{r['segments']['slow']['rmse']:.2f} | {r['segments']['fast']['rmse']:.2f} |")
    return "\n".join(out)


def report_markdown(rr: RunResult, context_paragraph: str | None = None) -> str:
    ds, res = rr.dataset, rr.tradeoff
    prov = ds.provenance
    plines = ", ".join(f"{k}={prov[k]}" for k in ("scenario", "seed", "profile", "satsim_commit", "chip_mode",
                                                   "generator", "noise_scale", "file", "sha256", "recorded_source")
                       if prov.get(k) is not None)
    c = ds.cleaning
    cnt = {s: int((ds.labels == s).sum()) for s in SCORING_LABELS}
    rdeg = ", ".join(f"{np.degrees(np.sqrt(x)):.3f}" + (" (floored)" if f else "") for x, f in zip(rr.r, rr.r_floored))
    mk = res.marks
    nis = mk["nis_consistent"]
    lines = [
        f"# Experiment 10: angular rate without a gyro ({ds.source})",
        "",
        f"**Source: {ds.source}.** {SOURCE_SENTENCE.get(ds.source, '')}",
        f"Provenance: {plines or 'none recorded'}.",
        "",
        "## Method",
        "Roll and pitch come from the accelerometer, yaw from the tilt-compensated magnetometer"
        + (" (here: the chip's accel/mag-only M4G quaternion)" if rr.angle_method == "quaternion" else "")
        + "; the angles are unwrapped and fed, one axis at a time, to a constant-velocity Kalman filter "
        "x = [theta, omega], A = [[1, dt], [0, 1]], H = [1, 0], dt from the timestamps, process noise "
        "Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]] (white angular acceleration, PSD q in rad^2/s^3). R is the variance "
        f"of the angle on the first hover (per axis, deg: {rdeg}). The estimator never sees the gyro; the reference "
        f"({ds.reference}) is used only to score. Euler rates are mapped to body rates with the measured angles.",
        f"Data: {c.get('n_out', len(ds.labels))} samples, median dt {c.get('dt_median_s', float('nan')) * 1000:.1f} ms "
        f"(max {c.get('dt_max_s', float('nan')) * 1000:.1f} ms), {c.get('missing_rows', 0)} missing rows, "
        f"{c.get('dropped_bad_time', 0)} dropped for bad timestamps; labels hover {cnt['hover']}, slow {cnt['slow']}, "
        f"fast {cnt['fast']}, translating (excluded) {cnt['translating']}.",
        f"Data quality: {_describe_quality(rr.quality)}.",
        "",
        "## Result: the lag-versus-noise trade-off",
        f"**{res.headline}**",
        "",
        f"q was swept over {len(res.q_grid)} log-spaced values with R fixed. The NIS-consistent tuning "
        f"(mean normalised innovation squared closest to 1) is q = {nis['q']:.3g} (mean NIS {nis['mean_nis']:.2f}, "
        f"{'inside' if nis['in_band'] else 'outside'} its 95 % band).",
        "",
        _compact_table(res),
        "",
        "![lag vs noise](tradeoff.png)",
        "",
        "![rate traces](timeseries.png)",
        "",
        "## Why spacecraft carry a gyro",
        context_paragraph or "(context paragraph not generated for this run)",
        "",
        "The vector-rate baseline (rate from the change of the measured gravity and magnetic-field directions between "
        "consecutive samples, the idea behind generic_adcs AD_rateEst, implemented from first principles in "
        "rateest.filters.vector_rate) differentiates directions instead of angles: it has no Euler singularity and "
        "no filter state, so it has no lag beyond half a sample but the same 1/dt noise growth; the Kalman filter "
        "adds a model (constant rate) and so can trade noise for lag, which the vector baseline cannot.",
        "",
        "## Limits",
        "Accelerometer angles are valid only when the specific force is gravity alone; translating samples are "
        "excluded by the accelerometer-norm rule. Lag is measured by cross-correlation on the axis with the most "
        "motion. "
        + ("Numbers from the twin depend on the twin's sensor noise model (see the profile sweep of task 10.11); "
           "they are not hardware measurements." if ds.source == "TWIN" else
           "Synthetic noise levels are BNO055 datasheet values, not measurements." if ds.source == "SYNTHETIC" else ""),
        "",
    ]
    return "\n".join(lines)


def _describe_quality(flags: dict[str, Any]) -> str:
    from .quality import describe

    return describe(flags) if flags else "not checked"


def write_outputs(rr: RunResult, out: str | Path, with_context: bool = True) -> dict[str, Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = rr.tradeoff
    paths = {"tradeoff_json": out / "tradeoff.json", "tradeoff_md": out / "tradeoff.md",
             "tradeoff_png": out / "tradeoff.png", "timeseries_png": out / "timeseries.png",
             "report_md": out / "report.md", "summary_json": out / "summary.json"}
    paths["tradeoff_json"].write_text(json.dumps(TR.to_json(res), indent=1, default=float), encoding="utf-8",
                                      newline="\n")
    paths["tradeoff_md"].write_text(f"# E10 lag-versus-noise trade-off ({res.source})\n\n{res.headline}\n\n"
                                    f"{TR.table_markdown(res)}\n", encoding="utf-8", newline="\n")
    TR.plot(res, paths["tradeoff_png"])
    plot_timeseries(rr, paths["timeseries_png"])
    para = None
    if with_context:
        from .context import noise_amplification, paragraph

        para = paragraph(noise_amplification(kf_q=1.0))
    paths["report_md"].write_text(report_markdown(rr, para), encoding="utf-8", newline="\n")
    paths["summary_json"].write_text(json.dumps(summary(rr), indent=1, default=float), encoding="utf-8",
                                     newline="\n")
    return paths


def summary(rr: RunResult) -> dict[str, Any]:
    """Small machine-readable result (the golden tests compare this)."""
    res, ds = rr.tradeoff, rr.dataset
    mk = res.marks
    bd = mk["backward_diff"]
    return {"schema": "rateest-run-v1", "source": ds.source, "reference": ds.reference,
            "sentence": SOURCE_SENTENCE.get(ds.source, ""), "provenance": ds.provenance, "cleaning": ds.cleaning,
            "angle_method": rr.angle_method, "r_deg": [float(np.degrees(np.sqrt(x))) for x in rr.r],
            "r_floored": rr.r_floored, "headline": res.headline, "quality": rr.quality,
            "nis_consistent": {k: mk["nis_consistent"][k] for k in ("q", "mean_nis", "noise_dps", "lag_ms")},
            "best_slow": None if not mk["best_slow"] else {k: mk["best_slow"][k] for k in ("q", "rmse_dps",
                                                                                          "noise_dps", "lag_ms")},
            "best_fast": None if not mk["best_fast"] else {k: mk["best_fast"][k] for k in ("q", "rmse_dps",
                                                                                          "noise_dps", "lag_ms")},
            "backward_diff": {k: bd[k] for k in ("noise_dps", "lag_ms", "rmse_slow_dps", "rmse_fast_dps")}}
