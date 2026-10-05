"""Task 10.9: ``rateest run`` end to end, seeded golden values, and the edge cases (missing samples, uneven dt,
angle wrap, flat measurement, bad timestamps). Everything here is SIMULATED (pure-Python generator)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rateest._core.data.loaders import save_csv
from rateest._core.data.schema import ImuLog
from rateest.cli import main
from rateest.e10 import run as RUN
from rateest.e10.synthetic import Motion, NoiseModel, e10_dataset, euler_truth, make_log

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "e10_synthetic_seed7.json"

SHORT = [Motion("hover", 3.0), Motion("osc", 4.0, "yaw", freq_hz=0.25, peak_dps=20.0), Motion("hover", 1.0),
         Motion("osc", 3.0, "yaw", freq_hz=1.0, peak_dps=90.0), Motion("hover", 1.0)]
#: the minimum sweep (12 q values) keeps the edge-case tests fast; the golden run uses the full 15
Q12 = tuple(float(x) for x in np.logspace(-3, 4, 12))


def _an(ds):
    return RUN.analyse(ds, q_grid=Q12)


def _ds(log, truth) -> RUN.Dataset:
    return RUN.Dataset(log, truth["w_body_dps"], np.asarray(log.segment, dtype=object), log.meta["source"],
                       "analytic truth rate", dict(log.meta["provenance"]))


def _short(seed=3, **kw) -> RUN.Dataset:
    return _ds(*e10_dataset(seed=seed, motions=SHORT, **kw))


@pytest.fixture(scope="module")
def golden_run():
    return RUN.analyse(RUN.load_synthetic(seed=7))  # full 15-q sweep


def test_seeded_run_matches_golden(golden_run):
    got = RUN.summary(golden_run)
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert got["headline"] == want["headline"]
    assert got["source"] == "SYNTHETIC" and got["r_floored"] == [False, False, False]
    np.testing.assert_allclose(got["r_deg"], want["r_deg"], rtol=1e-9)
    for key in ("nis_consistent", "best_slow", "best_fast", "backward_diff"):
        for k, v in want[key].items():
            assert got[key][k] == pytest.approx(v, rel=1e-6, abs=1e-9), (key, k)


def test_golden_run_shows_the_trade_off(golden_run):
    s = RUN.summary(golden_run)
    assert s["headline"].startswith("[SIMULATED] No q in 15")
    assert s["best_fast"]["q"] > s["best_slow"]["q"]
    assert s["best_fast"]["noise_dps"] > s["best_slow"]["noise_dps"]
    assert s["best_fast"]["lag_ms"] < s["best_slow"]["lag_ms"]


@pytest.fixture(scope="module")
def clean_short():
    return _an(_short())


@pytest.mark.slow
def test_run_is_deterministic_for_a_seed(clean_short):
    assert RUN.summary(_an(_short())) == RUN.summary(clean_short)


def test_missing_samples_are_bridged_not_fatal(clean_short):
    ds = _short()
    rng = np.random.default_rng(0)
    bad = rng.choice(np.arange(500, len(ds.labels)), size=len(ds.labels) // 20, replace=False)
    bad = np.r_[bad, np.arange(900, 930)]                          # also one 0.3 s dropout
    for c in ("ax", "ay", "az", "mx", "my", "mz"):
        ds.log.columns[c] = ds.log.columns[c].copy()
        ds.log.columns[c][bad] = np.nan
    rr = _an(ds)
    assert rr.dataset.cleaning["missing_rows"] == len(set(bad.tolist()))
    clean = clean_short
    for key in ("best_slow", "best_fast"):
        assert np.isfinite(rr.tradeoff.marks[key]["rmse_dps"])
        assert rr.tradeoff.marks[key]["rmse_dps"] < 2.0 * clean.tradeoff.marks[key]["rmse_dps"]
    from rateest.filters.kf_rate import kf_rate_batch

    w = kf_rate_batch(rr.dataset.log.columns["t"], rr.angles, 1.0, rr.r).omega
    assert np.isfinite(w[400:]).all()                               # the filter predicts through the gaps


def test_uneven_dt_uses_the_timestamps(clean_short):
    even = clean_short
    jit = _an(_short(t_jitter_s=0.003))                     # +-3 ms on a 10 ms grid
    assert jit.dataset.cleaning["dt_cv"] > 0.1
    for key in ("best_slow", "best_fast"):
        assert jit.tradeoff.marks[key]["rmse_dps"] < 1.5 * even.tradeoff.marks[key]["rmse_dps"]


def test_out_of_order_and_duplicate_timestamps_are_cleaned():
    ds = _short()
    t = ds.log.columns["t"].copy()
    t[100], t[101] = t[101], t[100]                                 # swapped pair
    t[200] = t[199]                                                 # duplicate
    t[300] = np.nan                                                 # unusable
    ds.log.columns["t"] = t
    rr = _an(ds)
    c = rr.dataset.cleaning
    assert c["reordered"] and c["dropped_bad_time"] == 2 and c["n_out"] == c["n_in"] - 2
    assert np.all(np.diff(rr.dataset.log.columns["t"]) > 0)


def test_yaw_wrap_gives_no_rate_spike():
    """Constant 60 deg/s yaw from 150 deg: the measured yaw crosses +-180 deg twice; no spike in the estimate."""
    mot = [Motion("hover", 2.0), Motion("const", 8.0, "yaw", peak_dps=60.0), Motion("hover", 2.0)]
    tr = euler_truth(mot, yaw0_deg=150.0)
    log, truth = make_log(tr, NoiseModel(), seed=9)
    rr = _an(_ds(log, truth))
    raw_yaw = np.degrees(np.arctan2(np.sin(rr.angles[:, 2]), np.cos(rr.angles[:, 2])))
    assert np.sum(np.abs(np.diff(raw_yaw)) > 300) >= 2              # the wrapped yaw does jump
    from rateest.e10.evaluate import estimator_suite, to_body_dps

    t = log.columns["t"]
    w = to_body_dps(rr.angles, estimator_suite(t, rr.angles, 10.0, rr.r, names=("kf",))["kf"])
    m = (t > 3.0) & (t < 9.5)
    err = np.abs(w[:, 2] - 60.0)
    wraps = t[1:][np.abs(np.diff(raw_yaw)) > 300]
    near = np.zeros(len(t), bool)
    for tw in wraps:
        near |= np.abs(t - tw) < 0.3
    near &= m
    assert near.any()
    assert err[near].max() <= 1.5 * err[m & ~near].max()           # a wrap spike would be ~36000 deg/s
    assert err[m].max() < 6 * np.std(w[m, 2] - 60.0)


def test_flat_measurement_floors_r_and_stays_finite():
    """A sensor that outputs the same value every sample (stuck): R would be 0; it is floored and nothing blows up."""
    n = 1500
    t = np.arange(n) * 0.01
    cols = {"t": t, "ax": np.zeros(n), "ay": np.zeros(n), "az": np.full(n, 9.81), "gx": np.zeros(n),
            "gy": np.zeros(n), "gz": np.zeros(n), "mx": np.zeros(n), "my": np.full(n, 30.0),
            "mz": np.full(n, -35.0), "qw": np.ones(n), "qx": np.zeros(n), "qy": np.zeros(n), "qz": np.zeros(n),
            "gravx": np.zeros(n), "gravy": np.zeros(n), "gravz": np.zeros(n)}
    log = ImuLog(cols, {"source": "SYNTHETIC", "provenance": {"source": "SYNTHETIC"}})
    ds = RUN.Dataset(log, np.zeros((n, 3)), np.full(n, "hover", dtype=object), "SYNTHETIC", "zero")
    rr = _an(ds)
    assert rr.r_floored == [True, True, True]
    assert rr.r == [RUN.R_FLOOR_RAD2] * 3
    kf = rr.tradeoff.kf_rows()
    assert all(np.isfinite(r["noise_std_hover"]) and r["noise_std_hover"] < 1e-9 for r in kf)
    assert rr.tradeoff.headline.startswith("Trade-off not evaluated")


def test_csv_source_round_trip_and_labels(tmp_path):
    log, truth = e10_dataset(seed=3, motions=SHORT)
    p = save_csv(tmp_path / "log.csv", log)
    ds = RUN.load_source(f"csv:{p}")
    assert ds.source == "SYNTHETIC" and ds.reference == "gyro"
    assert set(ds.labels) <= {"hover", "slow", "fast"} and (ds.labels == "fast").any()
    np.testing.assert_allclose(ds.ref_body_dps, np.stack([log.columns[c] for c in ("gx", "gy", "gz")], -1),
                               atol=1e-5)


def test_twin_file_is_reported_as_replay_with_truth_sidecar(tmp_path):
    """An M4G twin recording read back from disk: the gyro is zero, so the truth sidecar is the reference, and the
    source is REPLAY (recorded_source TWIN)."""
    log, truth = e10_dataset(seed=3, motions=SHORT)
    for c in ("gx", "gy", "gz"):
        log.columns[c] = np.zeros(len(log))
    log.meta["source"] = "TWIN"
    log.meta["provenance"] = {"source": "TWIN", "scenario": "unit"}
    p = save_csv(tmp_path / "twin.csv", log)
    t = truth["t"]
    rows = np.c_[t, np.radians(truth["w_body_dps"])]
    side = {"schema": "satsim-truth-v1", "attitude": {"columns": ["t", "wx", "wy", "wz"], "rows": rows.tolist()}}
    (tmp_path / "twin.csv.truth.json").write_text(json.dumps(side), encoding="utf-8")
    ds = RUN.load_source(f"csv:{p}")
    assert ds.source == "REPLAY" and ds.provenance["recorded_source"] == "TWIN"
    assert ds.reference.startswith("truth sidecar")
    np.testing.assert_allclose(ds.ref_body_dps, truth["w_body_dps"], atol=1e-6)


def test_file_without_any_reference_is_refused(tmp_path):
    log, _ = e10_dataset(seed=3, motions=SHORT)
    for c in ("gx", "gy", "gz"):
        log.columns[c] = np.zeros(len(log))
    p = save_csv(tmp_path / "nogyro.csv", log)
    with pytest.raises(ValueError, match="no usable gyro reference"):
        RUN.load_source(f"csv:{p}")


def test_unknown_source_is_refused():
    with pytest.raises(ValueError, match="unknown source"):
        RUN.load_source("hardware")


def test_cli_run_writes_report_with_source_label(tmp_path, capsys):
    log, _ = e10_dataset(seed=3, motions=SHORT)
    p = save_csv(tmp_path / "log.csv", log)
    out = tmp_path / "out"
    assert main(["run", "--source", f"csv:{p}", "--out", str(out), "--no-context"]) == 0
    text = capsys.readouterr().out
    assert "[SYNTHETIC]" in text and "No q in 15" in text
    for name in ("report.md", "tradeoff.json", "tradeoff.md", "tradeoff.png", "timeseries.png", "summary.json"):
        assert (out / name).stat().st_size > 0, name
    rep = (out / "report.md").read_text(encoding="utf-8")
    assert "**Source: SYNTHETIC.**" in rep and "has not been measured on hardware" in rep
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["schema"] == "rateest-run-v1" and s["headline"] in rep
    assert len(rep.splitlines()) < 80                                # two pages, not a dump
