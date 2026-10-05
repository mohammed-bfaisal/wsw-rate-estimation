"""PLAN_00 Appendix T rules that do not need satsim: clock-free algorithm (T2), truth isolation (T10), quality
flags for the E10 fault classes (T8 logic), and the source tag on every report (T3)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from rateest._core.data.loaders import save_csv
from rateest._core.data.schema import ImuLog
from rateest.e10 import run as RUN
from rateest.e10.quality import describe, quality_flags
from rateest.e10.synthetic import Motion, e10_dataset

SRC = Path(__file__).resolve().parents[2] / "src" / "rateest"
#: the estimator side: everything that turns accelerometer/magnetometer samples into a rate estimate
ALGORITHM = ["filters/kf_rate.py", "filters/baselines.py", "filters/vector_rate.py", "e10/angles.py",
             "e10/pipeline.py", "e10/quality.py"]
#: scoring, theory checks and orchestration may read truth; listed so a new algorithm file is not forgotten silently
SCORING = ["e10/run.py", "e10/twin.py", "e10/evaluate.py", "e10/metrics.py", "e10/tradeoff.py", "e10/segments.py",
           "e10/synthetic.py", "e10/context.py", "e10/theory.py"]


def test_every_module_is_classified():
    found = {p.relative_to(SRC).as_posix() for p in (SRC / "filters").glob("*.py")} | \
            {p.relative_to(SRC).as_posix() for p in (SRC / "e10").glob("*.py")}
    found -= {"filters/__init__.py", "e10/__init__.py"}
    assert found == set(ALGORITHM) | set(SCORING)


@pytest.mark.parametrize("rel", ALGORITHM + SCORING)
def test_algorithm_is_clock_free(rel):
    tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            assert "time" not in names and "datetime" not in names, f"{rel} imports a wall clock"


@pytest.mark.parametrize("rel", ALGORITHM)
def test_algorithm_module_does_not_touch_truth(rel):
    text = (SRC / rel).read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module not in ("run", "twin", "evaluate", "metrics", "synthetic"), (rel, node.module)
            assert "satsim" not in (node.module or ""), (rel, node.module)
        if isinstance(node, ast.Import):
            assert not any("satsim" in a.name for a in node.names), rel
    code = [ln.split("#")[0] for ln in text.splitlines()]
    body = "\n".join(code)
    doc = ast.get_docstring(tree) or ""
    body = body.replace(doc, "")
    for w in ("truth", "load_truth", "ref_body_dps", "w_body_dps"):
        assert w not in body, f"{rel} mentions {w!r}"


def _faulty_log() -> ImuLog:
    log, _ = e10_dataset(seed=3, motions=[Motion("hover", 3.0), Motion("osc", 5.0, "yaw", freq_hz=0.5,
                                                                        peak_dps=40.0), Motion("hover", 2.0)])
    c = {k: np.array(v, copy=True) for k, v in log.columns.items()}
    for k in ("ax", "ay", "az", "mx", "my", "mz"):
        c[k][100:105] = np.nan                                      # NACK rows
    c["az"][300:303] += 30.0                                        # accelerometer spike
    for k, d in zip(("mx", "my", "mz"), (30.0, -10.0, 15.0)):
        c[k][500:600] += d                                          # magnetic disturbance on, then off
    c["t"][700], c["t"][701] = c["t"][701], c["t"][700]            # reordered pair
    keep = np.ones(len(c["t"]), bool)
    keep[800:830] = False                                           # dropped samples
    return ImuLog({k: v[keep] for k, v in c.items()}, dict(log.meta))


def test_quality_flags_detect_each_e10_fault_class():
    f = quality_flags(_faulty_log())
    assert f["any"]
    assert f["missing_rows"] == 5
    assert f["accel_norm"]["n"] == 3
    assert f["mag_step"]["n"] == 2 and f["mag_step"]["times"] == [5.0, 6.0]
    assert f["reordered"] == 1
    assert any(abs(a - 7.99) < 0.02 and abs(b - 8.3) < 0.02 for a, b in f["gaps"])
    text = describe(f)
    for w in ("gaps", "reordered", "NaN", "accelerometer", "magnetometer"):
        assert w in text


def test_clean_synthetic_has_no_flags():
    log, _ = e10_dataset(seed=3)
    f = quality_flags(log)
    assert not f["any"], describe(f)


def test_faulty_log_runs_end_to_end_with_honest_flags():
    log = _faulty_log()
    ds = RUN.Dataset(log, np.zeros((len(log.columns["t"]), 3)), np.asarray(log.columns["segment"], dtype=object),
                     "SYNTHETIC", "zero")
    rr = RUN.analyse(ds, q_grid=tuple(np.logspace(-3, 4, 12)))
    rep = RUN.report_markdown(rr)
    assert "Data quality:" in rep and "magnetometer steps" in rep


@pytest.mark.parametrize("source", ["REAL", "REPLAY", "SYNTHETIC"])
def test_report_names_the_source_of_the_dataset(tmp_path, source):
    """T3: the source that produced the dataset (TWIN / REPLAY / REAL; SYNTHETIC for the generator) is in the
    report and the summary. A CSV with no sidecar is REAL; a TWIN file read back is REPLAY. (TWIN itself is checked
    in tests/integration/test_twin_connection.py with satsim.)"""
    log, _ = e10_dataset(seed=3, motions=[Motion("hover", 3.0), Motion("osc", 4.0, "yaw", freq_hz=0.25,
                                                                        peak_dps=20.0), Motion("hover", 1.0),
                                          Motion("osc", 3.0, "yaw", freq_hz=1.0, peak_dps=90.0)])
    if source == "REPLAY":
        log.meta["source"] = "TWIN"
        log.meta["provenance"] = {"source": "TWIN"}
    p = save_csv(tmp_path / "log.csv", log)
    if source == "REAL":
        (tmp_path / "log.csv.units.json").unlink()               # a file of unknown origin is treated as REAL
    ds = RUN.load_source(f"csv:{p}")
    assert ds.source == source
    rr = RUN.analyse(ds, q_grid=tuple(np.logspace(-3, 4, 12)))
    rep = RUN.report_markdown(rr)
    assert f"**Source: {source}.**" in rep and rr.tradeoff.headline.startswith(
        f"[{'SIMULATED' if source == 'SYNTHETIC' else source}]")
    assert RUN.summary(rr)["source"] == source
