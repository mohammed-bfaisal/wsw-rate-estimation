"""Task 10.11 (PLAN_00 Appendix T): golden replay set offline (T7), twin-vs-real table (T6), and, with satsim,
the seam probe, the all-repos row, a TWIN run tagged TWIN (T3), endpoints from the file (T1), a reduced fault
rehearsal (T8) and a reduced profile sweep (T5). satsim tests skip with 'satsim not installed'."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rateest._core.data.schema import sha256_file
from rateest.e10 import run as RUN

REPO = Path(__file__).resolve().parents[2]
GOLDEN = REPO / "tests" / "data" / "golden_e10"
Q12 = tuple(float(x) for x in np.logspace(-3, 4, 12))


def need_satsim():
    try:
        import satsim  # noqa: F401
        import satsim_client  # noqa: F401
    except ImportError:
        pytest.skip("satsim not installed")


def test_golden_dataset_integrity_and_size():
    ds = json.loads((GOLDEN / "dataset.json").read_text(encoding="utf-8"))
    total = 0
    for name, info in ds["files"].items():
        p = GOLDEN / name
        assert sha256_file(p) == info["sha256"], name
        total += p.stat().st_size
    assert total < 1_000_000
    assert ds["source"] == "TWIN" and ds["read_back_as"] == "REPLAY"
    assert ds["provenance"]["scenario"] == "e10_slow_fast_rotation" and ds["provenance"]["chip_mode"] == "M4G"


@pytest.fixture(scope="module")
def golden_run():
    return RUN.analyse(RUN.load_source(f"csv:{GOLDEN / 'log.csv'}"))


def test_golden_replay_offline(golden_run):
    """Runs without satsim: the twin recording is read back as REPLAY, scored against its truth sidecar."""
    rr = golden_run
    ds = rr.dataset
    assert ds.source == "REPLAY" and ds.provenance["recorded_source"] == "TWIN"
    assert ds.reference.startswith("truth sidecar")
    assert np.all(np.asarray(ds.log.columns["gz"], float) == 0.0)          # M4G: gyro withheld by the chip
    assert {"hover", "slow", "fast"} <= set(ds.labels)
    assert rr.tradeoff.headline.startswith("[REPLAY] No q in 15")
    s = RUN.summary(rr)
    assert s["best_fast"]["q"] > s["best_slow"]["q"] and s["best_fast"]["lag_ms"] < s["best_slow"]["lag_ms"]
    assert s["quality"]["mag_step"]["n"] >= 1   # golden = pre-rateest-02 recording (uncalibrated boot): the chip's own calibration step


def test_twin_vs_real_table(tmp_path, golden_run):
    out = tmp_path / "twin"
    RUN.write_outputs(golden_run, out, with_context=False)
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "twin_vs_real.py"), str(out), str(tmp_path / "none")],
                       capture_output=True, text=True, timeout=60,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert r.returncode == 0, r.stderr
    assert "| quantity | twin | real | ratio | verdict |" in r.stdout
    assert "NOT MEASURED" in r.stdout


@pytest.mark.satsim
def test_endpoints_come_from_the_file():
    need_satsim()
    from rateest._core.data.satsim_loader import endpoint

    host, port = endpoint("bno055_i2c", REPO / "config" / "satsim_endpoints.json")
    doc = json.loads((REPO / "config" / "satsim_endpoints.json").read_text(encoding="utf-8"))
    assert port == next(e["port"] for e in doc["endpoints"] if e["name"] == "bno055_i2c")
    src = "\n".join(p.read_text(encoding="utf-8") for p in (REPO / "src" / "rateest").rglob("*.py"))
    assert "7710" not in src and "7711" not in src                         # no hard-coded IMU ports


@pytest.mark.satsim
def test_seam_probe_passes_on_leo_and_tabletop_twins():
    need_satsim()
    from satsim.assembly import build_twin
    from satsim.core.config import TwinConfig

    from rateest.satsim_seam import probe

    for plat in ("leo", "tabletop"):
        twin = build_twin(TwinConfig(clock="event", platform=plat, devices=["bno055"]))
        twin.run_for(2.0)
        res = probe(twin)
        assert res["ok"], (plat, res)
        assert "trade-off shown" in res["detail"]


@pytest.mark.satsim
@pytest.mark.slow
def test_satsim_all_repos_row_e10_passes():
    need_satsim()
    from satsim.assembly import build_twin
    from satsim.core.config import TwinConfig
    from satsim.scenario.all_repos import probe_all

    twin = build_twin(TwinConfig(clock="event", platform="leo", devices=["bno055"]))
    twin.run_for(2.0)
    rows = probe_all(twin, REPO.parent, only=[10])
    assert rows[0]["status"] == "PASS", rows


@pytest.mark.satsim
def test_twin_run_is_tagged_twin():
    need_satsim()
    ds = RUN.load_satsim(duration_s=31.0)
    assert ds.source == "TWIN" and ds.provenance["chip_mode"] == "M4G"
    assert ds.provenance["satsim_commit"] and ds.provenance["scenario"] == "e10_slow_fast_rotation_magcal"  # rateest-02
    rr = RUN.analyse(ds, q_grid=Q12)
    rep = RUN.report_markdown(rr)
    assert "**Source: TWIN.** This result is from the digital twin; it has not been measured on hardware." in rep
    assert rr.tradeoff.headline.startswith("[TWIN] No q")


@pytest.mark.satsim
def test_fault_rehearsal_reduced():
    need_satsim()
    from rateest.e10.twin import fault_rehearsal

    rows = {r["fault"]: r for r in fault_rehearsal(kinds=("imu_drop", "bus_nack", "imu_mag_disturbance"))}
    for r in rows.values():
        assert not r["crashed"] and r["finite_estimate"], r
    assert len(rows["imu_drop"]["flags"]["gaps"]) > 5
    assert rows["bus_nack"]["flags"]["missing_rows"] > 0
    assert any(abs(x - 12.0) < 0.05 for x in rows["imu_mag_disturbance"]["flags"]["mag_step"]["times"])


@pytest.mark.satsim
@pytest.mark.slow
def test_reduced_profile_sweep():
    need_satsim()
    from rateest.e10.twin import sensitivity

    res = sensitivity(profiles=("quiet", "worst"), seeds=(101,), duration_s=31.0, q_grid=Q12)
    pp = res["per_profile"]
    assert pp["worst"]["r_yaw_deg"]["median"] > 3 * pp["quiet"]["r_yaw_deg"]["median"]
    assert pp["worst"]["backward_diff_noise"]["median"] > 3 * pp["quiet"]["backward_diff_noise"]["median"]
    assert res["q_worst_case"] in Q12 and res["source"] == "TWIN"
