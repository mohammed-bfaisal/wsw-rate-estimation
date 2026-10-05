"""Record the committed golden E10 replay set (PLAN_00 Appendix T7) from a PRIVATE in-process satsim twin.

    python scripts/make_golden.py [--out tests/data/golden_e10]

Writes (all under 1 MB together):
  log.csv              the BNO055 register block per published sample, our canonical columns (M4G: gyro reads 0)
  log.csv.units.json   units, frames, source TWIN, satsim provenance and the scenario's motion PLAN segments
  log.csv.truth.json   satsim-truth-v1 sidecar reduced to t, wx, wy, wz (scoring only)
  dataset.json         provenance and sha256 of every file

Read back through ``rateest run --source csv:tests/data/golden_e10/log.csv`` the set is tagged REPLAY
(recorded_source TWIN). Needs satsim (PYTHONPATH=..\\wsw-satsim\\src); the tests that use the set do not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

KEEP = ["t", "ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz", "qw", "qx", "qy", "qz", "gravx", "gravy",
        "gravz", "segment"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "tests" / "data" / "golden_e10"))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--trace", default=None, help="also write satsim's own imu-topic trace here (about 2 MB, for the "
                    "HAL replay driver of config/site.yaml; not committed)")
    args = ap.parse_args(argv)
    import yaml

    from rateest._core.data.loaders import save_csv
    from rateest._core.data.satsim_loader import record_scenario
    from rateest._core.data.schema import ImuLog, sha256_file
    from rateest.e10.run import E10_SCENARIO, satsim_root

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scen = satsim_root() / E10_SCENARIO
    doc = yaml.safe_load(scen.read_text(encoding="utf-8"))
    doc["twin"]["seed"] = args.seed
    if args.trace:
        Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
        doc["record"] = str(args.trace)
        doc["record_topics"] = "imu"
    log, truth = record_scenario(doc, name="e10_slow_fast_rotation")
    segs = []
    t0 = 0.0
    for s in doc["motion"]["segments"]:
        segs.append({"kind": s["kind"], "t_start": t0, "t_end": t0 + float(s["duration"]),
                     "rate_dps": s.get("rate_dps")})
        t0 += float(s["duration"])
    cols = {k: v for k, v in log.columns.items() if k in KEEP}
    meta = dict(log.meta)
    meta["segments"] = segs
    meta["provenance"] = dict(meta["provenance"], scenario_path=E10_SCENARIO, chip_mode="M4G")
    small = ImuLog(cols, meta)
    p = save_csv(out / "log.csv", small, float_fmt="%.5g")
    att = truth["attitude"]
    ci = [att["columns"].index(c) for c in ("t", "wx", "wy", "wz")]
    rows = [[round(r[i], 7) for i in ci] for r in att["rows"]]
    side = {"schema": truth["schema"], "source": "twin", "scenario": truth["scenario"], "seed": truth["seed"],
            "output_hash": truth["output_hash"], "conventions": {"rates": truth["conventions"]["rates"]},
            "attitude": {"columns": ["t", "wx", "wy", "wz"], "rate_hz": att["rate_hz"], "rows": rows},
            "motion_segments": truth.get("motion_segments")}
    (out / "log.csv.truth.json").write_text(json.dumps(side), encoding="utf-8", newline="\n")
    files = ["log.csv", "log.csv.units.json", "log.csv.truth.json"]
    ds = {"schema": "rateest-golden-v1", "source": "TWIN", "read_back_as": "REPLAY",
          "sentence": "This result is from the digital twin; it has not been measured on hardware.",
          "provenance": meta["provenance"], "n_samples": len(small), "files": {
              f: {"sha256": sha256_file(out / f), "bytes": (out / f).stat().st_size} for f in files}}
    (out / "dataset.json").write_text(json.dumps(ds, indent=1), encoding="utf-8", newline="\n")
    total = sum(v["bytes"] for v in ds["files"].values())
    print(f"wrote {p.parent} ({len(small)} samples, {total / 1024:.0f} KiB)")
    if total > 1_000_000:
        print("WARNING: golden set over 1 MB", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    np.set_printoptions(precision=5)
    sys.exit(main())
