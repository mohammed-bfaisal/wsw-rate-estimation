# wsw-rate-estimation — WSW 2026 Experiment 10 (Advanced)

Angular rate estimation **without a gyro**: the angle from the accelerometer/magnetometer is fed to a 2-state
constant-velocity Kalman filter `x = [theta, omega]`, `A = [[1, dt], [0, 1]]`, `H = [1, 0]`, and the rate state is
compared with the gyro, which is withheld as ground truth (the filter never sees it).

Standalone repository (package `rateest`): it imports no other WSW repo. Shared maths is vendored from
wsw-body-to-ned into `src/rateest/_core/` (do not edit; see `_core/VENDORED_FROM.md`).

## Install (offline)

```
python -m pip install -e . --no-deps --no-build-isolation   # needs numpy, scipy, matplotlib, PyYAML present
python -m pytest -q
```

satsim is optional: put `..\wsw-satsim\src` on PYTHONPATH to enable the twin path; tests that need it skip with
the reason `satsim not installed` otherwise.

## End-to-end run (task 10.9)

```
rateest run --source synthetic --out reports/e10            # SIMULATED E10 protocol
rateest run --source satsim --out reports/e10_twin           # private satsim twin, scenario e10 (BNO055 M4G)
rateest run --source csv:path/to/log.csv --out reports/e10   # a recorded log (gyro = reference)
```

Writes `report.md` (two pages; headline generated from the numbers), `tradeoff.{json,md,png}`, `timeseries.png`
and `summary.json`. Every output carries its source tag (SYNTHETIC, TWIN, REPLAY, REAL). See docs/E10_METHOD.md
section 5.
