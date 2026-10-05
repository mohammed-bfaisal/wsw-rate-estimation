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
