# E10 twin sensitivity (TWIN)

**This result is from the digital twin; it has not been measured on hardware.**

Scenario e10_slow_fast_rotation_magcal, profiles quiet, nominal, harsh, worst, seeds 101, 102, 103; Kalman q swept over 15 values. q chosen by the WORST case over all runs: **q = 0.0316** (median rule: 0.0316; tuned on nominal alone: 0.0316).

| profile | overall RMSE at q_worst (median / worst / spread, deg/s) | hover noise (deg/s) | lag (ms) | best q per run (median) | yaw angle noise (deg) | roll angle noise (deg) | backward-diff noise (deg/s) |
|---|---|---|---|---|---|---|---|
| quiet | 6.10 / 6.10 / 0.08 | 1.61 | 88 | 0.0316 | 0.270 | 0.035 | 11.4 |
| nominal | 7.17 / 7.18 / 0.02 | 2.00 | 117 | 0.0316 | 0.531 | 0.064 | 22.0 |
| harsh | 8.72 / 8.82 / 0.21 | 2.43 | 151 | 0.0316 | 0.994 | 0.124 | 41.0 |
| worst | 10.79 / 11.46 / 0.76 | 2.83 | 193 | 0.0316 | 1.985 | 0.248 | 78.1 |

Profile mismatch: q tuned on nominal (0.0316) and evaluated on worst gives RMSE 10.79 deg/s against 10.79 with the worst-case q: +0.0 %.
