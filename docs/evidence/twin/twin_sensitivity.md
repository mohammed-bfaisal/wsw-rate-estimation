# E10 twin sensitivity (TWIN)

**This result is from the digital twin; it has not been measured on hardware.**

Scenario e10_slow_fast_rotation, profiles quiet, nominal, harsh, worst, seeds 101, 102, 103; Kalman q swept over 15 values. q chosen by the WORST case over all runs: **q = 0.01** (median rule: 0.0316; tuned on nominal alone: 0.0316).

| profile | overall RMSE at q_worst (median / worst / spread, deg/s) | hover noise (deg/s) | lag (ms) | best q per run (median) | yaw angle noise (deg) | roll angle noise (deg) | backward-diff noise (deg/s) |
|---|---|---|---|---|---|---|---|
| quiet | 6.26 / 7.06 / 0.84 | 1.09 | 108 | 0.0316 | 0.270 | 0.035 | 11.4 |
| nominal | 7.37 / 9.24 / 1.89 | 1.34 | 148 | 0.0316 | 0.531 | 0.064 | 22.0 |
| harsh | 8.84 / 9.13 / 0.38 | 1.56 | 191 | 0.0316 | 0.994 | 0.124 | 41.0 |
| worst | 11.71 / 16.36 / 5.60 | 1.79 | 306 | 0.0316 | 2.740 | 0.248 | 105.8 |

Profile mismatch: q tuned on nominal (0.0316) and evaluated on worst gives RMSE 11.46 deg/s against 11.71 with the worst-case q: -2.1 %.
