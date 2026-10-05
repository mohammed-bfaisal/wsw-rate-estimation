# E10 lag-versus-noise trade-off (SYNTHETIC)

[SIMULATED] No q in 15 log-spaced values from 0.001 to 1e+04 gives lag under 30.2 ms and hover noise under 1.22 deg/s simultaneously: the setting that tracks the fast rotation best (q = 3.16) has 6.65 deg/s of hover noise, the one that is best on the slow rotation (q = 0.0316) lags 109.7 ms, and the backward difference has 48.96 deg/s of noise at 7.9 ms lag.

Source: SYNTHETIC (SIMULATED); R per axis (deg^2): 0.065^2, 0.065^2, 0.583^2

| estimator | q (rad^2/s^3) | causal | hover noise (deg/s) | lag xcorr (ms) | lag phase (ms) | RMSE slow (deg/s) | RMSE fast (deg/s) | mean NIS | marks |
|---|---|---|---|---|---|---|---|---|---|
| backward_diff |  | yes | 48.956 | 7.9 +- 2.9 | 5.4 +- 0.3 @ 1.00 Hz | 83.32 | 83.68 |  |  |
| centred_diff |  | NO | 24.781 | 0.5 +- 2.9 | 0.4 +- 0.3 @ 1.00 Hz | 40.78 | 41.23 |  |  |
| sg_causal |  | yes | 27.798 | 9.1 +- 3.9 | -0.1 +- 0.3 @ 1.00 Hz | 45.53 | 45.62 |  |  |
| sg_centred |  | NO | 8.214 | 0.5 +- 2.9 | 0.4 +- 0.3 @ 1.00 Hz | 14.16 | 13.41 |  |  |
| sg_libsprite |  | yes | 3.127 | 51.2 +- 8.9 | 50.5 +- 0.6 @ 1.00 Hz | 5.98 | 21.73 |  |  |
| kf | 0.001 | yes | 0.333 | 269.0 +- 9.5 | 270.7 +- 2.5 @ 1.00 Hz | 4.40 | 78.54 | 10.5 | Pareto |
| kf | 0.00316 | yes | 0.528 | 206.4 +- 7.1 | 207.8 +- 2.0 @ 1.00 Hz | 3.52 | 70.53 | 6.07 | Pareto |
| kf | 0.01 | yes | 0.813 | 151.5 +- 7.6 | 152.2 +- 1.5 @ 1.00 Hz | 3.01 | 56.92 | 3.05 | Pareto |
| kf | 0.0316 | yes | 1.221 | 109.7 +- 8.3 | 109.8 +- 1.1 @ 1.00 Hz | 3.00 | 43.34 | 1.63 | best slow, Pareto |
| kf | 0.1 | yes | 1.838 | 79.7 +- 8.3 | 79.3 +- 0.8 @ 1.00 Hz | 3.66 | 32.42 | 1.07 | NIS-consistent, Pareto |
| kf | 0.316 | yes | 2.812 | 58.3 +- 8.0 | 57.4 +- 0.6 @ 1.00 Hz | 5.14 | 24.42 | 0.846 | Pareto |
| kf | 1 | yes | 4.337 | 41.9 +- 8.7 | 41.6 +- 0.5 @ 1.00 Hz | 7.64 | 19.23 | 0.725 | Pareto |
| kf | 3.16 | yes | 6.648 | 30.2 +- 8.8 | 30.1 +- 0.5 @ 1.00 Hz | 11.47 | 17.33 | 0.626 | best fast, Pareto |
| kf | 10 | yes | 10.038 | 21.1 +- 8.8 | 21.6 +- 0.4 @ 1.00 Hz | 17.04 | 19.57 | 0.519 | Pareto |
| kf | 31.6 | yes | 14.849 | 13.8 +- 4.5 | 15.4 +- 0.4 @ 1.00 Hz | 24.85 | 26.11 | 0.401 | Pareto |
| kf | 100 | yes | 21.462 | 10.7 +- 3.0 | 10.9 +- 0.4 @ 1.00 Hz | 35.64 | 36.66 | 0.291 | Pareto |
| kf | 316 | yes | 30.436 | 8.9 +- 2.9 | 7.7 +- 0.3 @ 1.00 Hz | 50.68 | 51.67 | 0.207 | Pareto |
| kf | 1e+03 | yes | 41.977 | 8.0 +- 2.9 | 5.6 +- 0.3 @ 1.00 Hz | 70.59 | 71.29 | 0.14 | Pareto |
| kf | 3.16e+03 | yes | 54.383 | 7.6 +- 2.9 | 4.3 +- 0.3 @ 1.00 Hz | 92.45 | 92.77 | 0.0818 | Pareto |
| kf | 1e+04 | yes | 64.049 | 7.5 +- 10.4 | 3.7 +- 0.3 @ 1.00 Hz | 109.63 | 109.86 | 0.038 | Pareto |
