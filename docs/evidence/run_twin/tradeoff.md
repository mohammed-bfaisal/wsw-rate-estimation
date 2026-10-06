# E10 lag-versus-noise trade-off (TWIN)

[TWIN] No q in 15 log-spaced values from 0.001 to 1e+04 gives lag under 94.8 ms and hover noise under 0.51 deg/s simultaneously: the setting that tracks the fast rotation best (q = 0.1) has 3.10 deg/s of hover noise, the one that is best on the slow rotation (q = 0.001) lags 258.0 ms, and the backward difference has 23.15 deg/s of noise at 34.8 ms lag.

Source: TWIN (SIMULATED); R per axis (deg^2): 0.061^2, 0.061^2, 0.584^2

| estimator | q (rad^2/s^3) | causal | hover noise (deg/s) | lag xcorr (ms) | lag phase (ms) | RMSE slow (deg/s) | RMSE fast (deg/s) | mean NIS | marks |
|---|---|---|---|---|---|---|---|---|---|
| backward_diff |  | yes | 23.150 | 34.8 +- 33.3 | 3.3 +- 0.0 @ 0.10 Hz | 65.84 | 181.82 |  |  |
| centred_diff |  | NO | 15.900 | 28.2 +- 9.2 | -1.7 +- 0.0 @ 0.10 Hz | 41.68 | 112.62 |  |  |
| sg_causal |  | yes | 26.211 | 39.4 +- 45.1 | -1.7 +- 0.0 @ 0.10 Hz | 45.40 | 63.50 |  |  |
| sg_centred |  | NO | 11.140 | 19.1 +- 18.1 | -1.7 +- 0.0 @ 0.10 Hz | 18.20 | 16.88 |  |  |
| sg_libsprite |  | yes | 5.734 | 62.2 +- 56.5 | 48.3 +- 0.0 @ 0.10 Hz | 9.77 | 14.95 |  |  |
| kf | 0.001 | yes | 0.506 | 258.0 +- 185.6 | 248.6 +- 0.0 @ 0.10 Hz | 2.42 | 19.86 | 2.36 | best slow, Pareto |
| kf | 0.00316 | yes | 0.804 | 194.9 +- 133.5 | 184.5 +- 0.0 @ 0.10 Hz | 2.42 | 17.45 | 1.68 | Pareto |
| kf | 0.01 | yes | 1.269 | 150.4 +- 97.2 | 136.6 +- 0.0 @ 0.10 Hz | 2.82 | 15.57 | 1.36 | Pareto |
| kf | 0.0316 | yes | 2.002 | 117.3 +- 75.1 | 100.7 +- 0.0 @ 0.10 Hz | 3.75 | 14.19 | 1.2 | Pareto |
| kf | 0.1 | yes | 3.102 | 94.8 +- 58.9 | 73.9 +- 0.0 @ 0.10 Hz | 5.33 | 13.45 | 1.09 | best fast, Pareto |
| kf | 0.316 | yes | 4.547 | 69.2 +- 55.6 | 53.9 +- 0.0 @ 0.10 Hz | 7.67 | 13.89 | 0.995 | NIS-consistent, Pareto |
| kf | 1 | yes | 6.317 | 53.1 +- 40.6 | 38.9 +- 0.0 @ 0.10 Hz | 10.91 | 16.63 | 0.89 | Pareto |
| kf | 3.16 | yes | 8.529 | 47.3 +- 46.9 | 27.7 +- 0.0 @ 0.10 Hz | 15.23 | 23.19 | 0.768 | Pareto |
| kf | 10 | yes | 11.176 | 43.6 +- 44.3 | 19.3 +- 0.0 @ 0.10 Hz | 20.90 | 35.54 | 0.627 | Pareto |
| kf | 31.6 | yes | 14.011 | 41.0 +- 42.8 | 13.2 +- 0.0 @ 0.10 Hz | 28.27 | 56.50 | 0.472 | Pareto |
| kf | 100 | yes | 16.717 | 39.1 +- 42.4 | 8.8 +- 0.0 @ 0.10 Hz | 37.69 | 87.94 | 0.324 | Pareto |
| kf | 316 | yes | 19.394 | 37.3 +- 6.5 | 5.6 +- 0.0 @ 0.10 Hz | 48.91 | 126.01 | 0.204 | Pareto |
| kf | 1e+03 | yes | 22.530 | 35.5 +- 5.7 | 3.5 +- 0.0 @ 0.10 Hz | 60.99 | 163.94 | 0.118 | Pareto |
| kf | 3.16e+03 | yes | 25.926 | 33.9 +- 4.9 | 2.2 +- 0.0 @ 0.10 Hz | 73.06 | 199.89 | 0.0622 | Pareto |
| kf | 1e+04 | yes | 28.610 | 33.1 +- 4.4 | 1.6 +- 0.0 @ 0.10 Hz | 82.45 | 227.49 | 0.0273 | Pareto |
