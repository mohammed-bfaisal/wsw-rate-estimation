# E10 lag-versus-noise trade-off (REPLAY)

[REPLAY] No q in 15 log-spaced values from 0.001 to 1e+04 gives lag under 94.1 ms and hover noise under 0.51 deg/s simultaneously: the setting that tracks the fast rotation best (q = 0.1) has 3.09 deg/s of hover noise, the one that is best on the slow rotation (q = 0.001) lags 255.8 ms, and the backward difference has 22.87 deg/s of noise at 34.8 ms lag.

Source: REPLAY (REPLAY); R per axis (deg^2): 0.061^2, 0.061^2, 0.578^2

| estimator | q (rad^2/s^3) | causal | hover noise (deg/s) | lag xcorr (ms) | lag phase (ms) | RMSE slow (deg/s) | RMSE fast (deg/s) | mean NIS | marks |
|---|---|---|---|---|---|---|---|---|---|
| backward_diff |  | yes | 22.874 | 34.8 +- 33.3 | -17.7 +- 0.0 @ 0.10 Hz | 75.43 | 181.89 |  |  |
| centred_diff |  | NO | 15.716 | 28.2 +- 9.1 | -22.7 +- 0.0 @ 0.10 Hz | 49.62 | 112.65 |  |  |
| sg_causal |  | yes | 25.952 | 39.5 +- 45.2 | -22.7 +- 0.0 @ 0.10 Hz | 62.44 | 63.52 |  |  |
| sg_centred |  | NO | 11.028 | 19.1 +- 18.1 | -22.7 +- 0.0 @ 0.10 Hz | 27.23 | 17.03 |  |  |
| sg_libsprite |  | yes | 5.663 | 62.1 +- 56.7 | 27.5 +- 0.0 @ 0.10 Hz | 16.58 | 15.09 |  |  |
| kf | 0.001 | yes | 0.510 | 255.8 +- 183.2 | 227.1 +- 0.0 @ 0.10 Hz | 5.43 | 19.99 | 2.98 | best slow, Pareto |
| kf | 0.00316 | yes | 0.807 | 193.4 +- 132.0 | 163.1 +- 0.0 @ 0.10 Hz | 6.36 | 17.60 | 2.16 | Pareto |
| kf | 0.01 | yes | 1.269 | 149.4 +- 96.6 | 115.3 +- 0.0 @ 0.10 Hz | 7.61 | 15.72 | 1.72 | Pareto |
| kf | 0.0316 | yes | 1.998 | 116.4 +- 75.1 | 79.5 +- 0.0 @ 0.10 Hz | 9.27 | 14.35 | 1.47 | Pareto |
| kf | 0.1 | yes | 3.088 | 94.1 +- 58.0 | 52.8 +- 0.0 @ 0.10 Hz | 11.32 | 13.62 | 1.29 | best fast, Pareto |
| kf | 0.316 | yes | 4.520 | 68.3 +- 54.9 | 32.7 +- 0.0 @ 0.10 Hz | 13.94 | 14.07 | 1.14 | Pareto |
| kf | 1 | yes | 6.279 | 52.9 +- 51.6 | 17.8 +- 0.0 @ 0.10 Hz | 17.40 | 16.83 | 0.994 | NIS-consistent, Pareto |
| kf | 3.16 | yes | 8.481 | 47.2 +- 46.9 | 6.6 +- 0.0 @ 0.10 Hz | 21.98 | 23.43 | 0.845 | Pareto |
| kf | 10 | yes | 11.117 | 43.5 +- 44.3 | -1.7 +- 0.0 @ 0.10 Hz | 27.94 | 35.86 | 0.682 | Pareto |
| kf | 31.6 | yes | 13.935 | 41.0 +- 42.8 | -7.8 +- 0.0 @ 0.10 Hz | 35.59 | 56.99 | 0.51 | Pareto |
| kf | 100 | yes | 16.616 | 39.1 +- 42.4 | -12.3 +- 0.0 @ 0.10 Hz | 45.25 | 88.59 | 0.35 | Pareto |
| kf | 316 | yes | 19.263 | 37.2 +- 6.4 | -15.4 +- 0.0 @ 0.10 Hz | 56.95 | 126.71 | 0.221 | Pareto |
| kf | 1e+03 | yes | 22.356 | 35.5 +- 5.6 | -17.5 +- 0.0 @ 0.10 Hz | 70.03 | 164.64 | 0.129 | Pareto |
| kf | 3.16e+03 | yes | 25.690 | 33.9 +- 4.8 | -18.8 +- 0.0 @ 0.10 Hz | 83.30 | 200.55 | 0.068 | Pareto |
| kf | 1e+04 | yes | 28.311 | 33.1 +- 4.3 | -19.4 +- 0.0 @ 0.10 Hz | 93.57 | 227.95 | 0.0298 | Pareto |
