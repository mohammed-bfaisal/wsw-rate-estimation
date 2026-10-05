# Experiment 10: angular rate without a gyro (REPLAY)

**Source: REPLAY.** This result is a replay of a recorded dataset; its origin is given in the provenance line.
Provenance: scenario=e10_slow_fast_rotation, seed=101, profile=nominal, satsim_commit=33b1c46ae9c0d620087e1812ad7849d4a0ca5567, chip_mode=M4G, file=tests/data/golden_e10/log.csv, sha256=71e2ebdddf9f4102dc555cb876b5a442fbdc6aa9714349fca0fcb0240f6f1bd3, recorded_source=TWIN.

## Method
Roll and pitch come from the accelerometer, yaw from the tilt-compensated magnetometer; the angles are unwrapped and fed, one axis at a time, to a constant-velocity Kalman filter x = [theta, omega], A = [[1, dt], [0, 1]], H = [1, 0], dt from the timestamps, process noise Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]] (white angular acceleration, PSD q in rad^2/s^3). R is the variance of the angle on the first hover (per axis, deg: 0.061, 0.061, 0.578). The estimator never sees the gyro; the reference (truth sidecar body rate (satsim-truth-v1)) is used only to score. Euler rates are mapped to body rates with the measured angles.
Data: 4135 samples, median dt 10.0 ms (max 10.0 ms), 0 missing rows, 0 dropped for bad timestamps; labels hover 1335, slow 2400, fast 400, translating (excluded) 0.
Data quality: 1 magnetometer steps > 8 uT (at 38.56 s).

## Result: the lag-versus-noise trade-off
**[REPLAY] No q in 15 log-spaced values from 0.001 to 1e+04 gives lag under 94.1 ms and hover noise under 0.51 deg/s simultaneously: the setting that tracks the fast rotation best (q = 0.1) has 3.09 deg/s of hover noise, the one that is best on the slow rotation (q = 0.001) lags 255.8 ms, and the backward difference has 22.87 deg/s of noise at 34.8 ms lag.**

q was swept over 15 log-spaced values with R fixed. The NIS-consistent tuning (mean normalised innovation squared closest to 1) is q = 1 (mean NIS 0.99, inside its 95 % band).

| estimator | q | hover noise (deg/s) | lag (ms) | RMSE slow (deg/s) | RMSE fast (deg/s) |
|---|---|---|---|---|---|
| backward_diff |  | 22.874 | 34.8 | 75.43 | 181.89 |
| centred_diff |  | 15.716 | 28.2 | 49.62 | 112.65 |
| sg_causal |  | 25.952 | 39.5 | 62.44 | 63.52 |
| sg_libsprite |  | 5.663 | 62.1 | 16.58 | 15.09 |
| kf (NIS-consistent) | 1 | 6.279 | 52.9 | 17.40 | 16.83 |
| kf (best slow) | 0.001 | 0.510 | 255.8 | 5.43 | 19.99 |
| kf (best fast) | 0.1 | 3.088 | 94.1 | 11.32 | 13.62 |

![lag vs noise](tradeoff.png)

![rate traces](timeseries.png)

## Why spacecraft carry a gyro
Why real spacecraft carry a rate gyro: a rate obtained by differentiating an attitude angle inherits the angle noise multiplied by sqrt(2)/dt (SIMULATED data, per-sample angle noise held fixed across sample rates; for a real sensor whose noise density is fixed the per-sample noise itself grows with bandwidth, so the growth is steeper). At our dt = 10 ms that gain is 141 per second, so the magnetometer yaw noise of 0.57 deg becomes 81 deg/s of rate noise (measured 80 deg/s on SIMULATED static data) and the accelerometer tilt noise of 0.063 deg becomes 9.0 deg/s (measured 9.0). Sampling faster to reduce lag makes it worse: from 12.5 Hz to 400 Hz the yaw-rate noise grows from 10 to 333 deg/s, while a BNO055-class gyro stays at 0.04-0.20 deg/s over the same range. Filtering (the Kalman filter of this experiment) can only trade that noise for lag, which is the trade-off measured above; a gyro removes the trade-off because it measures the rate itself. This is why attitude-control systems from CubeSats to large observatories carry rate gyros and use vector sensors (sun sensors, magnetometers, star trackers) to correct the gyro's slow drift rather than to supply the rate.

The vector-rate baseline (rate from the change of the measured gravity and magnetic-field directions between consecutive samples, the idea behind generic_adcs AD_rateEst, implemented from first principles in rateest.filters.vector_rate) differentiates directions instead of angles: it has no Euler singularity and no filter state, so it has no lag beyond half a sample but the same 1/dt noise growth; the Kalman filter adds a model (constant rate) and so can trade noise for lag, which the vector baseline cannot.

## Limits
Accelerometer angles are valid only when the specific force is gravity alone; translating samples are excluded by the accelerometer-norm rule. Lag is measured by cross-correlation on the axis with the most motion. 
