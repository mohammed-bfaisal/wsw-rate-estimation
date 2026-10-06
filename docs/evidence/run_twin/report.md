# Experiment 10: angular rate without a gyro (TWIN)

**Source: TWIN.** This result is from the digital twin; it has not been measured on hardware.
Provenance: scenario=e10_slow_fast_rotation_magcal, seed=101, profile=nominal, satsim_commit=efa026840d4685bdfb8d0516fd6452d2ce79a1f2, chip_mode=M4G.

## Method
Roll and pitch come from the accelerometer, yaw from the tilt-compensated magnetometer; the angles are unwrapped and fed, one axis at a time, to a constant-velocity Kalman filter x = [theta, omega], A = [[1, dt], [0, 1]], H = [1, 0], dt from the timestamps, process noise Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]] (white angular acceleration, PSD q in rad^2/s^3). R is the variance of the angle on the first hover (per axis, deg: 0.061, 0.061, 0.584). The estimator never sees the gyro; the reference (satsim truth sidecar body rate (satsim-truth-v1)) is used only to score. Euler rates are mapped to body rates with the measured angles.
Data: 4135 samples, median dt 10.0 ms (max 10.0 ms), 0 missing rows, 0 dropped for bad timestamps; labels hover 1335, slow 2400, fast 400, translating (excluded) 0.
Data quality: no data-quality flags (no gaps, no reordering, no NaN rows, no accelerometer spikes, no magnetometer steps).

## Result: the lag-versus-noise trade-off
**[TWIN] No q in 15 log-spaced values from 0.001 to 1e+04 gives lag under 94.8 ms and hover noise under 0.51 deg/s simultaneously: the setting that tracks the fast rotation best (q = 0.1) has 3.10 deg/s of hover noise, the one that is best on the slow rotation (q = 0.001) lags 258.0 ms, and the backward difference has 23.15 deg/s of noise at 34.8 ms lag.**

q was swept over 15 log-spaced values with R fixed. The NIS-consistent tuning (mean normalised innovation squared closest to 1) is q = 0.316 (mean NIS 0.99, inside its 95 % band).

| estimator | q | hover noise (deg/s) | lag (ms) | RMSE slow (deg/s) | RMSE fast (deg/s) |
|---|---|---|---|---|---|
| backward_diff |  | 23.150 | 34.8 | 65.84 | 181.82 |
| centred_diff |  | 15.900 | 28.2 | 41.68 | 112.62 |
| sg_causal |  | 26.211 | 39.4 | 45.40 | 63.50 |
| sg_libsprite |  | 5.734 | 62.2 | 9.77 | 14.95 |
| kf (NIS-consistent) | 0.316 | 4.547 | 69.2 | 7.67 | 13.89 |
| kf (best slow) | 0.001 | 0.506 | 258.0 | 2.42 | 19.86 |
| kf (best fast) | 0.1 | 3.102 | 94.8 | 5.33 | 13.45 |

![lag vs noise](tradeoff.png)

![rate traces](timeseries.png)

## Why spacecraft carry a gyro
Why real spacecraft carry a rate gyro: a rate obtained by differentiating an attitude angle inherits the angle noise multiplied by sqrt(2)/dt (SIMULATED data, per-sample angle noise held fixed across sample rates; for a real sensor whose noise density is fixed the per-sample noise itself grows with bandwidth, so the growth is steeper). At our dt = 10 ms that gain is 141 per second, so the magnetometer yaw noise of 0.57 deg becomes 81 deg/s of rate noise (measured 80 deg/s on SIMULATED static data) and the accelerometer tilt noise of 0.063 deg becomes 9.0 deg/s (measured 9.0). Sampling faster to reduce lag makes it worse: from 12.5 Hz to 400 Hz the yaw-rate noise grows from 10 to 333 deg/s, while a BNO055-class gyro stays at 0.04-0.20 deg/s over the same range. Filtering (the Kalman filter of this experiment) can only trade that noise for lag, which is the trade-off measured above; a gyro removes the trade-off because it measures the rate itself. This is why attitude-control systems from CubeSats to large observatories carry rate gyros and use vector sensors (sun sensors, magnetometers, star trackers) to correct the gyro's slow drift rather than to supply the rate.

The vector-rate baseline (rate from the change of the measured gravity and magnetic-field directions between consecutive samples, the idea behind generic_adcs AD_rateEst, implemented from first principles in rateest.filters.vector_rate) differentiates directions instead of angles: it has no Euler singularity and no filter state, so it has no lag beyond half a sample but the same 1/dt noise growth; the Kalman filter adds a model (constant rate) and so can trade noise for lag, which the vector baseline cannot.

## Limits
Accelerometer angles are valid only when the specific force is gravity alone; translating samples are excluded by the accelerometer-norm rule. Lag is measured by cross-correlation on the axis with the most motion. Numbers from the twin depend on the twin's sensor noise model (see the profile sweep of task 10.11); they are not hardware measurements.
