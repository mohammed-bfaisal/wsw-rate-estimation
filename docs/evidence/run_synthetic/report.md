# Experiment 10: angular rate without a gyro (SYNTHETIC)

**Source: SYNTHETIC.** This result is from a pure-Python simulation; it has not been measured on hardware.
Provenance: seed=8, generator=rateest.e10.synthetic, noise_scale=1.0.

## Method
Roll and pitch come from the accelerometer, yaw from the tilt-compensated magnetometer; the angles are unwrapped and fed, one axis at a time, to a constant-velocity Kalman filter x = [theta, omega], A = [[1, dt], [0, 1]], H = [1, 0], dt from the timestamps, process noise Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]] (white angular acceleration, PSD q in rad^2/s^3). R is the variance of the angle on the first hover (per axis, deg: 0.065, 0.065, 0.583). The estimator never sees the gyro; the reference (analytic truth rate) is used only to score. Euler rates are mapped to body rates with the measured angles.
Data: 4200 samples, median dt 10.0 ms (max 10.0 ms), 0 missing rows, 0 dropped for bad timestamps; labels hover 1600, slow 2000, fast 600, translating (excluded) 0.
Data quality: no data-quality flags (no gaps, no reordering, no NaN rows, no accelerometer spikes, no magnetometer steps).

## Result: the lag-versus-noise trade-off
**[SIMULATED] No q in 15 log-spaced values from 0.001 to 1e+04 gives lag under 30.2 ms and hover noise under 1.22 deg/s simultaneously: the setting that tracks the fast rotation best (q = 3.16) has 6.65 deg/s of hover noise, the one that is best on the slow rotation (q = 0.0316) lags 109.7 ms, and the backward difference has 48.96 deg/s of noise at 7.9 ms lag.**

q was swept over 15 log-spaced values with R fixed. The NIS-consistent tuning (mean normalised innovation squared closest to 1) is q = 0.1 (mean NIS 1.07, outside its 95 % band).

| estimator | q | hover noise (deg/s) | lag (ms) | RMSE slow (deg/s) | RMSE fast (deg/s) |
|---|---|---|---|---|---|
| backward_diff |  | 48.956 | 7.9 | 83.32 | 83.68 |
| centred_diff |  | 24.781 | 0.5 | 40.78 | 41.23 |
| sg_causal |  | 27.798 | 9.1 | 45.53 | 45.62 |
| sg_libsprite |  | 3.127 | 51.2 | 5.98 | 21.73 |
| kf (NIS-consistent) | 0.1 | 1.838 | 79.7 | 3.66 | 32.42 |
| kf (best slow) | 0.0316 | 1.221 | 109.7 | 3.00 | 43.34 |
| kf (best fast) | 3.16 | 6.648 | 30.2 | 11.47 | 17.33 |

![lag vs noise](tradeoff.png)

![rate traces](timeseries.png)

## Why spacecraft carry a gyro
Why real spacecraft carry a rate gyro: a rate obtained by differentiating an attitude angle inherits the angle noise multiplied by sqrt(2)/dt (SIMULATED data, per-sample angle noise held fixed across sample rates; for a real sensor whose noise density is fixed the per-sample noise itself grows with bandwidth, so the growth is steeper). At our dt = 10 ms that gain is 141 per second, so the magnetometer yaw noise of 0.57 deg becomes 81 deg/s of rate noise (measured 80 deg/s on SIMULATED static data) and the accelerometer tilt noise of 0.063 deg becomes 9.0 deg/s (measured 9.0). Sampling faster to reduce lag makes it worse: from 12.5 Hz to 400 Hz the yaw-rate noise grows from 10 to 333 deg/s, while a BNO055-class gyro stays at 0.04-0.20 deg/s over the same range. Filtering (the Kalman filter of this experiment) can only trade that noise for lag, which is the trade-off measured above; a gyro removes the trade-off because it measures the rate itself. This is why attitude-control systems from CubeSats to large observatories carry rate gyros and use vector sensors (sun sensors, magnetometers, star trackers) to correct the gyro's slow drift rather than to supply the rate.

The vector-rate baseline (rate from the change of the measured gravity and magnetic-field directions between consecutive samples, the idea behind generic_adcs AD_rateEst, implemented from first principles in rateest.filters.vector_rate) differentiates directions instead of angles: it has no Euler singularity and no filter state, so it has no lag beyond half a sample but the same 1/dt noise growth; the Kalman filter adds a model (constant rate) and so can trade noise for lag, which the vector baseline cannot.

## Limits
Accelerometer angles are valid only when the specific force is gravity alone; translating samples are excluded by the accelerometer-norm rule. Lag is measured by cross-correlation on the axis with the most motion. Synthetic noise levels are BNO055 datasheet values, not measurements.
