# Why spacecraft carry a gyro (SIMULATED)

Why real spacecraft carry a rate gyro: a rate obtained by differentiating an attitude angle inherits the angle noise multiplied by sqrt(2)/dt (SIMULATED data, per-sample angle noise held fixed across sample rates; for a real sensor whose noise density is fixed the per-sample noise itself grows with bandwidth, so the growth is steeper). At our dt = 10 ms that gain is 141 per second, so the magnetometer yaw noise of 0.57 deg becomes 81 deg/s of rate noise (measured 80 deg/s on SIMULATED static data) and the accelerometer tilt noise of 0.063 deg becomes 9.0 deg/s (measured 9.0). Sampling faster to reduce lag makes it worse: from 12.5 Hz to 400 Hz the yaw-rate noise grows from 10 to 333 deg/s, while a BNO055-class gyro stays at 0.04-0.20 deg/s over the same range. Filtering (the Kalman filter of this experiment) can only trade that noise for lag, which is the trade-off measured above; a gyro removes the trade-off because it measures the rate itself. This is why attitude-control systems from CubeSats to large observatories carry rate gyros and use vector sensors (sun sensors, magnetometers, star trackers) to correct the gyro's slow drift rather than to supply the rate.

| rate_hz | dt_s | yaw_angle_noise_deg | yaw_bd_theory_dps | yaw_bd_measured_dps | yaw_kf_theory_dps | yaw_kf_measured_dps | roll_angle_noise_deg | roll_bd_theory_dps | roll_bd_measured_dps | roll_kf_theory_dps | roll_kf_measured_dps | noise_gain_theory | gyro_noise_dps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 12.5 | 0.08 | 0.5525 | 9.767 | 9.566 | 6.909 | 6.882 | 0.06074 | 1.074 | 1.102 | 1.543 | 1.609 | 17.68 | 0.035 |
| 25 | 0.04 | 0.5758 | 20.36 | 20.67 | 6.959 | 7.044 | 0.06288 | 2.223 | 2.264 | 2.693 | 2.754 | 35.36 | 0.0495 |
| 50 | 0.02 | 0.5699 | 40.3 | 39.83 | 6.518 | 6.664 | 0.06164 | 4.358 | 4.361 | 3.301 | 3.292 | 70.71 | 0.07 |
| 100 | 0.01 | 0.5693 | 80.52 | 80.08 | 6.023 | 5.912 | 0.06338 | 8.963 | 9.045 | 3.353 | 3.331 | 141.4 | 0.09899 |
| 200 | 0.005 | 0.5758 | 162.9 | 162.9 | 5.554 | 5.552 | 0.06318 | 17.87 | 17.84 | 3.157 | 3.154 | 282.8 | 0.14 |
| 400 | 0.0025 | 0.5812 | 328.8 | 333.1 | 5.11 | 4.981 | 0.06287 | 35.56 | 35.71 | 2.918 | 2.942 | 565.7 | 0.198 |
