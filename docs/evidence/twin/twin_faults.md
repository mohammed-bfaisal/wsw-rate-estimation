# E10 fault rehearsal (TWIN)

**This result is from the digital twin; it has not been measured on hardware.**

Scenario e10_slow_fast_rotation_magcal (seed 101), one satsim fault at a time (satsim docs/FAULTS_BY_EXPERIMENT.md row E10); Kalman q = 1 rad^2/s^3; RMSE of the body-rate vector against the truth sidecar over the slow and fast segments.

| fault | when | crashed | detected by (quality flags) | RMSE clean -> fault (deg/s) | fast RMSE clean -> fault |
|---|---|---|---|---|---|
| imu_drop | 26.5-29.5 s | no | 72 timestamp gaps (~162 samples missing) | 11.75 -> 11.63 | 16.63 -> 18.61 |
| imu_delay | 26.5-29.5 s | no | 1 timestamp gaps (~4 samples missing) | 11.75 -> 11.98 | 16.63 -> 18.63 |
| imu_reorder | 26.5-29.5 s | no | 1 timestamp gaps (~1 samples missing); 149 reordered and 0 duplicate timestamps | 11.75 -> 11.80 | 16.63 -> 16.98 |
| bus_nack | 26.5-27.5 s | no | 45 rows with NaN accelerometer/magnetometer | 11.75 -> 11.75 | 16.63 -> 17.16 |
| imu_mag_disturbance | 12-16 s | no | 2 magnetometer steps > 8 uT (at 12.01 s, 16.01 s) | 11.75 -> 49.74 | 16.63 -> 18.12 |
| imu_accel_spike | 27-27.3 s | no | accelerometer norm off by > 3 m/s^2 in 30 samples (at 27.01-27.3 s) | 11.75 -> 11.75 | 16.63 -> 16.65 |
