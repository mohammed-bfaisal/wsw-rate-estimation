# E10 synthetic sanity checks (SIMULATED)

Kalman q = 1 rad^2/s^3, 8 noise seeds per case, yaw angle from the magnetometer (noise 0.577 deg), 100 Hz; steady-state -3 dB rate bandwidth 5.04 Hz.

| case | q | n_seeds | angle_noise_deg | noise_theory_dps | noise_measured_dps | mean_curve_noise_dps | rmse_theory_dps | rmse_measured_dps | gain_theory | phase_lag_theory_ms | bias_theory_dps | bias_measured_dps | rise_theory_s | rise_measured_s | delay50_theory_s | delay50_measured_s | overshoot_theory | lag_theory_s | lag_measured_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sine 0.1 Hz | 1 | 8 | 0.5767 | 6.043 | 6.186 | 2.136 | 6.044 | 6.069 | 1 | 40.24 |  |  |  |  |  |  |  |  |  |
| sine 0.5 Hz | 1 | 8 | 0.5733 | 6.034 | 5.993 | 2.133 | 6.655 | 6.723 | 1 | 40.26 |  |  |  |  |  |  |  |  |  |
| sine 2 Hz | 1 | 8 | 0.5733 | 6.034 | 5.993 | 2.133 | 46.73 | 46.6 | 0.9884 | 42.22 |  |  |  |  |  |  |  |  |  |
| constant 30 dps | 1 | 8 | 0.5712 | 6.028 | 6.049 | 2.131 |  |  |  |  | 0 | -0.04638 |  |  |  |  |  |  |  |
| step 0->40 dps | 1 | 8 | 0.5712 | 6.028 | 6.049 | 2.131 |  |  |  |  |  |  | 0.06735 | 0.07644 | 0.04055 | 0.03908 | 0.04327 |  |  |
| ramp 10 dps/s | 1 | 8 | 0.5735 | 6.034 | 6.179 | 2.133 |  |  |  |  |  |  |  |  |  |  |  | 0.04012 | 0.04213 |
