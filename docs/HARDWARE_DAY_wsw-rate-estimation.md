# Hardware day: Experiment 10 on the real BNO055 (PLAN_00 Appendix T6)

Everything in this repository so far is SIMULATED (pure-Python generator) or TWIN (satsim). This page is the
order of work when a real BNO055 on a Pi is available. Commands are run from the repository root with
`PYTHONPATH=..\wsw-satsim\src` (satsim provides the HAL drivers; the E10 code itself needs no satsim).

## Steps

1. **Switch the driver (one line).** In `config/site.yaml` set `devices.imu.driver: real` (bus 1, address 0x28 or
   0x29). Keep `mode: M4G`: the chip then fuses accelerometer and magnetometer WITHOUT the gyro, and the gyro is
   still readable as the reference channel (it is never given to the estimator).
2. **Conformance.** `python -m satsim conformance imu --driver real --site config/site.yaml` and keep the scorecard
   next to the twin one (`docs/evidence/conformance_bno055_twin.md`). Record the basis: `calibrated-on-real-trace`
   only after step 6.
3. **Calibrate the magnetometer before logging.** Move the board in a figure of eight until `cal_mag = 3`
   (register 0x35). On the twin the chip reached magnetometer calibration level 3 in the middle of the roll
   rotation and applied its hard-iron offset there (a ~15 uT step at 38.6 s, flagged by
   `rateest.e10.quality`); on hardware do it first so the logged run has no such step.
4. **Record the E10 protocol** (hover, slow in-place rotation, hover, fast in-place rotation, hover; rotate about
   the sensor, do not translate) at 100 Hz with the gyro registers included, using the same recorder as the twin:
   `rateest._core.data.satsim_loader.connect_imu("config/site.yaml", driver="real")` + `record_device(...)`, then
   `save_csv(...)`. Keep the first 5 s still: R is taken from it.
5. **Run the headline with `source: REAL`.**
   `rateest run --source csv:data/real_e10.csv --out reports/e10_real` (a CSV with no sidecar is REAL; the gyro
   columns become the reference). Then, for the twin side, `rateest run --source satsim --out reports/e10_twin`.
6. **Compare.** `python scripts/twin_vs_real.py reports/e10_twin reports/e10_real` prints
   `quantity | twin | real | ratio | verdict` (NOT MEASURED where a value is missing).
7. **Re-tune on the measured profile.** `python -m satsim calibrate-from-trace ...` on the real trace to fit the
   noise knobs, then `rateest twin sweep` with that profile, and choose q again by the worst case.

## The five things most likely to differ, and what to do

| # | what | why it matters for E10 | what to do |
|---|---|---|---|
| 1 | magnetometer noise and local disturbances (desk steel, motors, cables) | the yaw angle noise sets R and the noise of every gyro-less rate (one-knob sweep: mag noise x4 -> RMSE +53 % on the calibrated-boot scenario, +23 % before rateest-02) | calibrate (step 3), keep 0.5 m from steel; check `quality.mag_step`; compare yaw angle noise in step 6 |
| 2 | translation during the "in-place" rotation | the accelerometer tilt then includes horizontal acceleration | rotate about the sensor; the translation rule excludes `| |a| - g | > 0.6 m/s^2`; check the translating count in the report |
| 3 | timing: real I2C sampling jitter and dropped reads | dt enters A and Q; gaps are bridged by prediction | the filter uses the timestamps; the report lists gaps and dt spread |
| 4 | the chip's own M4G fusion (if `--angles quaternion` is used) | its internal filtering adds lag that the twin models only approximately | use the default accel/mag angles for the headline; compare both on the real log |
| 5 | gyro reference bias and scale | the reference is the real gyro, with a bias of ~0.1-0.3 deg/s | subtract the hover mean of the gyro before scoring if its bias is comparable to the slow-rotation RMSE |

The twin's numbers are datasheet-level (satsim profiles `nominal`, `quiet`, `harsh`, `worst`); nothing on this
page has been measured. **NOT MEASURED** until step 5 has been run on hardware.
