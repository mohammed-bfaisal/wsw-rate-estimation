# Satsim connection and twin tuning (task 10.11; PLAN_00 Appendix T1-T10)

No hardware exists yet. The satsim twin serves the BNO055 through the same register interface the real chip has,
so this repo's code runs unchanged on hardware day (docs/HARDWARE_DAY_wsw-rate-estimation.md). Everything below
that comes from the twin is labelled TWIN: **This result is from the digital twin; it has not been measured on
hardware.**

| rule | how this repo meets it | evidence |
|---|---|---|
| T1 contract only | ports from `config/satsim_endpoints.json` (`python -m satsim endpoints --write config/satsim_endpoints.json`), never hard-coded (`satsim_loader.endpoint`, `site_with_endpoints`); devices through `satsim_client.kit.connect("imu")` + `config/site.yaml` (`driver: twin | replay | real`, one line; mode M4G); satsim import optional (lazy; satsim tests skip with `satsim not installed`) | `tests/integration/test_twin_connection.py::test_endpoints_come_from_the_file`; HAL replay driver read 50 samples from `reports/e10_trace.satsim` with only `driver="replay"` changed |
| T2 inject the clock | the estimator, baselines, angles, quality flags and metrics work on logged timestamps and never import `time`/`datetime`; recording uses the HAL/twin clock (event clock in process) | `tests/unit/test_twin_rules.py::test_algorithm_is_clock_free` |
| T3 provenance on every number | `source` TWIN / REPLAY / REAL / SYNTHETIC on every dataset, `summary.json`, `report.md`, table and figure title; TWIN carries satsim commit, scenario, seed, profile and chip mode; a TWIN file read back is REPLAY; one source per report | `tests/unit/test_twin_rules.py::test_report_names_the_source_of_the_dataset`, `tests/integration/test_twin_connection.py::test_twin_run_is_tagged_twin` |
| T4 conformance first | `python -m satsim conformance imu --driver twin --inproc --site config/site.yaml`: protocol, units, statistics, timing, physics 100; faults 50 in M4G because the HAL flags the constant-zero gyro of M4G as stuck (NDOF: 100 everywhere); after satsim DEFECT-FIX 7818249 (rateest-03) M4G scores faults 100 too. Basis: register map oracle-verified (satsim SCORECARD), noise datasheet-level, not calibrated on a real trace | `docs/evidence/conformance_bno055_twin_m4g.md`, `..._ndof.md`; request rateest-03 |
| T5 twin sensitivity | `rateest twin sweep`: 4 profiles x 3 seeds; q chosen by the WORST case; profile-mismatch result; one-knob x4 | `docs/evidence/twin/twin_sensitivity.md`, `twin_one_knob.md`; reduced sweep test |
| T6 hardware day | `docs/HARDWARE_DAY_wsw-rate-estimation.md`; `scripts/twin_vs_real.py` prints `quantity | twin | real | ratio | verdict` with NOT MEASURED | `test_twin_vs_real_table` |
| T7 replay without satsim | golden set `tests/data/golden_e10/` (489 KiB, 100 Hz, 4135 samples, recorded from the twin by `scripts/make_golden.py`, sha256 in dataset.json, truth sidecar reduced to t, wx, wy, wz); `rateest run --source csv:tests/data/golden_e10/log.csv` runs offline and is tagged REPLAY | `test_golden_dataset_integrity_and_size`, `test_golden_replay_offline` |
| T8 fault rehearsal | the six E10 faults of satsim docs/FAULTS_BY_EXPERIMENT.md, one at a time: no crash, each detected by `rateest.e10.quality`, honest degraded numbers | `docs/evidence/twin/twin_faults.md`, `test_fault_rehearsal_reduced` |
| T9 circularity | see below | this page, the report |
| T10 truth sidecars | the truth sidecar is read only by `rateest.e10.run` / `twin` (scoring); the estimator modules (filters, angles, pipeline, quality) are checked by a test that fails if they import satsim or scoring modules or mention truth | `tests/unit/test_twin_rules.py::test_algorithm_module_does_not_touch_truth` |

`rateest.satsim_seam.probe(twin)` exists for satsim's all-repos check (row E10): read-only register read of the
given twin plus a private 31 s e10 run that must show the trade-off; `tests/integration/test_twin_connection.py::
test_seam_probe_passes_on_leo_and_tabletop_twins` and `test_satsim_all_repos_row_e10_passes`.

## Twin sensitivity (T5), from docs/evidence/twin/

Regenerated 2026-10-06 on scenarios/e10_slow_fast_rotation_magcal.yaml (chip boots calibrated, rateest-02): no
mid-run magnetometer step, so these numbers no longer include the calibration spike.

- The overall RMSE (slow plus fast segments) is minimised by a small q on every profile; the worst-case rule, the
  median rule and nominal-only tuning all pick q = 0.0316 rad^2/s^3 over 12 runs (before rateest-02 the spike
  pulled the worst-case rule to 0.01). Tuning on nominal and evaluating on worst changes the RMSE by +0.0 %: the
  choice of q is robust to the profile, because the overall RMSE is dominated by the 18 s slow rotation. The
  trade-off itself (fast tracking needs a large q, a clean signal a small q) holds on every profile.
- What the result depends on (one knob x4, q = 1): magnetometer noise +53 % RMSE (yaw angle noise sets R and the
  rate noise); accelerometer noise +9 %; magnetometer hard iron -0.2 % (calibrated chip: the offset is removed;
  before rateest-02 this read -25 % because the knob moved the calibration step). Gyro noise and gyro bias change
  NOTHING (0.0 %), as they must: the estimator never sees the gyro and the reference is the truth sidecar.
- Angle noise scales with the profile as expected: yaw 0.27 / 0.53 / 0.99 / 1.99 deg (quiet / nominal / harsh /
  worst), backward-difference hover noise 11 / 22 / 41 / 78 deg/s.

## Fault rehearsal (T8)

All six faults ran without a crash and with a finite estimate. Each is detected: `imu_drop` (72 timestamp gaps),
`imu_delay` (one 4-sample gap at onset), `imu_reorder` (149 reordered timestamps, sorted before filtering),
`bus_nack` (45 NaN rows, bridged by the filter's prediction), `imu_mag_disturbance` (magnetometer steps at 12.01 s
and 16.01 s; the yaw is wrong while it lasts and the RMSE rises from 11.75 to 49.74 deg/s (magcal scenario; 15.5 to 50.7 before rateest-02), which is reported, not
hidden), `imu_accel_spike` (30 samples with the accelerometer norm off; excluded from scoring by the translation
rule; RMSE unchanged). Limitation: our recorder reads the register block when the twin publishes a sample, so an
`imu_delay` shows as a gap and stale-by-design registers are not distinguishable from fresh ones; on hardware the
same holds for any read-time delay.

## T9 circularity statement

The twin's BNO055 register map was verified against the Adafruit driver, not against this repo, so register
decoding agreement is independent. The angle measurement (accelerometer tilt, tilt-compensated magnetometer yaw)
is computed by this repo from raw accelerometer and magnetometer registers, and the reference rate is the twin's
own body rate from its motion model, so the E10 errors are not circular in the sense of E4/E6: they compare our
estimate with an independent kinematic truth. What IS twin-specific is the noise: the size of the lag-versus-noise
trade-off is set by the twin's datasheet-level magnetometer and accelerometer noise models and by its calibration
behaviour, which are not measured on a real part. The existence of the trade-off follows from the filter theory
(task 10.6) and holds on every profile; its numbers must be re-measured on hardware.

## Shims and requests

- rateest-01 SATISFIED (e10 scenario with truth sidecar exists; no shim).
- rateest-02 OPEN: mid-run magnetometer calibration step; shim = detection and reporting, numbers include it.
  DONE (satsim 706bd8a, cf33f01): the twin runs now use e10_slow_fast_rotation_magcal (chip boots calibrated);
  mag_step n = 0; run_twin and twin/ evidence regenerated. The detector stays as a plain quality check.
- rateest-03 OPEN: HAL stuck-gyro flag in M4G (conformance faults 50); no effect on E10 numbers.
  DONE (satsim DEFECT-FIX 7818249): M4G conformance re-run 2026-10-06 scores faults 100, overall PASS.
