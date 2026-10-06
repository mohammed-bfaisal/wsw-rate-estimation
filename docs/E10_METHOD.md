# E10 method notes

## 1. Angle measurement (task 10.1; `rateest.e10.angles`)

Body frame = BNO055 chip frame FLU (x forward, y left, z up when flat); reference ENU; attitude body -> ENU =
Rz(yaw) Ry(pitch) Rx(roll), the vendored core's ZYX convention (checked against `_core.quat.euler_zyx` on 500
random attitudes to 1e-9 rad in `tests/unit/test_angles.py`).

- roll = atan2(ay, az), pitch = atan2(-ax, sqrt(ay^2 + az^2)) from the accelerometer (specific force, gravity only);
- yaw = atan2(m_h,x, m_h,y) with m_h = Ry(pitch) Rx(roll) m_body (tilt-compensated magnetometer), ENU yaw from east
  counter-clockwise; heading from north = 90 deg - yaw;
- `unwrap` removes +-2 pi jumps (yaw crossing +-180 deg), NaN samples are kept and skipped (property-tested with
  Hypothesis for arbitrary start angle, rate up to 6 rad/s and tilt up to 0.6 rad);
- hard-iron offset (optional, default `auto`): least-squares sphere fit of the log's own magnetometer when it has
  rotation diversity in 3 axes (principal-axis std > 5 uT), circle fit in x-y for a yaw-only rotation, otherwise
  none. It uses the magnetometer only (no gyro);
- alternative angle source `quaternion`: the chip's accel/mag-only fused quaternion (BNO055 M4G mode, which is
  how satsim's e10 scenario runs the chip), sign-canonicalised by the shortest-rotation rule, then unwrapped;
- the filter estimates Euler-angle rates; they are mapped to body rates for comparison with the gyro by the ZYX
  kinematic matrix built from the MEASURED angles (`euler_rates_to_body`).

## 2. Segments and the translation exclusion rule (task 10.1; `rateest.e10.segments`)

The gyro is allowed for LABELLING ONLY: |w| smoothed over 0.5 s -> hover (< 3 dps), slow (< 45 dps), fast
(otherwise); runs shorter than 0.5 s are merged into their neighbour. For twin data (M4G: the gyro registers read
zero) the labels come from the scenario's motion plan instead (`label_from_plan`).

Translation exclusion: the accelerometer angle is valid only when the specific force is gravity alone. A sample
is labelled `translating` and excluded from scoring when the 0.5 s moving average of | |a| - g | exceeds
0.6 m/s^2. Rationale: a horizontal acceleration a_h tilts the apparent vertical by atan(a_h / g) and raises |a|
to sqrt(g^2 + a_h^2); the rule therefore catches a_h above ~3.5 m/s^2 directly and smaller ones partly. It is a
guard, not a guarantee, which is why the experiment uses IN-PLACE rotations (|a| = g throughout when the sensor is
at the rotation centre). Tested on a scripted forward-flight segment (25 deg pitch, 4.6 m/s^2): > 95 % rejected,
hover 0 % rejected.

## 3. The no-gyro-leak invariant

`rateest.e10.pipeline.estimator_view` is the only door from a log into the estimators and copies only
t, accelerometer, magnetometer and quaternion. `tests/unit/test_no_gyro_leak.py`: no estimator function has a gyro
parameter; no estimator module names a gyro column; perturbing gx/gy/gz leaves angles and rate estimates
bit-identical.

## 4. NASA cross-checks (task 10.7)

- **Textbook KF** (`tests/oracle/test_oracle_kalman.py`): a plain matrix implementation with `scipy.linalg.inv`
  and the standard covariance update reproduces `kf_rate_batch` (closed-form 2x2, Joseph update) and
  `KFRateStream` to 1e-11 rad / 1e-9 rad/s.
- **PrognosticsAlgorithmLibrary KalmanFilter.m** (MATLAB read as a spec, ported line by line): with the textbook
  innovation it reproduces our sequences exactly once our filter is started from PAL's first prior
  (x0 = A x_init, P0 = A Q A^T + Q, because PAL initialises P = Q and predicts before its first update). The
  literal port (innovation from the previous posterior) differs and has a larger rate error on the CV model —
  DISCREPANCY E9E10-PAL-KF, re-verified here.
- **generic_adcs AD_rateEst / calc_wmag / calc_wsol** (READ AND CITE ONLY, no licence): implemented from first
  principles in `rateest.filters.vector_rate`. A world-fixed direction seen from the body moves as du/dt = u x w,
  so one vector gives the rate perpendicular to it, w_perp = unit(u_k x u_{k-1}) * angle / dt (the generic_adcs
  single-vector form, sign checked against analytic truth), and two vectors (accelerometer "up" and the
  magnetometer) give the full rate by weighted least squares. **How it differs from the KF:** it differentiates
  directions sample by sample with no motion model and no memory, so, like the backward difference, its noise grows
  as 1/dt and it cannot trade lag for noise except by an ad-hoc moving average (generic_adcs `enable_filter`,
  our `smooth_n`); on the other hand it needs no Euler angles (no gimbal lock, no unwrap) and returns body rates
  directly. The KF instead assumes the rate is nearly constant between samples (CWNA model) and lets q set
  the lag/noise balance explicitly, with a covariance and NIS to check the tuning.
- **OnAIR kalman_plugin** (present locally after PLAN 15): its simdkalman model is transition [[1, 1], [0, 1]]
  and observation [[1, 0]], i.e. our A at dt = 1 sample and our H (`tests/oracle/test_oracle_onair_structure.py`,
  text read; the numerical plugin check is ROOT/tools/nasa_oracles/checks/e10_onair_kalman.py). Differences on
  purpose: dt from timestamps, CWNA Q instead of 0.1 I, R measured, initial state passed explicitly.

## 5. End-to-end run and report (task 10.9)

`rateest run --source {synthetic,satsim,csv:<path>} --out reports/e10` (module `rateest.e10.run`) loads one
dataset, cleans it, runs the 15-value q sweep and writes `report.md` (two pages: source label and provenance,
method, generated headline, compact table of the baselines and the marked KF settings, the Pareto plot, a rate
trace plot, the why-a-gyro paragraph, limits), `tradeoff.{json,md,png}`, `timeseries.png` and `summary.json`
(schema `rateest-run-v1`, the numbers the golden test compares).

Reference and labels per source (the estimator side is always the gyro-free `estimator_view`):

| source | reference rate (scoring only) | labels | source tag |
|---|---|---|---|
| `synthetic` | analytic truth | the generator's motion plan | SYNTHETIC (SIMULATED) |
| `satsim` | truth sidecar `attitude.wx..wz` interpolated to the IMU times (BNO055 in M4G: gyro registers read 0) | the scenario's motion plan (`rate_dps` < 45 slow, else fast) | TWIN |
| `csv:<path>` | gyro columns; if they are all zero and `<file>.truth.json` exists, the truth sidecar | `segment` column, else plan segments in the sidecar, else the gyro/reference rule of 10.1 | sidecar's source, else REAL; a TWIN file becomes REPLAY |

Edge cases (tests/unit/test_run.py): timestamps are sorted and duplicates/NaN dropped (counted); missing
accel/mag rows are bridged by the filter's prediction (baselines give NaN near the gap; the centred
Savitzky-Golay baseline used to crash on a gap near either end: DEFECT-FIX, tests/unit/test_baselines.py::
test_savgol_centred_survives_missing_samples_at_the_edges); uneven dt is used exactly; yaw is unwrapped across
+-180 deg; a flat (stuck) angle would give R = 0, so R is floored at the BNO055 Euler quantisation variance
(1/16 deg)^2 / 12 and the report says "(floored)".

Seeded golden test: `tests/golden/e10_synthetic_seed7.json` holds the summary of `rateest run --source synthetic`
(seed 7); the test compares the generated headline exactly and the marked numbers to 1e-6.

Twin observation (not a defect): in the e10 scenario the BNO055's magnetometer calibration reaches level 3 during
the roll rotation (about t = 38.6 s) and the chip then applies its hard-iron offset, as the real chip does; the
magnetometer output steps by ~15 uT and the measured yaw by ~18 deg, which shows up as one rate spike in every
estimator. On hardware, calibrate the magnetometer (figure-of-eight) before the logged run; see
docs/HARDWARE_DAY_wsw-rate-estimation.md (task 10.11). Since satsim rateest-02 (706bd8a, cf33f01) the headline
twin run uses `scenarios/e10_slow_fast_rotation_magcal.yaml`, where the chip boots calibrated, as an experimenter
who calibrates first would: no step, `quality.mag_step.n = 0`, and the TWIN numbers no longer include the spike.
