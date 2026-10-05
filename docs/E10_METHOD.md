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
