# ORACLE_FINDINGS — wsw-rate-estimation

## E10-LIBSPRITE-SAVGOL (MINOR, naming) — nasa/libSPRITE@b49683d util/Smooth.cpp::savgol_cubic_dx
- The function is documented as the Savitzky-Golay first derivative of a CUBIC fit, but its weights are
  i / sum(i^2) over the window, which is the derivative of a LINEAR (equivalently quadratic) least-squares fit.
- Evidence: `tests/oracle/test_oracle_savgol.py` — our port reproduces libSPRITE's own reference vectors
  (util/savgoltest.csv, 3 000+ windows, half-window 2..12) to < 1e-9 relative, and those vectors equal
  scipy `savgol_coeffs(w, 2, deriv=1)` but differ from polyorder 3 by more than 1 unit.
- Also: the derivative is per SAMPLE (no dt), and for 2-4 points it returns (newest - oldest) / 2 whatever the
  count (a true two-point slope would divide by 1).
- Consequence for E10: our "true cubic" Savitzky-Golay baselines use scipy (`savgol_centred`, `savgol_causal`);
  the libSPRITE-faithful version is kept as a separate baseline (`savgol_libsprite`), labelled as a linear-fit slope.
- The licence file is NOSA 1.3 (license.pdf), not "NASA Public License v1" as the plan said.

## E9E10-PAL-KF (DISCREPANCY, from tools/nasa_oracles, re-verified here in task 10.7)
- nasa/PrognosticsAlgorithmLibrary MATLAB/+Observers/KalmanFilter.m `estimate()` forms the innovation from the
  previous posterior, `zk = z - (C*KF.x + D*u)`, instead of from the prediction `C*xkk1`. Exact only when A = I.
- Re-verified in `tests/oracle/test_oracle_kalman.py`: the literal port differs from the textbook one by > 1e-3 and
  has a larger rate RMSE on a sine + ramp; with the one-line fix PAL equals our filter to 1e-11. Also note PAL
  initialises P = Q (not a user P0), so its first gain is small.

## E10-ONAIR-KALMAN (from tools/nasa_oracles, MINOR)
- OnAIR kalman_plugin discards its initial value (simdkalman default x0 = 0, P0 = 25 I is used). Our filter takes
  x0 and P0 explicitly (default x0 = [first sample, 0]).

## E10-42-UDTIME (DISCREPANCY) — nasa-itc/42@edc7457 Kit/Source/fswkit.c::UDTimeUpdate (and Development/CTRLKIT.FOR)
- The U-D time update (Bierman 1977 p. 132-133) does not propagate the covariance: U D U^T after the call is not
  Phi P Phi^T + G Q G^T (error 0.02 on a 2x2 test with entries ~0.5).
- Two causes, found by porting both versions from reading: (1) the C translation loads the column into the work
  array D with `for(i=0;i<j;i++)` where the Fortran original has `do i=1,j`, so D(j) (the old diagonal) is never
  loaded; (2) both versions finish without copying the new D (`Uaug[j][j]`) back to U's diagonal.
- The state propagation x = Phi x + Gam y is correct; UDUFactor and UDMeasUpdate are correct.
- The routine is not called anywhere in 42 (grep), so 42's simulations are not affected.
- Evidence: tests/oracle/test_oracle_42_ud.py (literal port fails; with the two lines restored the U-D filter
  equals our kf_rate_batch(kind="diag") to 1e-10 rad / 1e-8 rad/s on uneven timestamps).
- 42's routine also takes only the diagonal of gam with a diagonal Rw, so it can represent our diagonal Q but
  not the full CWNA Q without first factorising Q (Q = L diag L^T, gam = L).

## E10-42-SPINNER (INFO) — nasa-itc/42@edc7457 Source/42fsw.c::SpinnerFSW
- 42's spin-stabilised controller estimates its spin rate WITHOUT the gyro (the gyro line is commented out):
  w = (B1 Bold2 - B2 Bold1) / DT from the normalised transverse magnetometer field; this is sin(w dt) / dt, so it
  under-reads by (w dt)^2 / 6. Same family as our vector-rate baseline; tests/oracle/test_oracle_42_spinner.py.
