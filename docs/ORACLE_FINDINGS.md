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
