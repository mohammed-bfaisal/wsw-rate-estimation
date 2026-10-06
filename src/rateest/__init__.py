"""wsw-rate-estimation (package ``rateest``): WSW 2026 Experiment 10.

Angular rate from accelerometer/magnetometer-derived angle ONLY (no gyro input) with a 2-state constant-velocity
Kalman filter, compared with the gyro's direct rate measurement, which is withheld as ground truth.

Subpackages: ``filters`` (the estimator and baselines), ``e10`` (angle measurement, segmentation, metrics, the
trade-off sweep, synthetic truth, report), ``_core`` (vendored from wsw-body-to-ned; never edit here).
"""

__version__ = "0.1.0"
