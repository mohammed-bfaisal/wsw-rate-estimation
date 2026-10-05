"""Steady-state theory of the constant-velocity rate filter (task 10.6) and the synthetic sanity checks.

With constant dt the gain converges to K = P H^T (H P H^T + R)^-1 where P (the PREDICTED covariance) solves the
discrete algebraic Riccati equation of the filter, P = A P A^T - A P H^T (H P H^T + R)^-1 H P A^T + Q. scipy's
``solve_discrete_are(a, b, q, r)`` solves the CONTROL form X = a^T X a - a^T X b (r + b^T X b)^-1 b^T X a + q,
so the filter form needs a = A^T and b = H^T (the transposition trap named in the plan's failure modes).

The steady-state filter is linear time-invariant: x[k] = F x[k-1] + K z[k] with F = (I - K H) A. Hence

* frequency response angle -> rate estimate: H_w(e^{jW}) = e2^T (I - F e^{-jW})^-1 K, W = 2 pi f dt; for an angle
  theta(t) = Th sin(2 pi f t) the rate error amplitude is |H_w - j 2 pi f| Th;
* white angle noise of variance r gives a rate-noise variance Sigma[1, 1] with Sigma = F Sigma F^T + K K^T r
  (discrete Lyapunov equation);
* for a constant angular acceleration a (rate ramp) the steady error e = (I - (I - KH) A)^-1 (I - KH) d with
  d = [a dt^2 / 2, a dt]; the rate lag (in time) is e[1] / a;
* for a constant rate the steady error is zero (the CV model follows a ramp in angle exactly).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..filters.kf_rate import kf_rate_batch, process_noise


def matrices(dt: float):
    return np.array([[1.0, dt], [0.0, 1.0]]), np.array([[1.0, 0.0]])


def dare_gain(q: float, r: float, dt: float, kind: str = "cwna") -> dict[str, np.ndarray]:
    """Steady-state predicted covariance and gain from scipy.linalg.solve_discrete_are (filter form)."""
    from scipy.linalg import solve_discrete_are

    A, H = matrices(dt)
    Qm = process_noise(q, dt, kind)
    P = solve_discrete_are(A.T, H.T, Qm, np.array([[r]]))
    K = P @ H.T / float((H @ P @ H.T)[0, 0] + r)
    return {"P_pred": P, "K": K.reshape(2)}


def closed_loop(q: float, r: float, dt: float, kind: str = "cwna") -> tuple[np.ndarray, np.ndarray]:
    A, H = matrices(dt)
    K = dare_gain(q, r, dt, kind)["K"].reshape(2, 1)
    return (np.eye(2) - K @ H) @ A, K


def rate_frequency_response(f_hz, q: float, r: float, dt: float, kind: str = "cwna") -> np.ndarray:
    """Complex gain from angle to the rate estimate at frequency f (rad/s per rad)."""
    F, K = closed_loop(q, r, dt, kind)
    out = []
    for f in np.atleast_1d(np.asarray(f_hz, float)):
        zinv = np.exp(-1j * 2 * np.pi * f * dt)
        out.append((np.linalg.solve(np.eye(2) - F * zinv, K))[1, 0])
    return np.array(out)


def rate_noise_std(q: float, r: float, dt: float, kind: str = "cwna") -> float:
    """Std (rad/s) of the steady-state rate estimate for white angle noise of variance r."""
    from scipy.linalg import solve_discrete_lyapunov

    F, K = closed_loop(q, r, dt, kind)
    S = solve_discrete_lyapunov(F, K @ K.T * r)
    return float(np.sqrt(S[1, 1]))


def ramp_rate_lag_s(q: float, r: float, dt: float, kind: str = "cwna") -> float:
    """Steady time lag (s) of the rate estimate when the true rate ramps at constant angular acceleration."""
    A, H = matrices(dt)
    K = dare_gain(q, r, dt, kind)["K"].reshape(2, 1)
    IKH = np.eye(2) - K @ H
    d = np.array([0.5 * dt * dt, dt])            # per unit acceleration
    e = np.linalg.solve(np.eye(2) - IKH @ A, IKH @ d)
    return float(e[1])                           # rate error / a = time lag


def bandwidth_hz(q: float, r: float, dt: float, kind: str = "cwna") -> float:
    """-3 dB frequency of |H_w / (j 2 pi f)| (where the rate estimate's magnitude falls to 1/sqrt(2) of truth)."""
    f = np.logspace(-3, np.log10(0.5 / dt), 2000)
    g = np.abs(rate_frequency_response(f, q, r, dt, kind) / (1j * 2 * np.pi * f))
    below = np.flatnonzero(g < 1 / np.sqrt(2))
    return float(f[below[0]]) if len(below) else float(0.5 / dt)


def backward_difference_noise_gain(dt: float) -> float:
    """Rate-noise std per unit angle-noise std for the backward difference: sqrt(2) / dt (grows as 1/dt)."""
    return float(np.sqrt(2.0) / dt)


# ------------------------------------------------------------------ synthetic sanity checks
def sanity_checks(q: float = 1.0, seed: int = 21, noise_scale: float = 1.0, rate_hz: float = 100.0,
                  axis: str = "yaw", n_seeds: int = 8) -> list[dict[str, Any]]:
    """Run the KF on SIMULATED in-place rotations through the full accel/mag chain and compare with the theory.

    Cases: sinusoids at 0.1, 0.5 and 2 Hz (10 deg amplitude), constant rate 30 dps, rate step 0 -> 40 dps, rate
    ramp 10 deg/s^2. R is measured from each run's static lead-in (the repo's own measured noise). Each case is run
    with ``n_seeds`` noise seeds; RMSE and noise are seed means, step and ramp metrics use the seed-mean curve."""
    from ..filters.kf_rate import r_from_static
    from .angles import AXES
    from .metrics import step_response_10_90
    from .pipeline import estimator_view, measure_angles
    from .synthetic import Motion, e10_dataset

    j = AXES.index(axis)
    dt = 1.0 / rate_hz
    amp_deg = 10.0
    cases: list[tuple[str, list[Motion], dict[str, Any]]] = []
    for f in (0.1, 0.5, 2.0):
        pk = np.degrees(2 * np.pi * f * np.radians(amp_deg))
        cases.append((f"sine {f:g} Hz", [Motion("hover", 4.0), Motion("osc", max(20.0, 6 / f), axis, freq_hz=f, peak_dps=pk)],
                      {"kind": "sine", "f": f}))
    cases.append(("constant 30 dps", [Motion("hover", 4.0), Motion("const", 8.0, axis, peak_dps=30.0)], {"kind": "const"}))
    cases.append(("step 0->40 dps", [Motion("hover", 4.0), Motion("step", 8.0, axis, peak_dps=40.0, params={"at": 2.0})],
                  {"kind": "step", "t_step": 6.0, "after": 40.0}))
    cases.append(("ramp 10 dps/s", [Motion("hover", 4.0), Motion("ramp", 6.0, axis, params={"slope_dps2": 10.0})],
                  {"kind": "ramp", "a": 10.0}))
    rows = []
    for name, motions, info in cases:
        ests, rs, noises, rmses = [], [], [], []
        for s_i in range(n_seeds):
            log, tr = e10_dataset(seed=seed + 100 * s_i, noise_scale=noise_scale, rate_hz=rate_hz, motions=motions)
            v = estimator_view(log)
            z = measure_angles(v, mag_offset=None).axis(axis)
            t = v.t
            static = (t > 0.5) & (t < 3.5)
            r_i = r_from_static(z, static)
            est_i = np.degrees(kf_rate_batch(t, z, q, r_i).omega)
            ref = np.degrees(tr["euler_rates"][:, j])
            steady = t > 4.0 + 3.0
            ests.append(est_i)
            rs.append(r_i)
            noises.append(float(np.std(est_i[static & (t > 2.0)], ddof=1)))
            rmses.append(float(np.sqrt(np.mean((est_i[steady] - ref[steady]) ** 2))))
        r = float(np.mean(rs))
        est = np.mean(ests, axis=0)              # Monte Carlo mean: noise / sqrt(n_seeds)
        sem = float(np.degrees(rate_noise_std(q, r, dt))) / np.sqrt(n_seeds)
        row: dict[str, Any] = {"case": name, "q": q, "n_seeds": n_seeds, "angle_noise_deg": float(np.degrees(np.sqrt(r))),
                               "noise_theory_dps": float(np.degrees(rate_noise_std(q, r, dt))),
                               "noise_measured_dps": float(np.mean(noises)), "mean_curve_noise_dps": float(sem)}
        if info["kind"] == "sine":
            hw = rate_frequency_response(info["f"], q, r, dt)[0]
            th = np.radians(amp_deg)
            sig_err = abs(hw - 1j * 2 * np.pi * info["f"]) * th
            rmse_theory = float(np.degrees(np.sqrt(sig_err ** 2 / 2 + rate_noise_std(q, r, dt) ** 2)))
            row.update(rmse_theory_dps=rmse_theory, rmse_measured_dps=float(np.mean(rmses)),
                       gain_theory=float(abs(hw) / (2 * np.pi * info["f"])),
                       phase_lag_theory_ms=float(-np.angle(hw / (1j * 2 * np.pi * info["f"])) / (2 * np.pi * info["f"]) * 1e3))
        elif info["kind"] == "const":
            row.update(bias_theory_dps=0.0, bias_measured_dps=float(np.mean(est[steady] - ref[steady])))
        elif info["kind"] == "step":
            m = step_response_10_90(t, est, info["t_step"], 0.0, info["after"])
            # theory: the same steady-state filter on the noiseless angle
            zt = tr["euler"][:, j]
            det = np.degrees(kf_rate_batch(t, zt, q, r, x0=[zt[0], 0.0], p0=dare_gain(q, r, dt)["P_pred"]).omega)
            mt = step_response_10_90(t, det, info["t_step"], 0.0, info["after"])
            row.update(rise_theory_s=mt["rise_10_90_s"], rise_measured_s=m["rise_10_90_s"],
                       delay50_theory_s=mt["delay_50_s"], delay50_measured_s=m["delay_50_s"],
                       overshoot_theory=mt["overshoot"])
        elif info["kind"] == "ramp":
            seg = (t > 4.0 + 3.0) & (t < 9.9)
            row.update(lag_theory_s=ramp_rate_lag_s(q, r, dt),
                       lag_measured_s=float(np.mean((ref[seg] - est[seg]) / info["a"])))
        rows.append(row)
    return rows
