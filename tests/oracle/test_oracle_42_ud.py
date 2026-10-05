"""Task 10.10: nasa-itc/42 Kit/Source/fswkit.c U-D factorised Kalman filter (Bierman 1977) as an ORACLE for our
constant-velocity rate filter. Ported from READING the C (and the Fortran original Development/CTRLKIT.FOR);
nothing is imported from 42 and nothing is compiled.

Storage convention of 42 (fswkit.c comments): ``U`` is upper triangular with the elements of D on its diagonal,
P = Uu D Uu^T with Uu the unit upper-triangular part.

Findings (docs/ORACLE_FINDINGS.md, E10-42-UDTIME):

* ``UDUFactor`` and ``UDMeasUpdate`` are correct: a literal port reproduces our Joseph-form update exactly;
* ``UDTimeUpdate`` (C) does not produce Phi P Phi^T + G Q G^T: the C translation loops ``for(i=0;i<j;i++)
  D[i]=Uaug[i][j]`` where the Fortran has ``do i=1,j`` (so the C never loads D(j)), and BOTH versions finish
  without copying the new D (``Uaug[j][j]``) back to U's diagonal. The routine is unused inside 42.
  With those two lines restored the U-D filter equals our ``kf_rate_batch(kind="diag")`` sample for sample.
* 42's time update takes only the DIAGONAL of ``gam`` and a diagonal Rw, so it supports our diagonal Q
  (Q = q diag(dt^3/3, dt)), not the full CWNA matrix; that is why the cross-check uses ``kind="diag"``.
"""

from __future__ import annotations

import numpy as np
import pytest

from rateest.filters.kf_rate import kf_rate_batch

from ..conftest import NASA

pytestmark = pytest.mark.oracle
FSWKIT = NASA / "nasa-itc" / "42" / "Kit" / "Source" / "fswkit.c"


def _need_source():
    if not FSWKIT.exists():
        pytest.skip("unavailable-locally: nasa-itc/42 not cloned (Kit/Source/fswkit.c)")
    src = FSWKIT.read_text(encoding="utf-8", errors="replace")
    for name in ("void UDUFactor(", "void UDMeasUpdate(", "void UDTimeUpdate("):
        assert name in src, name
    return src


# ------------------------------------------------------------------ ports (from reading fswkit.c)
def udu_factor(P):
    """fswkit.c UDUFactor (Bierman p. 53); P is consumed as in C, so a copy is taken."""
    P = np.array(P, float)
    n = len(P)
    U = np.zeros((n, n))
    for j in range(n - 1, 0, -1):
        U[j][j] = P[j][j]
        alpha = 1.0 / U[j][j]
        for k in range(j):
            beta = P[k][j]
            U[k][j] = alpha * beta
            for i in range(k + 1):
                P[i][k] -= beta * U[i][j]
    U[0][0] = P[0][0]
    return U


def ud_meas_update(x, U, y, H, Rv):
    """fswkit.c UDMeasUpdate (Bierman p. 100-101), literal."""
    x = np.array(x, float)
    U = np.array(U, float)
    ns = len(x)
    a = np.array(H, float)
    b = np.zeros(ns)
    z = y - float(np.dot(a, x))
    for j in range(ns - 1, 0, -1):
        for k in range(j):
            a[j] += U[k][j] * a[k]
        b[j] = U[j][j] * a[j]
    b[0] = U[0][0] * a[0]
    alpha = Rv + b[0] * a[0]
    gamma = 1.0 / alpha
    U[0][0] *= Rv * gamma
    for j in range(1, ns):
        beta = alpha
        alpha += b[j] * a[j]
        lam = -a[j] * gamma
        gamma = 1.0 / alpha
        U[j][j] *= beta * gamma
        for i in range(j):
            beta = U[i][j]
            U[i][j] = beta + b[i] * lam
            b[i] += b[j] * beta
    z *= gamma
    return x + b * z, U


def ud_time_update(x, U, phi, gam, y, Rw, repaired: bool = False, fortran_bounds: bool = False):
    """fswkit.c UDTimeUpdate (Bierman p. 132-133). ``repaired`` restores the two lines described in the module
    docstring; ``fortran_bounds`` only restores the D(j) load (the Fortran loop bound)."""
    x = np.array(x, float)
    U = np.array(U, float)
    ns, nw = len(x), len(Rw)
    naug = ns + nw
    Uaug = np.zeros((naug, naug))
    D = np.zeros(naug)
    v = np.zeros(naug)
    a = np.zeros(naug)
    Gy = np.zeros(ns)
    for i in range(ns):
        for j in range(ns):
            Uaug[i][j] = U[i][j]
    for i in range(nw):
        D[ns + i] = Rw[i]
        Uaug[i][ns + i] = gam[i][i]
    inclusive = repaired or fortran_bounds
    for j in range(ns - 1, 0, -1):
        for i in range(j + 1 if inclusive else j):
            D[i] = Uaug[i][j]
        for i in range(ns):
            Uaug[i][j] = phi[i][j]
            for k in range(j):
                Uaug[i][j] += phi[i][k] * D[k]
    D[0] = Uaug[0][0]
    for j in range(ns):
        v[j] = sum(phi[j][k] * x[k] for k in range(ns))
        Gy[j] = sum(gam[j][k] * y[k] for k in range(nw))
    for j in range(ns):
        x[j] = v[j] + Gy[j]
        Uaug[j][0] = phi[j][0]
    for j in range(ns - 1, -1, -1):
        sigma = 0.0
        for k in range(naug):
            v[k] = Uaug[j][k]
            a[k] = D[k] * v[k]
            sigma += v[k] * a[k]
        Uaug[j][j] = sigma
        dinv = 1.0 / sigma
        for k in range(j):
            sigma = 0.0
            for i in range(naug):
                sigma += Uaug[k][i] * a[i]
            sigma *= dinv
            for i in range(naug):
                Uaug[k][i] -= sigma * v[i]
            Uaug[j][k] = sigma
    for j in range(1, ns):
        for i in range(j):
            U[i][j] = Uaug[j][i]
            U[j][i] = 0.0
    if repaired:
        for j in range(ns):
            U[j][j] = Uaug[j][j]
    return x, U


def ud_to_p(U):
    U = np.asarray(U, float)
    Uu = np.triu(U, 1) + np.eye(len(U))
    return Uu @ np.diag(np.diag(U)) @ Uu.T


P0 = np.array([[2e-4, 3e-4], [3e-4, 0.5]])


# ------------------------------------------------------------------ tests
def test_udu_factor_reconstructs_p():
    _need_source()
    np.testing.assert_allclose(ud_to_p(udu_factor(P0)), P0, rtol=1e-14, atol=1e-18)


def test_ud_measurement_update_equals_textbook_update():
    _need_source()
    x0 = np.array([0.1, 0.2])
    H = np.array([1.0, 0.0])
    r = 1e-4
    x1, U1 = ud_meas_update(x0, udu_factor(P0), 0.13, H, r)
    S = H @ P0 @ H + r
    K = P0 @ H / S
    np.testing.assert_allclose(x1, x0 + K * (0.13 - H @ x0), rtol=1e-13)
    np.testing.assert_allclose(ud_to_p(U1), P0 - np.outer(K, H @ P0), rtol=1e-11, atol=1e-18)


def test_ud_time_update_as_written_does_not_propagate_covariance():
    """DISCREPANCY E10-42-UDTIME: the routine as written (C, and with the Fortran loop bound) loses D."""
    _need_source()
    dt, q = 0.01, 2.0
    phi = np.array([[1.0, dt], [0.0, 1.0]])
    Rw = [q * dt ** 3 / 3, q * dt]
    want = phi @ P0 @ phi.T + np.diag(Rw)
    for kw in ({}, {"fortran_bounds": True}):
        x1, U1 = ud_time_update([0.1, 0.2], udu_factor(P0), phi, np.eye(2), [0.0, 0.0], Rw, **kw)
        np.testing.assert_allclose(x1, phi @ [0.1, 0.2], rtol=1e-15)          # the state part is right
        assert np.abs(ud_to_p(U1) - want).max() > 1e-3, kw                      # the covariance is not
    _, U2 = ud_time_update([0.1, 0.2], udu_factor(P0), phi, np.eye(2), [0.0, 0.0], Rw, repaired=True)
    np.testing.assert_allclose(ud_to_p(U2), want, rtol=1e-12, atol=1e-18)


def test_repaired_ud_filter_equals_our_diagonal_q_filter():
    """Full U-D filter (42 measurement update + repaired time update) on uneven timestamps vs kf_rate_batch."""
    _need_source()
    rng = np.random.default_rng(42)
    t = np.cumsum(np.r_[0.0, rng.uniform(0.008, 0.012, 599)])
    z = 0.4 * np.sin(2 * np.pi * 0.5 * t) + rng.normal(0, 0.01, len(t))
    q, r = 0.5, 1e-4
    x0 = np.array([z[0], 0.0])
    p0 = np.diag([r, np.radians(200.0) ** 2])
    ours = kf_rate_batch(t, z, q, r, kind="diag", x0=x0, p0=p0)
    x, U = x0.copy(), udu_factor(p0)
    H = np.array([1.0, 0.0])
    th, om = [], []
    for k in range(len(t)):
        if k > 0:
            dt = t[k] - t[k - 1]
            phi = np.array([[1.0, dt], [0.0, 1.0]])
            x, U = ud_time_update(x, U, phi, np.eye(2), [0.0, 0.0], [q * dt ** 3 / 3, q * dt], repaired=True)
        x, U = ud_meas_update(x, U, z[k], H, r)
        th.append(x[0])
        om.append(x[1])
    np.testing.assert_allclose(th, ours.theta, rtol=0, atol=1e-10)
    np.testing.assert_allclose(om, ours.omega, rtol=0, atol=1e-8)
