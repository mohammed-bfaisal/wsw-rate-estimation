"""Task 10.10: nasa-itc/42 Source/42fsw.c SpinnerFSW, the spin-rate estimate a spin-stabilised spacecraft uses
INSTEAD of a gyro: the magnetometer's transverse field direction (B1, B2), normalised, is differenced between
control steps,

    w3 = (B1 * Bold2 - B2 * Bold1) / DT - SpinRate          (the line ``w3 = AC->wbn[2] - C->SpinRate`` that
                                                              would read the gyro is commented out)

so 42's spinner is itself a gyro-less rate estimator from successive vector measurements. Ported from READING
(42fsw.c); compared with our ``rateest.filters.vector_rate.single_vector_rate`` (z component).

What the comparison shows: for a spin about z and a field with no z component, both give the spin rate; 42's
cross product gives sin(w dt) / dt (small-angle form, relative error (w dt)^2 / 6), ours uses the angle itself
(exact). 42 projects the field onto the spin plane first, so a field component along the spin axis does not
matter; our single-vector rate is the component perpendicular to the full field vector and is reduced by
(1 - u_z^2) for a pure z spin. The spinner knows its spin axis a priori; our baseline does not.
"""

from __future__ import annotations

import numpy as np
import pytest

from rateest.filters.vector_rate import single_vector_rate

from ..conftest import NASA

pytestmark = pytest.mark.oracle
FSW = NASA / "nasa-itc" / "42" / "Source" / "42fsw.c"


def _need_source() -> str:
    if not FSW.exists():
        pytest.skip("unavailable-locally: nasa-itc/42 not cloned (Source/42fsw.c)")
    src = FSW.read_text(encoding="utf-8", errors="replace")
    assert "void SpinnerFSW(" in src
    assert "w3=(B1*C->Bold2-B2*C->Bold1)/AC->DT - C->SpinRate;" in src.replace(" ", "").replace("-C->", " - C->") \
        or "w3=(B1*C->Bold2-B2*C->Bold1)/AC->DT" in src.replace(" ", "")
    return src


def spinner_rate(bvb, dt):
    """42 SpinnerFSW spin-rate measurement (w3 + SpinRate), per step; NaN at the first sample (Bold = 0)."""
    out = np.full(len(bvb), np.nan)
    bold1 = bold2 = None
    for k, b in enumerate(np.asarray(bvb, float)):
        magb = np.hypot(b[0], b[1])
        b1, b2 = b[0] / magb, b[1] / magb
        if bold1 is not None:
            out[k] = (b1 * bold2 - b2 * bold1) / dt
        bold1, bold2 = b1, b2
    return out


def _spin(w, bz=0.0, dt=0.1, n=200):
    t = np.arange(n) * dt
    ang = -w * t                             # a world-fixed field seen from a body spinning at +w about z
    b = np.c_[25.0 * np.cos(ang + 0.3), 25.0 * np.sin(ang + 0.3), np.full(n, bz)]
    return t, b


@pytest.mark.parametrize("w", [0.05, 0.3, 1.0, -0.6])
def test_spinner_rate_matches_our_single_vector_rate_in_the_spin_plane(w):
    _need_source()
    dt = 0.1
    t, b = _spin(w, dt=dt)
    s42 = spinner_rate(b, dt)[1:]
    ours = single_vector_rate(t, b)[1:, 2]
    np.testing.assert_allclose(ours, w, rtol=1e-9)                                   # exact
    np.testing.assert_allclose(s42, np.sin(w * dt) / dt, rtol=1e-12)                # 42: small-angle form
    assert np.all(np.abs(s42 - ours) <= abs(w) * (w * dt) ** 2 / 6 * 1.01 + 1e-15)
    assert np.all(np.sign(s42) == np.sign(ours))


def test_spin_axis_field_component_matters_to_ours_not_to_42():
    _need_source()
    dt, w, bz = 0.1, 0.3, 40.0
    t, b = _spin(w, bz=bz, dt=dt)
    uz2 = bz ** 2 / (25.0 ** 2 + bz ** 2)
    np.testing.assert_allclose(spinner_rate(b, dt)[1:], np.sin(w * dt) / dt, rtol=1e-12)
    # to first order the perpendicular component; the finite-step chord adds O((w dt)^2)
    np.testing.assert_allclose(single_vector_rate(t, b)[1:, 2], w * (1 - uz2), rtol=(w * dt) ** 2)
    assert abs(single_vector_rate(t, b)[1, 2] - w) > 0.5 * w * uz2          # clearly reduced, unlike 42
