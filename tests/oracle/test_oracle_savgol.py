"""Oracle: nasa/libSPRITE util/Smooth.cpp savgol_cubic_dx, via its own test vectors util/savgoltest.csv.

Convention note: libSPRITE's Sample_set indexes the MOST RECENT element as 1; the derivative is per sample and is
assigned to the window centre (its unit test compares with test_vec[i - idx].dy[idx - 2]).

Finding (docs/ORACLE_FINDINGS.md, E10-LIBSPRITE-SAVGOL): the weights i / sum(i^2) are those of the LINEAR (=
quadratic) least-squares derivative, not of a cubic fit; the file's own reference vectors agree with the quadratic
derivative too, so libSPRITE is self-consistent and only the name says "cubic".
"""

from __future__ import annotations

import numpy as np
import pytest

from rateest.filters.baselines import libsprite_savgol_dx_window

from ..conftest import NASA

CSV = NASA / "nasa" / "libSPRITE" / "util" / "savgoltest.csv"

pytestmark = pytest.mark.oracle


@pytest.fixture(scope="module")
def vectors():
    if not CSV.exists():
        pytest.skip("unavailable-locally: nasa/libSPRITE util/savgoltest.csv not found")
    d = np.genfromtxt(CSV, delimiter=",", skip_header=1)
    return d[:, 0], d[:, 12:]          # x, sgdy2..sgdy12 (half-window idx = 2..12)


def test_port_reproduces_libsprite_reference_vectors(vectors):
    x, dy = vectors
    worst = 0.0
    n = 0
    for idx in range(2, 13):
        w = 2 * idx + 1
        for i in range(w - 1, len(x)):
            ours = libsprite_savgol_dx_window(x[i - w + 1:i + 1][::-1])
            ref = dy[i - idx, idx - 2]
            worst = max(worst, abs(ours - ref) / max(1.0, abs(ref)))
            n += 1
    assert n > 3000
    assert worst < 1e-9, worst                        # libSPRITE's own DELTA is 1e-6 absolute


def test_reference_vectors_are_the_quadratic_not_the_cubic_derivative(vectors):
    from scipy.signal import savgol_coeffs

    x, dy = vectors
    for idx in (2, 5, 9):
        w = 2 * idx + 1
        c2 = savgol_coeffs(w, 2, deriv=1, use="dot")
        c3 = savgol_coeffs(w, 3, deriv=1, use="dot")
        win = np.lib.stride_tricks.sliding_window_view(x, w)
        ref = dy[idx:len(x) - idx, idx - 2]
        np.testing.assert_allclose(win @ c2, ref, rtol=1e-9, atol=1e-6)
        assert np.max(np.abs(win @ c3 - ref)) > 1.0  # a cubic fit gives clearly different values


def test_short_window_branch_as_documented():
    assert libsprite_savgol_dx_window([5.0]) == 0.0
    assert libsprite_savgol_dx_window([3.0, 1.0]) == 1.0          # (points(1) - points(2)) / 2, not / 1
    assert libsprite_savgol_dx_window([4.0, 3.0, 2.0, 1.0]) == 1.5
