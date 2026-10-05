"""Task 10.7b: rate from successive vector measurements (generic_adcs AD_rateEst idea; READ AND CITE ONLY).

No generic_adcs code is copied or compiled (the repository has no licence file). The check is against analytic
truth: on a SIMULATED rotation the single-vector form returns exactly the rate component perpendicular to the
vector (the generic_adcs calc_wmag / calc_wsol sign convention u_k x u_{k-1}), and the two-vector least squares
returns the full body rate. We also confirm, by reading the C file, that the cited lines still say what we cite.
"""

from __future__ import annotations

import numpy as np
import pytest

from rateest._core import quat as Q
from rateest.e10.synthetic import Motion, e10_dataset, euler_truth
from rateest.filters.vector_rate import accel_mag_rate, single_vector_rate, two_vector_rate

from ..conftest import NASA

pytestmark = pytest.mark.oracle
ADAC = NASA / "nasa-itc" / "generic_adcs" / "fsw" / "shared" / "generic_adcs_adac.c"


def _truth():
    mot = [Motion("osc", 6.0, "yaw", freq_hz=0.5, peak_dps=40.0), Motion("osc", 6.0, "roll", freq_hz=0.4, peak_dps=30.0)]
    tr = euler_truth(mot, 200.0)
    e = tr["euler"]
    q = Q.from_euler_zyx(e[:, 2], e[:, 1], e[:, 0])
    from rateest.e10.angles import euler_rates_to_body

    w = euler_rates_to_body(e[:, 0], e[:, 1], tr["euler_rates"])
    up = Q.rotate_passive(q, np.array([0.0, 0.0, 1.0]))
    mag = Q.rotate_passive(q, np.array([0.0, 30.0, -35.0]))
    return tr["t"], w, up, mag


def test_cited_lines_are_present():
    if not ADAC.exists():
        pytest.skip("unavailable-locally: nasa-itc/generic_adcs not found")
    src = ADAC.read_text(encoding="utf-8", errors="replace")
    assert "VxV(bvb, bvb_prev, axis);" in src and "rate = ang / dt;" in src
    assert "AD->wbn[i] = AD->ws[i] + VoV(AD->wm, sol.svb) * sol.svb[i];" in src


def test_single_vector_gives_the_perpendicular_component():
    t, w, up, _ = _truth()
    est = single_vector_rate(t, up)
    w_mid = 0.5 * (w[1:] + w[:-1])
    u_mid = up[1:] / np.linalg.norm(up[1:], axis=1, keepdims=True)
    w_perp = w_mid - np.einsum("ij,ij->i", w_mid, u_mid)[:, None] * u_mid
    smooth = np.linalg.norm(w[1:] - w[:-1], axis=1) < 0.05     # drop the interval across the segment switch
    np.testing.assert_allclose(est[1:][smooth], w_perp[smooth], atol=2e-3)


def test_two_vectors_give_the_full_rate():
    t, w, up, mag = _truth()
    est = two_vector_rate(t, up, mag)
    w_mid = 0.5 * (w[1:] + w[:-1])
    smooth = np.linalg.norm(w[1:] - w[:-1], axis=1) < 0.05     # the truth rate jumps at the segment switch
    assert smooth.sum() == len(smooth) - 1
    np.testing.assert_allclose(est[1:][smooth], w_mid[smooth], atol=2e-3)


def test_accel_mag_rate_on_noisy_bno055_like_data_is_noisy_but_unbiased():
    log, tr = e10_dataset(seed=4, motions=[Motion("hover", 3.0), Motion("const", 6.0, "yaw", peak_dps=30.0)])
    est = np.degrees(accel_mag_rate(log.t, log.accel, log.mag, smooth_n=10))
    ref = tr["w_body_dps"]
    seg = log.t > 4.0
    assert abs(np.nanmean(est[seg, 2]) - 30.0) < 1.5          # unbiased within the noise
    assert np.nanstd(est[seg, 2] - ref[seg, 2]) > 1.0          # but noisy: differentiation, no model
