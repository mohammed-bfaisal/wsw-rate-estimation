"""Task 10.7c: nasa/OnAIR plugins/kalman/kalman_plugin.py uses the same model STRUCTURE as our estimator
(transition [[1, 1], [0, 1]] = A at dt = 1 sample, measurement [1, 0] = H). Read as text only (the plugin needs
simdkalman, which this repo does not install); the full numerical check of the plugin lives in
ROOT/tools/nasa_oracles/checks/e10_onair_kalman.py (PLAN 15)."""

from __future__ import annotations

import ast
import re

import numpy as np
import pytest

from rateest.filters import kf_rate as K

from ..conftest import NASA

pytestmark = pytest.mark.oracle
PLUGIN = NASA / "nasa" / "OnAIR" / "plugins" / "kalman" / "kalman_plugin.py"


def _kw(src: str, name: str):
    m = re.search(name + r"\s*=\s*(?:np\.array\()?(\[\[[^\]]*\](?:\s*,\s*\[[^\]]*\])*\])", src)
    assert m, f"{name} not found in the OnAIR plugin"
    return np.array(ast.literal_eval(m.group(1)), float)


def test_onair_kalman_model_structure_matches_ours():
    if not PLUGIN.exists():
        pytest.skip("unavailable-locally: nasa/OnAIR not cloned; compendium-verified statement: transition "
                    "[[1,1],[0,1]], measurement [1,0]")
    src = PLUGIN.read_text(encoding="utf-8", errors="replace")
    F = _kw(src, "state_transition")
    H = _kw(src, "observation_model")
    A_ours = np.array([[1.0, 1.0], [0.0, 1.0]])           # our A with dt = 1 sample
    H_ours = np.array([[1.0, 0.0]])
    np.testing.assert_array_equal(F, A_ours)
    np.testing.assert_array_equal(H, H_ours)
    # and the process noise differs on purpose: OnAIR uses a fixed 0.1 I, we use the CWNA matrix
    assert "process_noise=np.diag([0.1,0.1])" in src.replace(" ", "")
    assert K.process_noise(1.0, 1.0)[0, 1] != 0.0
