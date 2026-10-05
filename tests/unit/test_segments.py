"""Task 10.1: hover / slow / fast labelling from the gyro (labels only) and the translation exclusion rule."""

from __future__ import annotations

import numpy as np

from rateest._core.sim import trajectory as T
from rateest.e10 import segments as S


def test_labels_from_gyro_on_scripted_motion():
    segs = [{"kind": "hover", "duration": 4, "jitter_deg": 0.1}, {"kind": "yaw_sweep", "duration": 5, "rate_dps": 20},
            {"kind": "hold", "duration": 3}, {"kind": "yaw_sweep", "duration": 4, "rate_dps": 90},
            {"kind": "hold", "duration": 3}]
    syn = T.generate(segs, 100.0, seed=4)
    lab = S.label_from_gyro(syn.log.t, syn.log.gyro_dps, syn.log.accel)
    t = syn.log.t
    assert set(lab[(t > 1) & (t < 3.5)]) == {"hover"}
    assert set(lab[(t > 5) & (t < 8.5)]) == {"slow"}
    assert set(lab[(t > 13) & (t < 15.5)]) == {"fast"}
    assert "translating" not in set(lab)        # in-place rotations keep |a| = g


def test_translation_rule_rejects_forward_flight():
    segs = [{"kind": "hover", "duration": 4}, {"kind": "forward", "duration": 8, "pitch_deg": 25, "ramp_s": 1},
            {"kind": "hover", "duration": 4}]
    syn = T.generate(segs, 100.0, seed=5)
    m = S.translating_mask(syn.log.t, syn.log.accel)
    t = syn.log.t
    assert m[(t > 6) & (t < 10)].mean() > 0.95      # g*tan(25 deg) = 4.6 m/s^2 horizontal: rejected
    assert m[(t > 0.5) & (t < 3.5)].mean() == 0.0


def test_label_from_plan_and_runs():
    t = np.arange(0, 10, 0.1)
    plan = [{"kind": "hover", "t_start": 0, "t_end": 3}, {"kind": "rotate", "t_start": 3, "t_end": 6, "rate_dps": 20},
            {"kind": "rotate", "t_start": 6, "t_end": 10, "rate_dps": 90}]
    lab = S.label_from_plan(t, plan)
    assert [r[0] for r in S.runs(lab)] == ["hover", "slow", "fast"]
