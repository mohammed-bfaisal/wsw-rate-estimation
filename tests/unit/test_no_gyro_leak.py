"""Task 10.1 / 10.2 invariant: the estimator path never sees the gyro.

1. No public function of the estimator modules has a parameter whose name mentions the gyro.
2. Perturbing the gyro columns of a log leaves the estimator output bit-identical.
3. The estimator modules' source never names the gyro columns or the log's gyro accessor.
"""

from __future__ import annotations

import copy
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

from rateest._core.sim import trajectory as T
from rateest.e10 import angles, pipeline

GYRO_NAME = re.compile(r"gyr|omega_meas|^g[xyz]$", re.I)
GYRO_COLUMN = re.compile(r"""["'](gx|gy|gz)["']|gyro_dps|\.gyro\b""")


def _modules():
    mods = [angles, pipeline]
    for name in ("rateest.filters.kf_rate", "rateest.filters.baselines", "rateest.filters.vector_rate"):
        try:
            mods.append(__import__(name, fromlist=["x"]))
        except ImportError:      # filters arrive in tasks 10.2 / 10.3 / 10.7
            pass
    return mods


def _log():
    segs = [{"kind": "hover", "duration": 3}, {"kind": "yaw_sweep", "duration": 4, "rate_dps": 30}]
    return T.generate(segs, 100.0, seed=11).log


def _perturbed(log):
    other = copy.deepcopy(log)
    rng = np.random.default_rng(99)
    for c in ("gx", "gy", "gz"):
        other.columns[c] = other.columns[c] * -3.0 + rng.normal(0, 50, len(other))
    return other


def test_no_estimator_function_takes_a_gyro_argument():
    for mod in _modules():
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ != mod.__name__:
                continue
            for p in inspect.signature(fn).parameters:
                assert not GYRO_NAME.search(p), f"{mod.__name__}.{name} has parameter {p!r}"


def test_estimator_source_never_reads_gyro_columns():
    for mod in _modules():
        src = Path(inspect.getfile(mod)).read_text(encoding="utf-8")
        code = re.sub(r'"""[\s\S]*?"""', "", src)
        code = "\n".join(line.split("#")[0] for line in code.splitlines())
        assert not GYRO_COLUMN.search(code), f"{mod.__name__} names a gyro column"


def test_perturbing_gyro_leaves_angles_bit_identical():
    log = _log()
    a1 = pipeline.measure_angles(pipeline.estimator_view(log)).as_array()
    a2 = pipeline.measure_angles(pipeline.estimator_view(_perturbed(log))).as_array()
    assert np.array_equal(a1, a2, equal_nan=True)


def test_perturbing_gyro_leaves_rate_estimates_bit_identical():
    if not hasattr(pipeline, "estimate_rates"):
        pytest.skip("estimate_rates arrives in task 10.2")
    log = _log()
    r1 = pipeline.estimate_rates(pipeline.estimator_view(log))
    r2 = pipeline.estimate_rates(pipeline.estimator_view(_perturbed(log)))
    assert r1.keys() == r2.keys()
    for k in r1:
        assert np.array_equal(r1[k], r2[k], equal_nan=True), k


def test_estimator_view_has_no_gyro():
    v = pipeline.estimator_view(_log())
    assert not any(GYRO_NAME.search(f) for f in vars(v))
