import numpy as np
import pytest

from serveroofline import calibrate as cal


def _runs(n=60, seed=0, eta=(0.5, 0.7, 0.4), overhead=0.004):
    """Synthetic runs whose measured TPOT follows the model with known values."""
    rng = np.random.default_rng(seed)
    runs = []
    for i in range(n):
        tc, tm, tn = rng.uniform(1e-3, 2e-2, 3)
        pc, pm, pn = rng.uniform(1e-2, 5e-2, 3)
        k = rng.uniform(0, 0.2)
        meas = (max(tc / eta[0], tm / eta[1]) + tn / eta[2]
                + k * (max(pc / eta[0], pm / eta[1]) + pn / eta[2]) + overhead)
        runs.append(cal.RunTimes(cal.FRAMEWORKS[i % 2], "nvidia", 2 ** (i % 8 + 1),
                                 1024 + i, 1, tc, tm, tn, pc, pm, pn, k, meas))
    return runs


def test_v1_recovers_known_efficiencies_and_overhead():
    runs = _runs()
    v = cal.Variant("V1", False, False, False)
    theta = v.fit(runs)
    eff = v.efficiencies(theta, runs)
    assert np.allclose(eff["c"], 0.5, atol=0.02)
    assert np.allclose(eff["m"], 0.7, atol=0.02)
    assert np.allclose(eff["n"], 0.4, atol=0.02)
    assert v.overheads_ms(theta)["all"] == pytest.approx(4.0, abs=0.2)
    assert cal.errors(v.predict(theta, runs), np.array([r.measured for r in runs]))["median"] < 1e-3


def test_efficiencies_stay_between_zero_and_one():
    runs = _runs()
    v = cal.Variant("V2", True, False, False)
    theta = v.fit(runs)
    for scale in (1, 5):
        for e in v.efficiencies(theta * scale, runs).values():
            assert np.all((e > 0) & (e < 1))


def test_parameter_counts_stay_within_the_budget():
    assert [v.n_params for v in cal.VARIANTS] == [7, 13, 17]
    assert max(v.n_params for v in cal.VARIANTS) <= 25


def test_errors_are_relative_and_signed_bias():
    e = cal.errors(np.array([1.25, 0.8]), np.array([1.0, 1.0]))  # symmetric in log
    assert e["median"] == pytest.approx(0.225)
    assert abs(e["bias"]) < 1e-9
