import numpy as np
import pytest

from serveroofline.hierarchical import Hierarchical, group_quantile


def data(seed=0, n=2000, levels=20):
    r = np.random.default_rng(seed)
    g = r.integers(0, levels, n)
    x = r.normal(size=n)
    u = r.normal(0, 0.5, levels)
    y = 1.0 + 2.0 * x + u[g] + r.normal(0, 0.2, n)
    phi = np.zeros((n, 2 + levels))
    phi[:, 0], phi[:, 1] = 1.0, x
    phi[np.arange(n), 2 + g] = 1.0
    return phi, y, g


def test_recovers_effects_and_variances():
    phi, y, _ = data()
    m = Hierarchical(2, [np.arange(2, 22)]).fit(phi, y)
    assert m.mean[1] == pytest.approx(2.0, abs=0.03)
    assert np.exp(m.t[0]) == pytest.approx(0.5, abs=0.2)
    assert np.exp(m.t[1]) == pytest.approx(0.2, abs=0.02)


def test_unseen_level_widens_the_prediction():
    phi, y, g = data()
    keep = g != 0
    m = Hierarchical(2, [np.arange(2, 22)]).fit(phi[keep], y[keep])
    seen, new = phi[g == 1][:1], phi[g == 0][:1]
    assert m.predict(new)[1][0] > 1.5 * m.predict(seen)[1][0]


def test_group_quantile_weights_groups_equally():
    r = np.array([1.0] * 100 + [10.0])
    g = np.array([0] * 100 + [1])
    assert group_quantile(r, g, 0.5) == 1.0
    assert group_quantile(r, g, 0.6) == 10.0
