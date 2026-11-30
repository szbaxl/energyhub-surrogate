import numpy as np
import pytest
from energyhub.data import scenarios, label
from energyhub.physics import build_problem, solve, residuals, repair, K
from energyhub.demo import conformal_radius


def test_optimum_and_projection_obey_coupling_and_storage():
    p = build_problem(scenarios(1, horizon=6)[0])
    y, _ = solve(p)
    assert max(residuals(p, y).values()) < 1e-7
    assert y[-1, 10] == pytest.approx(p.features[0, 18]*.5)
    repaired, _ = repair(p, np.full((6, K), 100.))
    assert max(residuals(p, repaired).values()) < 1e-6
    assert p.c @ repaired.ravel() >= p.c @ y.ravel() - 1e-5


def test_infeasible_infrastructure_is_reported():
    x = scenarios(1, horizon=4)[0]
    x[:, 10:17] = .01
    with pytest.raises(RuntimeError, match="failed"):
        solve(build_problem(x))


def test_scenarios_reproducible_and_separate():
    np.testing.assert_equal(scenarios(3, seed=7), scenarios(3, seed=7))
    assert not np.array_equal(scenarios(3, seed=7), scenarios(3, seed=8))
    ps, ys, _ = label(scenarios(4, horizon=4, stress=True))
    assert all(max(residuals(p, y).values()) < 1e-6 for p, y in zip(ps, ys))


def test_projection_rejects_invalid_prediction():
    p = build_problem(scenarios(1, horizon=4)[0])
    with pytest.raises(ValueError):
        repair(p, np.full((4, K), np.nan))


def test_episode_conformal_rank():
    truth = np.arange(24)[:, None, None].astype(float)
    assert conformal_radius(truth, np.zeros_like(truth)) == 22.
    assert np.isinf(conformal_radius(truth[:2], truth[:2]))
