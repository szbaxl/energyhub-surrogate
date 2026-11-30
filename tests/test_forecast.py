import numpy as np
from energyhub.forecast_data import forecast_episodes
from energyhub.ttm import forecast_to_dispatch


def test_forecast_data_independent_reproducible_full_histories():
    past, future = forecast_episodes(2, seed=7)
    assert past.shape == (2, 512, 8)
    assert future.shape == (2, 96, 8)
    np.testing.assert_array_equal(past, forecast_episodes(2, seed=7)[0])
    assert not np.array_equal(past, forecast_episodes(2, seed=8)[0])
    assert np.min(past) >= 0


def test_forecast_feasibility_is_not_actual_feasibility():
    _, truth = forecast_episodes(2, seed=8)
    prediction = truth.copy()
    prediction[:, :, 0] += 2
    report = forecast_to_dispatch(prediction, truth)
    assert report["max_forecast_balance_max_mw"] < 1e-6
    assert report["mean_actual_balance_max_mw"] >= 2-1e-6
