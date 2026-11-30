import numpy as np
import pytest
import torch
from energyhub.bnn import BayesianLinear, BayesianDispatch, calibrated_multiplier


def test_gaussian_kl_matches_torch_distribution():
    layer = BayesianLinear(3, 2)
    expected = 0.
    for mu, rho in ((layer.weight_mu, layer.weight_rho), (layer.bias_mu, layer.bias_rho)):
        expected += torch.distributions.kl_divergence(
            torch.distributions.Normal(mu, torch.nn.functional.softplus(rho)),
            torch.distributions.Normal(torch.zeros_like(mu), torch.full_like(mu, .5))).sum()
    torch.testing.assert_close(layer.kl(), expected)


def test_posterior_draws_and_gradients():
    model = BayesianDispatch(3, width=16)
    x = torch.zeros(2, 3, 19)
    a, b = model(x), model(x)
    assert a.shape == (2, 3, 12)
    assert not torch.equal(a, b)
    assert torch.equal(model(x, False), model(x, False))
    (a.sum()+model.kl()).backward()
    assert model.layers[0].weight_rho.grad is not None


def test_calibration_rank_and_spread_floor():
    truth = np.arange(24)[:, None, None].astype(float)
    assert calibrated_multiplier(truth, np.zeros_like(truth), np.ones_like(truth)) == 22.
    with pytest.raises(ValueError):
        calibrated_multiplier(truth[:2], truth[:2], truth[:2])
