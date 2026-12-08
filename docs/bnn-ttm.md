# BNN dispatch and TinyTimeMixer forecasting

The BNN predicts dispatch actions. TinyTimeMixer forecasts loads, renewable availability and prices supplied to the dispatch optimizer. Their datasets and metrics differ.

## Variational BNN

`energyhub.bnn` uses three Bayesian linear layers with 96 hidden units on a flattened hourly episode. Each weight and bias has a learned Gaussian mean and softplus standard deviation. The prior is zero-mean Gaussian with standard deviation 0.5. Training uses reparameterized draws and analytic Gaussian KL divergence.

The working likelihood has fixed standard deviation 0.08 on capacity-normalized dispatch targets. The objective averages Gaussian NLL across coordinates, adds `KL/(training_episodes * output_coordinates)` and a `0.2 * balance_residual_MSE` penalty. Constant likelihood terms are omitted. The scale is a hyperparameter; physical consistency enters as regularization.

Inference averages 64 weight draws. Their spread represents approximate weight uncertainty. A separate 24-episode calibration set sets a maximum-standardized-error multiplier, using a spread floor of 0.05 MW for flows and 0.05 MWh for SOC. Intervals apply to raw predictions under exchangeability. Measurement-noise uncertainty and intervals for repaired decisions are not modeled.

```bash
python -m energyhub.bnn --train 192 --epochs 400 --samples 64 --output outputs/bnn
python -m energyhub.infer --checkpoint artifacts/bnn/bnn.pt --features outputs/demo/episode.npy --output outputs/bnn-inference.json
```

The bundled BNN expects 12 one-hour steps in the shared 19-feature schema. Weights, scaling and schema are stored in the checkpoint. It is trained from scratch.

## TinyTimeMixer adaptation

The forecasting model is IBM Granite TinyTimeMixer R2:

- Model ID: `ibm-granite/granite-timeseries-ttm-r2`.
- Revision: `d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f`, the 512/96 model on the main branch when downloaded.
- Parameters: 805,280 total; 289,696 trainable.
- Input/output: 512 historical hourly samples to 96 future hours, across eight channels.
- Adaptation: frozen backbone, trainable pretrained decoder and prediction head.

The loader checks snapshot hashes and checkpoint completeness. Training updates 36 pretrained parameter tensors. The common-channel architecture reuses weights across channels; no channel-mixing module is added.

Training, validation, test and stress sets contain 32, 8, 16 and 16 independent synthetic histories. Each contains a full 512-hour context. Channel scaling is fitted on training histories, and validation selects the epoch. Evaluation compares the same checkpoint before and after fine-tuning with a repeating-last-24-hours baseline.

```bash
python -m pip install -e ".[dev,ttm]"
python scripts/download_ttm.py
python -m energyhub.ttm --model-path vendor-cache/ttm --train 32 --epochs 12 --output outputs/ttm
```

The optional dependency versions were run with Python 3.12, NumPy 1.26.4 and CPU PyTorch 2.12.0. On Windows, a separate `.venv-research` environment keeps these dependencies separate from the base examples.

Load the bundled adapted model:

```bash
python -c "import numpy as np; from energyhub.forecast_data import forecast_episodes; np.save('past.npy', forecast_episodes(1,seed=99)[0][0])"
python -m energyhub.forecast_infer --artifact-dir artifacts/ttm --past past.npy --output outputs/forecast.npy
```

Channel order is electric load, heat load, native gas load, hydrogen load, renewable availability, electricity price, gas price and hydrogen price. Flow units are MW; prices are EUR/MWh.

`forecast_to_dispatch` clips negative forecasts to zero and solves the dispatch LP for the first 12 predicted hours. It also checks balances against the observed future values. Forecast errors can therefore leave realized balance violations even when the forecast-based LP is feasible.

## Evaluation and extensions

[Results](../results/bnn-ttm.md) report broad BNN intervals, poor stress coverage and improved TTM forecast errors. Forecasting histories are simple periodic simulations; real data and repeated seeds are needed to assess transfer. The BNN and earlier Transformer experiments also use different settings, so a controlled comparison would require aligned data and compute.

An extension could pass TTM representations to a BNN dispatch head, then evaluate realized costs and constraint violations under forecast errors. Network constraints, contingencies and controller/HIL tests require additional models and validation.

## References and license

- [TTM model card](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2).
- [TTM implementation](https://github.com/ibm-granite/granite-tsfm/tree/main/tsfm_public/models/tinytimemixer).
- [TTM paper](https://arxiv.org/abs/2401.03955).

Project code is MIT-licensed. Fine-tuned TTM weights derive from the Apache-2.0 upstream model and retain that license. The license, model card and provenance are in `artifacts/ttm/`.
