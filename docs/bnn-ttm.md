# Bayesian dispatch and pretrained TinyTimeMixer adaptation

These two implemented routes serve different tasks. **BNN approximates dispatch optimization. TTM forecasts operational inputs.** TTM forecast evaluation is separate from BNN surrogate evaluation; the initial Transformer experiment is retained as a baseline workflow.

## Bayesian neural dispatch surrogate

`energyhub.bnn` implements three variational Bayesian linear layers (96 hidden units) over a flattened hourly episode. Every weight and bias has a learned Gaussian mean and softplus-parameterized standard deviation. The prior is zero-mean Gaussian with standard deviation 0.5. Reparameterized weight draws enable gradient training; analytic Gaussian KL is checked against PyTorch's distribution implementation.

The working likelihood is Gaussian on capacity-normalized dispatch targets with fixed standard deviation 0.08. The objective averages negative log likelihood across coordinates and adds `KL/(training_episodes * output_coordinates)` plus a 0.2-weight balance residual penalty. Constant terms in the likelihood are omitted. The physics term makes this a regularized variational objective, not exact Bayesian inference under a complete physical generative model.

Inference averages 64 weight-posterior draws. Their standard deviation describes approximate epistemic uncertainty. It is not learned aleatoric uncertainty, and deterministic optimization labels are not treated as noisy measurements with a known true variance. An independent 24-episode split calibrates the maximum standardized error with a numerical spread floor of 0.05 MW for flows / 0.05 MWh for SOC. Intervals apply to raw predictions, not repaired decisions. All intervals can be broad, and finite-sample coverage is marginal under exchangeability, not guaranteed on each test set or after a shift.

```bash
python -m energyhub.bnn --train 192 --epochs 400 --samples 64 --output outputs/bnn
python -m energyhub.infer --checkpoint artifacts/bnn/bnn.pt --features outputs/demo/episode.npy --output outputs/bnn-inference.json
```

The inference command accepts the same 19-feature episode schema as the original Transformer. The bundled BNN expects exactly 12 one-hour steps. Its normalization and schema are saved in the checkpoint. This BNN is trained from scratch and is not itself a foundation model.

## Actual pretrained model fine-tuning

The chosen model is **IBM Granite TinyTimeMixer R2**, explicitly named in the thesis context. The downloaded model is identified by:

- Model ID: `ibm-granite/granite-timeseries-ttm-r2`
- Immutable upstream revision: `d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f` (the 512/96 model on the main branch at download time).
- Original parameters: 805,280; fine-tuned parameters: 289,696.
- Input/output: 512 genuine historical hourly samples → 96 future hours; eight channels.
- Fine-tuning updates the existing pretrained decoder and prediction head. The backbone remains frozen; no randomly substituted architecture or extra random dispatch head is labeled as pretrained fine-tuning.

The experiment verifies complete checkpoint loading, verifies snapshot hashes before loading and counts changed pretrained parameter tensors after training. The run changed 36 pretrained tensors. The original checkpoint's common-channel architecture reuses its weights across input channels; the eight-channel task does not enable a newly learned channel-mixing module.

Train / validation / test / stress sets contain 32 / 8 / 16 / 16 independent synthetic histories. There is no zero-padding to turn short sequences into 512-hour histories. Per-channel standardization is fitted on training histories only. Validation chooses the epoch; test labels never enter training. Compare the same official checkpoint before and after fine-tuning, with a repeating-last-24-hours baseline.

```bash
python -m pip install -e ".[dev,ttm]"
python scripts/download_ttm.py
python -m energyhub.ttm --model-path vendor-cache/ttm --train 32 --epochs 12 --output outputs/ttm
```

The pinned optional dependencies were exercised with Python 3.12, NumPy 1.26.4 and CPU PyTorch 2.12.0. They are isolated from the base BNN requirements. For an isolated environment on Windows, use `python -m venv .venv-research`, activate it, install CPU PyTorch and then install the extras.

To use the bundled fine-tuned model without downloading the original checkpoint again:

```bash
python -c "import numpy as np; from energyhub.forecast_data import forecast_episodes; np.save('past.npy', forecast_episodes(1,seed=99)[0][0])"
python -m energyhub.forecast_infer --artifact-dir artifacts/ttm --past past.npy --output outputs/forecast.npy
```

Channels are electric load, heat load, native gas load, hydrogen load, renewable availability, electricity price, gas price and hydrogen price. Flow channels use MW, prices EUR/MWh. The `forecast_to_dispatch` bridge clips negative forecast values to zero and solves an exact dispatch LP using the first 12 predicted hours. It reports balance residuals against the actual future observations as well: being feasible for a forecast does not imply feasibility when the forecast is wrong. That bridge uses an optimizer; TTM has not become a learned OPF surrogate.

## Evidence and limitations

[Measured results](../results/bnn-ttm.md) include the pilot's failures as well as improvements. The sinusoidal synthetic forecasting histories are intentionally small and easy; performance does not establish improvement on real European energy systems. BNN and TTM use different tasks and datasets, so their headline metrics cannot be ranked against each other. The BNN settings also differ from the earlier Transformer pilot; a controlled architecture comparison would require aligned data and compute budgets.

No claim is made of HIL validation, N−1 security, nonlinear network feasibility, multi-energy foundation-model pretraining or guaranteed generalization. Optional future work includes using TTM representations as inputs to a BNN decision head and evaluating the resulting end-to-end policy with realized costs and feasibility under uncertain loads.

## Primary sources

- [Official TTM model card](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2): checkpoint family, adaptation and input recommendations.
- [Official architecture implementation](https://github.com/ibm-granite/granite-tsfm/tree/main/tsfm_public/models/tinytimemixer): library used by this project.
- [TTM paper](https://arxiv.org/abs/2401.03955): model research context.

Project code is MIT-licensed. The bundled fine-tuned TTM weights derive from the upstream Apache-2.0 model and retain that license; its license, original model card and provenance are in `artifacts/ttm/`.
