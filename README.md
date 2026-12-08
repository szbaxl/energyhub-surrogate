# EnergyHub-Surrogate

Dispatch-surrogate examples for an electricity, heat, gas and hydrogen hub with battery storage. Synthetic scenarios are solved with a linear optimizer, then used to train a temporal Transformer or variational BNN. A separate TinyTimeMixer example forecasts the inputs to dispatch.

[中文](README.zh-CN.md) · [Model](docs/methodology.md) · [Data schema](docs/data.md) · [Scope](docs/research-alignment.md) · [Results](results/benchmark.md)

## Examples

| Task | Method | Details |
|---|---|---|
| Dispatch prediction | Masked-reconstruction pretraining and Transformer fine-tuning | [Methods](docs/methodology.md), [results](results/benchmark.md) |
| Bayesian dispatch | Variational BNN with Gaussian weight distributions | [Methods](docs/bnn-ttm.md), [results](results/bnn-ttm.md) |
| Input forecasting | Decoder/head fine-tuning of IBM TinyTimeMixer R2 | [Methods](docs/bnn-ttm.md), [results](results/bnn-ttm.md) |
| Constraint repair | Scaled L1 projection onto the dispatch LP constraints | [Equations](docs/methodology.md) |

The hub includes CHP, a gas boiler, a heat pump, an electrolyzer, a fuel cell, renewables and a battery. All dispatch examples use one linear hub structure with varying loads, prices and capacities.

```mermaid
flowchart LR
    U[Unlabeled scenarios] --> P[Masked reconstruction]
    S[Dispatch scenarios] --> LP[Linear optimization labels]
    P --> T[Transformer fine-tuning]
    LP --> T
    T --> E[Ensemble prediction]
    C[Calibration scenarios] --> Q[Conformal error radius]
    E --> Q
    E --> R[Constrained L1 repair]
    R --> V[Balance, storage and cost checks]
```

## Setup and run

Python 3.10+; CPU is sufficient.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m energyhub.demo --output outputs/demo
```

A shorter run:

```bash
python -m energyhub.demo --train 8 --horizon 4 --epochs 2 --pretrain-epochs 2 --ensemble 2 --output outputs/smoke
```

The default experiment uses 192 unlabeled episodes, 96 labeled training episodes, and 24 episodes each for calibration, testing and stress testing. Each episode has 12 one-hour steps. Outputs include arrays, checkpoints, losses, predictions and `metrics.json`; generated runs are excluded from Git.

To predict and repair one episode with a saved model:

```bash
python -c "import numpy as np; d=np.load('outputs/demo/dataset.npz'); np.save('outputs/demo/episode.npy', d['test'][0])"
python -m energyhub.infer --checkpoint outputs/demo/member_0.pt --features outputs/demo/episode.npy --output outputs/inference.json
```

The bundled BNN and fine-tuned TTM can be loaded from `artifacts/`. Their training and inference commands are in [bnn-ttm.md](docs/bnn-ttm.md).

## Results and assumptions

Raw neural outputs and repaired dispatch are evaluated separately. The physics penalty leaves balance errors; the repair LP enforces this model's constraints. On the small benchmark, prediction plus repair takes longer than solving dispatch directly.

The single-model comparison uses matched architecture, supervised steps and physics weight. Pretraining adds compute; the ensemble also adds models. Current results use one seed and do not show a consistent pretraining advantage. Conformal intervals apply to raw dispatch under exchangeability; coverage drops on cold/high-price stress cases.

All data is synthetic. The dispatch model uses continuous device operation and omits network flows, pressure constraints, thermal delays and contingencies. TTM is adapted from an external pretrained time-series model; the small dispatch networks are trained within this repository. Real-data tests, topology transfer and controller/HIL validation are listed in [scope and extensions](docs/research-alignment.md).

## Files

- `src/energyhub/`: data generation, dispatch solver, models and command-line tools.
- `tests/`: solver, learning and forecasting checks.
- `artifacts/`: BNN and fine-tuned TTM weights, checksums and upstream license.
- `results/`: metrics and experiment reports.
- `docs/`: equations, data schema and training details.

## References and license

[GridFM](https://gridfm.org/about/) · [pandapipes multi-energy networks](https://pandapipes.readthedocs.io/en/latest/multi_energy_nets.html) · [IBM TinyTimeMixer](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2)

Project code is MIT-licensed. TTM-derived weights retain Apache-2.0; the original model card, license and revision are preserved in `artifacts/ttm/`.
