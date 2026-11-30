# EnergyHub-Surrogate

**Self-supervised, physics-aware learning for multi-energy dispatch.**

A runnable research prototype connecting electricity, heat, gas, hydrogen and battery storage. It learns a compact dispatch surrogate from synthetic operational scenarios, then restores feasibility with a constrained optimizer. The focus is the data-to-decision workflow, with a CPU-sized implementation that can be inspected and extended.

[中文说明](README.zh-CN.md) · [Mathematical model](docs/methodology.md) · [Data contract](docs/data.md) · [Thesis alignment](docs/research-alignment.md) · [Measured results](results/benchmark.md)

**New: [Bayesian dispatch + actual TinyTimeMixer fine-tuning](docs/bnn-ttm.md).** The repository includes a variational BNN, a real fine-tuning run on IBM's official TTM weights, ready-to-load checkpoints and [measured before/after results](results/bnn-ttm.md). TTM serves upstream forecasting; the BNN serves optimization surrogacy.

## What works today

- Synthetic scenario generation with varied loads, weather proxies, prices and equipment capacities.
- A multi-period linear dispatch solver covering CHP, boilers, heat pumps, electrolysis, fuel cells, renewables and battery dynamics.
- Masked feature reconstruction pretraining with a small temporal Transformer, followed by dispatch regression and balance-residual regularization.
- A three-member ensemble, held-out episode-level conformal calibration and a separate cold/high-price stress test.
- Scaled L1 feasibility repair, explicit physical residual checks and comparison against a from-scratch model.
- Checkpoint export, standalone inference, reproducible metrics and GitHub Actions tests.

This is a **foundation-model research starting point**, not a pretrained foundation model. It uses a single energy-hub structure with varied parameters, not a corpus of European network topologies. It does not claim AC-OPF, gas-pressure feasibility, HIL validation or real-time control readiness.

The optional TTM route fine-tunes an existing pretrained time-series foundation model; the dispatch models themselves are not pretrained multi-energy foundation models.

```mermaid
flowchart LR
    U[Unlabeled synthetic episodes] --> P[Masked reconstruction]
    S[Independent dispatch episodes] --> LP[Linear optimization labels]
    P --> T[Transformer fine-tuning]
    LP --> T
    T --> E[Ensemble prediction]
    C[Separate calibration episodes] --> Q[Conformal error radius]
    E --> Q
    E --> R[Constrained L1 repair]
    R --> V[Balance, storage and cost checks]
```

## Quick start

Python 3.10+; CPU is sufficient. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m energyhub.demo --output outputs/demo
```

For a short pipeline check:

```bash
python -m energyhub.demo --train 8 --horizon 4 --epochs 2 --pretrain-epochs 2 --ensemble 2 --output outputs/smoke
```

The default run uses 192 unlabeled episodes, 96 labeled training episodes, and three independent sets of 24 episodes for calibration, testing and stress testing. Each episode has 12 one-hour steps. The demo saves dataset arrays, labels, model checkpoints, loss histories, predictions and `metrics.json`. These generated outputs are excluded from Git; the measured pilot metrics are included under `results/`.

To run a saved model on one episode:

```bash
python -c "import numpy as np; d=np.load('outputs/demo/dataset.npz'); np.save('outputs/demo/episode.npy', d['test'][0])"
python -m energyhub.infer --checkpoint outputs/demo/member_0.pt --features outputs/demo/episode.npy --output outputs/inference.json
```

## Reading the results

Read raw predictions and repaired dispatch separately. Soft physics penalties do not guarantee equality constraints. Feasibility repair invokes another optimizer and is slower than direct optimization on this tiny model. A surrogate needs larger, harder benchmarks before an end-to-end speedup claim is justified.

The scratch baseline uses the same architecture, supervised epochs and physics weight. `pretrained_single_member` gives a single-model comparison; ensemble results add both models and compute. One seed and a small synthetic sample do not establish a pretraining advantage. Conformal coverage applies to raw dispatch under exchangeability; it does not guarantee stress-distribution coverage or feasible dispatch.

## Layout

```text
src/energyhub/physics.py   equations, LP solver, repair and residual checks
src/energyhub/data.py      reproducible synthetic scenarios and labels
src/energyhub/model.py     Transformer, pretraining and fine-tuning
src/energyhub/demo.py      split management, baselines and evaluation
src/energyhub/infer.py     checkpoint inference and constraint repair
tests/                    physical invariants and pipeline verification
docs/                     methods, data schema and research extensions
results/                  measured pilot metrics and interpretation
```

## Related work and extension routes

[LF Energy GridFM](https://gridfm.org/about/) motivates learning reusable representations for power-system tasks. [pandapipes multi-energy networks](https://pandapipes.readthedocs.io/en/latest/multi_energy_nets.html) provides an extension route for coupled network simulation. This repository is independently implemented and has no affiliation with GridFM, PERSEE, PEPR FutuRE or France 2030.

Next research steps are real-data ingestion with provenance, graph-based topology generalization, multi-seed transfer experiments, stronger prescriptive losses and external simulator/controller validation. These are planned directions, not implemented capabilities.

## Publishing your copy

For a background-only upload using credentials already stored by Git Credential Manager, run `python scripts/publish_background.py --owner YOUR_ACCOUNT --repository energyhub-surrogate`. It creates a private repository by default, pushes without opening browser windows and verifies the remote commit. Account authorization must already exist locally.

After installing the official [GitHub CLI](https://cli.github.com/) and completing `gh auth login`, run `./scripts/publish.ps1` from PowerShell to create and push a private repository. Pass `-Public` only if you want a public repository. The script stops when an origin already exists so that the destination can be reviewed before retrying. Publishing requires your own GitHub account authorization.
