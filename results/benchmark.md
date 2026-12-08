# Dispatch benchmark

Run date: 2026-11-30. Configuration, environment, dataset checksum and timings are in [metrics.json](metrics.json).

```bash
python -m energyhub.demo --output outputs/demo
```

The run uses 96 labeled training episodes, 192 unlabeled pretraining episodes, and 24 episodes each for calibration, testing and stress testing. Each episode has 12 hourly steps. Training uses 60 pretraining epochs, 100 fine-tuning epochs, three ensemble members and seed 42. The environment is Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1 and CPU PyTorch 2.12.0 on Windows 11.

| Metric | In-distribution test | Cold/high-price stress |
|---|---:|---:|
| Raw flow MAE (MW, SOC excluded) | 1.153 | 1.497 |
| Repaired flow MAE (MW, SOC excluded) | 1.006 | 1.290 |
| Raw SOC MAE (MWh) | 1.502 | 2.310 |
| Raw feasible fraction | 0% | 0% |
| Repaired maximum energy-balance residual (MW) | 3.55e-15 | 4.00e-15 |
| Repaired mean cost gap to optimum | 14.45% | 22.99% |
| Raw simultaneous interval coverage | 100% | 75% |

The simultaneous radius is about 10.20 MW for flows and 10.20 MWh for SOC, using reference-unit normalization. This broad interval gives high test coverage but limited precision. Stress coverage falls to 75%, below the nominal 90%.

## Pretraining comparison

| Test metric | Scratch single model | Pretrained single model | Pretrained 3-member ensemble |
|---|---:|---:|---:|
| Raw flow MAE (MW) | 1.155 | 1.175 | 1.153 |
| Repaired flow MAE (MW) | 0.990 | 1.026 | 1.006 |
| Repaired mean cost gap | 16.49% | 17.25% | 14.45% |

The pretrained single model has slightly higher flow MAE and cost gap than the scratch model. Ensemble averaging lowers cost gap in this run while adding models and compute. Repeated seeds and label-count comparisons are needed to separate pretraining effects from run variation.

## Runtime and constraints

Warm batched ensemble inference averages 0.137 ms per test episode. Direct LP solution averages 0.792 ms and repair 3.145 ms per episode. Batch inference and individual optimizer calls include different overheads. On this model, prediction plus repair is slower than direct dispatch optimization.

Raw predictions fail the strict `1e-6` feasibility criterion despite the physics penalty. The repair LP satisfies the linear hub equations and bounds; network constraints and contingencies are outside that model.

The command regenerates arrays and Transformer checkpoints in the output directory. Those generated files are excluded from Git; the report and measured JSON are tracked.
