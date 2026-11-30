# Measured pilot benchmark

Run date: 2026-11-30. This is an actual local CPU run, not illustrative output. Exact configuration, environment, file checksum and timings are in [metrics.json](metrics.json).

```bash
python -m energyhub.demo --output outputs/demo
```

96 labeled training episodes; 192 unlabeled pretraining episodes; 24 calibration, 24 test and 24 stress episodes; 12 hourly steps; 60 pretraining epochs; 100 fine-tuning epochs; three ensemble members; seed 42. Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1 and CPU PyTorch 2.12.0 on Windows 11. Timing varies across hardware and runs.

| Metric | In-distribution test | Cold/high-price stress |
|---|---:|---:|
| Raw flow MAE (MW, SOC excluded) | 1.153 | 1.497 |
| Repaired flow MAE (MW, SOC excluded) | 1.006 | 1.290 |
| Raw SOC MAE (MWh) | 1.502 | 2.310 |
| Raw feasible fraction | 0% | 0% |
| Repaired maximum energy-balance residual (MW) | 3.55e-15 | 4.00e-15 |
| Repaired mean cost gap to optimum | 14.45% | 22.99% |
| Raw simultaneous interval coverage | 100% | 75% |

The calibrated simultaneous radius is large: about 10.20 MW for flow channels and 10.20 MWh for SOC, with reference-unit normalization. High test coverage therefore does not imply sharp uncertainty estimates. Stress coverage declines below the nominal 90%, illustrating that calibration does not protect against arbitrary distribution shifts.

## Pretraining ablation

| Test metric | Scratch single model | Pretrained single model | Pretrained 3-member ensemble |
|---|---:|---:|---:|
| Raw flow MAE (MW) | 1.155 | 1.175 | 1.153 |
| Repaired flow MAE (MW) | 0.990 | 1.026 | 1.006 |
| Repaired mean cost gap | 16.49% | 17.25% | 14.45% |

**The single-model comparison does not show a pretraining advantage in this pilot.** Ensemble averaging lowers cost gap in this run but adds models and compute. A larger multi-seed data-efficiency experiment is needed before attributing any improvement to pretraining. The project implements the method and measures its limitations rather than asserting an unsupported research result.

## Latency and operational meaning

Warm batched ensemble inference averaged about 0.137 ms per test episode. Direct LP solution averaged 0.792 ms per episode. Constraint repair averaged 3.145 ms per episode. These measurements cover different execution paths; a neural-forward-only timing is not a full operational speedup. On this small benchmark, inference plus repair is slower than directly solving the original LP.

Repair satisfies only the equations and bounds of this linear single-hub model. It does not establish AC-network safety, pipe-pressure feasibility, security under contingencies or HIL readiness. Raw predictions were infeasible under the strict `1e-6` criterion, despite the physics penalty.

The complete workflow and checkpoints can be regenerated locally. Generated arrays and model weights are excluded from source control; this report and the exact measured JSON are included for review.
