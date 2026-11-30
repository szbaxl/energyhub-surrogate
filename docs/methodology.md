# Methodology and assumptions

## Dispatch model

Each episode is a sequence of one-hour intervals. Electricity, heat, gas and hydrogen meet at a single hub. Flows are nonnegative and bounded by device capacities; fuels use lower-heating-value energy units. Flows are MW, battery energy is MWh and prices are EUR/MWh. Costs sum hourly imports and a EUR 0.5/MWh battery throughput charge. There are no export revenues or negative prices.

At each interval, with `chp` and `boiler` denoting gas input, `hp` and `ely` denoting electric input, and `fc` denoting electric output:

```text
grid + 0.4 chp + fc + renewable + discharge - hp - ely - charge = electric_load
0.45 chp + 0.9 boiler + 3 hp = heat_load
gas_import - chp - boiler = gas_load
0.7 ely + h2_import - 2 fc = h2_load
soc[t] - soc[t-1] - 0.95 charge + discharge/0.95 = 0
soc[initial] = soc[final] = 0.5 battery_energy
```

`renewable <= renewable_available` allows curtailment. Imported hydrogen has a fixed demo limit of 100 MW. The gas balance covers native gas demand and conversion demand. Battery power and energy limits are constant within each episode; other capacity inputs can be time-varying. The synthetic generator samples capacities once per episode.

This is a continuous linear relaxation: it does not enforce binary commitment, minimum up/down time, ramps, or exclusive battery charging/discharging. Positive prices and losses often discourage simultaneous charge/discharge, but exclusivity is not guaranteed for repaired dispatch. There is no gas/hydrogen blending, hydrogen storage, hydraulic/thermal network, AC network or contingency model.

## Learning pipeline

1. Generate independently seeded unlabeled, train, calibration, test and stress episode sets.
2. Solve train episodes with SciPy `linprog(method="highs")` to obtain dispatch labels. Calibration/test/stress labels are used only for evaluation/calibration.
3. Fit feature standardization using unlabeled and train features only.
4. Pretrain a two-layer, width-48 Transformer by reconstructing 25% randomly masked feature entries. A separate mask channel distinguishes missing input from zero-valued input. A temporal positional encoding supplies ordering.
5. Fine-tune with normalized supervised dispatch error plus a weight-0.1 squared equality residual loss. A sigmoid times capacity gives bounded outputs; exact zero bounds remain zero. Physics residuals are numerically scaled by 10 MW / 10 MWh according to equation type. No explicit optimization-cost term is used in the learning loss.
6. Average independently initialized ensemble members. Use their standard deviation as a descriptive uncertainty signal, not a calibrated probability.
7. Apply minimum scaled L1 repair: minimize `sum_j |dispatch_j - prediction_j| / max(upper_j, 1)` subject to all dispatch LP constraints. Auxiliary absolute-value variables make this another LP. Cost is measured after repair, not minimized by repair.

The self-supervised objective learns temporal context and feature correlations. It does not explicitly learn graph topology and does not prove transfer to new infrastructures. The current architecture's operation is transparent in code, but that is not a completed explainability method.

## Calibration

For each of 24 independent calibration episodes, compute the maximum absolute raw prediction error across all hours and action channels. Flow channels use a reference unit of 1 MW; SOC uses 1 MWh. The resulting score is dimensionless with those chosen units. Select rank `ceil((n+1)(1-alpha))`, with `alpha=0.1`. If the rank exceeds `n`, the radius is infinite rather than claiming an unsupported finite interval.

The returned radius defines simultaneous intervals for the raw dispatch episode. It is not calibrated for repaired predictions. Finite-sample conformal coverage relies on exchangeability; cold/high-price stress cases violate the calibration distribution assumption. A wide interval can cover well while being operationally uninformative. Only 24 evaluation episodes give a noisy estimate of coverage.

## Evaluation protocol

- Flow MAE excludes SOC; SOC MAE is reported separately in MWh.
- Feasibility requires all balances, storage transitions, terminal SOC and bounds to be within `1e-6` in the corresponding MW/MWh units. Raw and repaired feasibility are assessed separately.
- Cost gap is `(repaired_cost - optimal_cost) / max(abs(optimal_cost), 1)`.
- Inference time is warm batched ensemble inference divided by the test episode count. It includes forward passes and simple array conversion, but excludes feature construction, normalization, loading, repair and training. It is not isolated real-time single-episode latency.
- Solver and repair measurements are individual-episode wall times, not batched inference measurements. Tiny-case timing can be dominated by overhead. No fair full-system acceleration claim follows from these values.
- The scratch baseline uses the same architecture, supervised steps, physics weight and seed as pretrained member zero. Compare it with `pretrained_single_member` before considering ensemble effects. Pretraining adds compute, so this is not an equal-total-compute comparison.

Single-seed results are exploratory. A larger study should add multiple seeds, data-efficiency curves, held-out device/topology families, equal-compute ablations, prescriptive cost losses and a fixed real-system test benchmark.
