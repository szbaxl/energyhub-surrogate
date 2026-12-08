# Dispatch model and training

## Equations

Each episode contains one-hour intervals. Electricity, heat, gas and hydrogen meet at one hub. Flows are nonnegative and capacity-bounded. Fuel energy uses lower heating values. Flow units are MW, battery energy is MWh, and prices are EUR/MWh. The objective sums hourly import costs and a EUR 0.5/MWh battery-throughput charge. Prices are nonnegative and exports earn no revenue.

With `chp` and `boiler` as gas input, `hp` and `ely` as electric input, and `fc` as electric output:

```text
grid + 0.4 chp + fc + renewable + discharge - hp - ely - charge = electric_load
0.45 chp + 0.9 boiler + 3 hp = heat_load
gas_import - chp - boiler = gas_load
0.7 ely + h2_import - 2 fc = h2_load
soc[t] - soc[t-1] - 0.95 charge + discharge/0.95 = 0
soc[initial] = soc[final] = 0.5 battery_energy
```

`renewable <= renewable_available` permits curtailment. Hydrogen imports have a 100 MW limit. Battery power and energy limits stay constant within an episode. Other capacities may vary by hour, though the generator samples them once per episode.

The continuous LP omits unit commitment, minimum up/down times, ramps and exclusive charging/discharging. Positive prices and losses discourage simultaneous charging and discharging but do not prohibit it, especially after repair. Network flows, gas/hydrogen blending, hydrogen storage and contingencies are outside the model.

## Learning

1. Generate independently seeded unlabeled, training, calibration, test and stress episodes.
2. Obtain dispatch labels with SciPy `linprog(method="highs")`. Calibration and test labels are reserved for calibration and evaluation.
3. Fit feature scaling on unlabeled and training features.
4. Pretrain a two-layer, width-48 Transformer by reconstructing 25% masked feature entries. A mask channel distinguishes missing values from zeros; positional encoding supplies temporal order.
5. Fine-tune with normalized dispatch error and `0.1 * equality_residual_MSE`. Sigmoid outputs are multiplied by capacity, with zero bounds preserved. Residuals are scaled by 10 MW or 10 MWh. The loss contains no dispatch-cost term.
6. Average independently initialized members and record their standard deviation.
7. Repair predictions by minimizing `sum_j |dispatch_j - prediction_j| / max(upper_j, 1)` subject to the dispatch LP constraints. Auxiliary variables represent absolute values. Repair minimizes distance to the prediction, then its operating cost is measured separately.

Masked reconstruction learns temporal and feature correlations within the hub schema. Topology generalization and dedicated explanation methods are not evaluated.

## Conformal intervals

For each of 24 calibration episodes, use the maximum absolute raw prediction error across hours and channels. Reference units are 1 MW for flows and 1 MWh for SOC. Select rank `ceil((n+1)(1-alpha))` with `alpha=0.1`; a rank above `n` gives an infinite radius.

The radius defines a simultaneous interval for a raw dispatch episode. Coverage relies on exchangeability and does not transfer automatically to repaired predictions or shifted distributions. The cold/high-price stress split tests this limitation. Coverage and interval width are both reported; 24 evaluation episodes give a coarse estimate.

## Metrics and comparisons

- Flow MAE excludes SOC; SOC MAE is reported in MWh.
- Feasibility requires balances, storage transitions, terminal SOC and bounds within `1e-6` in MW/MWh. Raw and repaired predictions are checked separately.
- Cost gap is `(repaired_cost - optimal_cost) / max(abs(optimal_cost), 1)`.
- Warm batched ensemble time is divided by test-episode count. It includes forward passes and array conversion, excluding feature construction, scaling, loading, repair and training. It measures amortized batch throughput.
- Solver and repair times are measured per episode. They include different overheads from batched neural inference.
- The scratch model shares architecture, supervised steps, physics weight and seed with pretrained member zero. Compare those single models before the ensemble. Pretraining adds computation, so total budgets differ.

Results use one training seed. Follow-up comparisons should include repeated seeds, label-count curves, held-out device/topology families and matched total compute. Decision-cost losses and real-system tests would address gaps beyond prediction error.
