# Data contract and provenance

All bundled experiment data is generated locally by `energyhub.data.scenarios`. No PERSEE data, HIL measurements, proprietary traces or third-party dataset is included. Price and capacity ranges are illustrative; they were not fitted to European infrastructure or market records. Claims of regional representativeness would require additional evidence.

## Input schema

An episode is a finite NumPy array `[hours, 19]`. Each row is one hour. The CLI supports 2–48 hours for generation. Inputs to `build_problem` may have any positive horizon. Capacities must be positive, loads/renewables/prices nonnegative, and battery capacities constant within the episode.

| Index | Feature | Unit |
|---|---|---|
| 0–3 | electric_load, heat_load, gas_load, h2_load | MW |
| 4 | renewable_available | MW |
| 5–7 | electricity_price, gas_price, h2_price | EUR/MWh |
| 8–9 | sin_hour, cos_hour | dimensionless |
| 10–11 | grid_cap, gas_cap | MW input |
| 12–13 | chp_cap, boiler_cap | MW gas input |
| 14–15 | hp_cap, ely_cap | MW electric input |
| 16 | fc_cap | MW electric output |
| 17 | battery_power | MW |
| 18 | battery_energy | MWh |

CHP electric efficiency 0.4, CHP thermal efficiency 0.45, boiler efficiency 0.9, heat-pump COP 3, electrolyzer efficiency 0.7, fuel-cell efficiency 0.5 and battery charge/discharge efficiency 0.95 are fixed in this model. These are assumptions, not inferred measurements.

## Output schema

Dispatch arrays are `[episodes, hours, 12]` with channels:

```text
grid, gas, chp_gas, boiler_gas, heat_pump, electrolyzer,
fuel_cell, renewable, charge, discharge, soc, h2_import
```

All channels are MW except `soc` (MWh). `gas` means total gas import; it includes native demand and conversion consumption. Generated `.npz` files can be loaded using `np.load(path, allow_pickle=False)`.

`dataset.npz` stores five input arrays (`unlabeled`, `train`, `calibration`, `test`, `stress`) and four labeled dispatch arrays (e.g. `train_dispatch`). `metrics.json` records generator configuration, seed, package versions and the saved dataset SHA-256. `history.json` stores per-epoch training losses. `*_predictions.npz` stores ground truth, raw means, repaired outputs and ensemble spread. Checkpoints contain weights, normalization and ordered schemas.

Checksums identify the exact saved file, not a version-independent canonical dataset: archive metadata and numerical library changes can affect bytes. Reproduce with the recorded seed and environment, and compare numerical outputs with appropriate tolerances. No external personal or operational data is collected.

## Future real-data integration

Before adding any external source, record its original URL, license, download date, original checksum, units, timezone, missingness and preprocessing steps. Split at the site/day/scenario-family level before making overlapping time windows. Keep test topology families separate where transfer is being evaluated. Check consistency of carrier units and device efficiencies before sending observations to a network simulator. A future pandapipes adapter should be a separate validated component; none is included here.
