# BNN and actual TTM fine-tuning: measured pilot

Date: 2026-11-30. All numbers below come from the included [BNN metrics](bnn-metrics.json) and [TTM metrics](ttm-metrics.json). All training and evaluation data is synthetic. The tasks and data differ; these are not architecture rankings.

## Bayesian dispatch surrogate

192 training episodes, 24 calibration episodes, 24 test episodes, 24 stress episodes; 12 hourly steps; 400 training epochs and 64 posterior weight draws.

| Metric | Test | Stress |
|---|---:|---:|
| Raw flow MAE (MW) | 1.215 | 2.385 |
| Repaired flow MAE (MW) | 1.055 | 2.292 |
| Repaired mean cost gap to optimum | 8.28% | 19.53% |
| Repaired max flow-balance residual (MW) | 5.33e-15 | 5.33e-15 |
| Raw simultaneous interval episode coverage | 83.3% | 37.5% |
| Mean flow interval width (MW) | 148.10 | 188.43 |

Intervals are currently too broad to be operationally useful, and stress coverage is poor despite their width. Approximate weight uncertainty does not adequately represent systematic bias or arbitrary distribution shifts. The strict raw feasibility fraction is zero; feasibility is obtained through the LP repair. This is a functioning BNN baseline, not a claim of reliable operational uncertainty estimates.

## Fine-tuned IBM TinyTimeMixer

Model: `ibm-granite/granite-timeseries-ttm-r2`, immutable revision `d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f`. 805,280 total parameters; 289,696 trainable parameters; **36 original pretrained tensors changed**. Decoder and prediction head were adapted for 12 epochs; the frozen backbone was retained. Validation chose epoch 12.

| Standardized MAE across 8 channels | Test | Stress |
|---|---:|---:|
| Repeating last 24 hours | 0.6947 | 0.6545 |
| Official pretrained checkpoint, zero-shot | 0.3489 | 0.3501 |
| Same checkpoint after fine-tuning | 0.1157 | 0.1205 |

Test standardized MAE fell by about **66.8%** relative to zero-shot on this synthetic sample. Electric-load MAE fell from 0.262 to 0.136 MW; heat-load MAE from 0.330 to 0.140 MW; electricity-price MAE from 2.109 to 1.034 EUR/MWh. The seasonal baseline remains slightly better on renewable availability (0.338 versus 0.340 MW); adaptation does not win every channel.

With forecasts passed into a 12-hour exact dispatch LP, forecast-model balance residuals are near numerical precision. Against actual test observations, the average per-episode maximum balance residual is **0.394 MW** (stress: **0.426 MW**). Forecast accuracy helps decisions, but the forecast-to-optimization bridge is not physically feasible under arbitrary realized forecast errors.

The forecasting histories are simple synthetic periodic processes. Multiple seeds, realistic data, topology transfer, online errors and controller/HIL experiments remain necessary before research or operational generalization claims.
