# BNN and TinyTimeMixer results

Run date: 2026-11-30. Metrics are in [bnn-metrics.json](bnn-metrics.json) and [ttm-metrics.json](ttm-metrics.json). Both tasks use synthetic data, with separate datasets and evaluation criteria.

## Bayesian dispatch

The BNN uses 192 training episodes, 24 calibration episodes, 24 test episodes and 24 stress episodes. Each episode has 12 hourly steps. Training runs for 400 epochs; inference uses 64 weight draws.

| Metric | Test | Stress |
|---|---:|---:|
| Raw flow MAE (MW) | 1.215 | 2.385 |
| Repaired flow MAE (MW) | 1.055 | 2.292 |
| Repaired mean cost gap to optimum | 8.28% | 19.53% |
| Repaired max flow-balance residual (MW) | 5.33e-15 | 5.33e-15 |
| Raw simultaneous interval episode coverage | 83.3% | 37.5% |
| Mean flow interval width (MW) | 148.10 | 188.43 |

Intervals are broad, yet stress coverage is only 37.5%. The current weight-uncertainty approximation misses substantial bias and distribution shift. Raw feasible fraction is zero under the strict criterion; the LP repair enforces the hub constraints.

## TinyTimeMixer fine-tuning

The upstream model is `ibm-granite/granite-timeseries-ttm-r2`, revision `d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f`. It has 805,280 parameters, of which 289,696 are trainable. Decoder and prediction-head adaptation changes 36 pretrained tensors while keeping the backbone frozen. Validation selects epoch 12 of 12.

| Standardized MAE across 8 channels | Test | Stress |
|---|---:|---:|
| Repeating last 24 hours | 0.6947 | 0.6545 |
| Official pretrained checkpoint, zero-shot | 0.3489 | 0.3501 |
| Same checkpoint after fine-tuning | 0.1157 | 0.1205 |

Test standardized MAE falls by 66.8% from zero-shot. Electric-load MAE changes from 0.262 to 0.136 MW, heat-load MAE from 0.330 to 0.140 MW, and electricity-price MAE from 2.109 to 1.034 EUR/MWh. The repeating-day baseline remains slightly better for renewable availability, at 0.338 versus 0.340 MW.

Passing forecasts to the 12-hour dispatch LP gives balance residuals near numerical precision against the forecast inputs. Against observed future loads, the average per-episode maximum residual is 0.394 MW on test and 0.426 MW on stress. Forecast error therefore remains a source of realized imbalance.

The forecasting histories are simple periodic simulations. Realistic data, repeated seeds and controller tests are needed to evaluate the method beyond this example.
