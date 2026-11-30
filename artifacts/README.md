# Ready-to-load research checkpoints

These small artifacts are intentionally versioned so a clone can run inference without retraining. Full generated training datasets, environments and download caches are not committed. All experiments use synthetic data.

| Path | Purpose | License |
|---|---|---|
| `bnn/bnn.pt` | Variational Bayesian 12-hour dispatch model, normalization and calibration multiplier | Project MIT |
| `ttm/model.safetensors` | IBM TTM model after decoder/head adaptation on synthetic energy histories | Upstream Apache-2.0 |
| `ttm/config.json` | Official model architecture configuration saved after fine-tuning | Upstream Apache-2.0 |
| `ttm/scaler.npz` | Eight-channel scaler fitted only on synthetic training histories | Project MIT |
| `ttm/upstream-provenance.json` | Immutable source model revision and original downloaded-file checksums | Metadata |
| `manifest.json` | Checksums of the bundled binary artifacts | Metadata |

**Modification notice:** the IBM TinyTimeMixer decoder and forecast head were fine-tuned by this project on 2026-11-30; the backbone was frozen. The weights are derived from `ibm-granite/granite-timeseries-ttm-r2` revision `d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f`. These are not original upstream weights, nor an IBM-certified model. The original model card and Apache license are preserved in `ttm/`.

Run instructions, exact schemas, measured results and research limitations are in [docs/bnn-ttm.md](../docs/bnn-ttm.md). Dispatch checkpoint loading uses PyTorch `weights_only=True`; TTM uses safetensors and the installed official library, with no remote custom code.
