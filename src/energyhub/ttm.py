"""Fine-tune actual IBM TinyTimeMixer weights for upstream energy forecasting."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .forecast_data import CHANNELS, forecast_episodes
from .physics import build_problem, solve, residuals


def forecast_metrics(truth, pred, std):
    mae = np.mean(np.abs(truth-pred), axis=(0, 1))
    return {"mae_by_channel": dict(zip(CHANNELS, mae.astype(float).tolist())),
            "standardized_mae": float(np.mean(np.abs(truth-pred)/std))}


def forecast_to_dispatch(prediction, actual):
    """Exact LP on forecasts; actual-load residual demonstrates forecast risk."""
    results = []
    for pred, truth in zip(prediction, actual):
        h = min(12, len(pred))
        hour = np.arange(h)
        fixed = np.column_stack([np.sin(hour*np.pi/12), np.cos(hour*np.pi/12),
                                 np.tile([30, 45, 15, 20, 8, 6, 5, 4, 12.], (h, 1))])
        p = build_problem(np.c_[np.maximum(pred[:h], 0), fixed])
        y, _ = solve(p)
        actual_p = build_problem(np.c_[truth[:h], fixed])
        results.append({"forecast_balance_max_mw": residuals(p, y)["balance_max_mw"],
                        "actual_balance_max_mw": residuals(actual_p, y)["balance_max_mw"],
                        "planned_cost_eur": float(p.c@y.ravel())})
    return {"scope": "Exact LP on the first 12 forecast hours, not a learned optimization surrogate",
            "mean_actual_balance_max_mw": float(np.mean([r["actual_balance_max_mw"] for r in results])),
            "max_forecast_balance_max_mw": max(r["forecast_balance_max_mw"] for r in results)}


def run(args):
    # Optional imports: the BNN and base project do not need transformers.
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    from tsfm_public import TinyTimeMixerForPrediction
    import transformers
    if args.train < 4 or args.epochs < 1 or args.batch_size < 1:
        raise ValueError("train >= 4, positive epochs and batch size required")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    source = Path(args.model_path)
    provenance = json.loads((source/"provenance.json").read_text(encoding="utf-8"))
    for filename, expected in provenance["sha256"].items():
        if hashlib.sha256((source/filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Snapshot checksum mismatch: {filename}")
    model, loading = TinyTimeMixerForPrediction.from_pretrained(str(source), local_files_only=True,
                                                               output_loading_info=True)
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise ValueError(f"Pretrained checkpoint did not load completely: {loading}")
    if model.config.context_length != 512 or model.config.prediction_length != 96:
        raise ValueError("This experiment expects the pinned 512-context/96-output model")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    splits = {name: forecast_episodes(n, seed=args.seed+i, stress=name == "stress")
              for i, (name, n) in enumerate([("train", args.train), ("validation", 8),
                                             ("test", 16), ("stress", 16)])}
    mean = splits["train"][0].mean((0, 1))
    std = splits["train"][0].std((0, 1)).clip(min=1e-4)
    normalized = {k: (torch.tensor((past-mean)/std), torch.tensor((future-mean)/std))
                  for k, (past, future) in splits.items()}

    def predict(name):
        model.eval()
        parts = []
        with torch.no_grad():
            for x in normalized[name][0].split(args.batch_size):
                parts.append(model(past_values=x).prediction_outputs.numpy())
        return np.concatenate(parts)*std+mean

    zero = {k: predict(k) for k in ("test", "stress")}
    # Update pretrained decoder and forecast head; preserve the pretrained backbone.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith("backbone."))
    initial = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
    train_x, train_y = normalized["train"]
    best_loss, best_state, best_epoch = float("inf"), None, 0
    history = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        model.backbone.eval()  # Frozen backbone dropout is disabled during adaptation.
        losses = []
        for indices in torch.randperm(len(train_x)).split(args.batch_size):
            output = model(past_values=train_x[indices], future_values=train_y[indices])
            loss = output.loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            vx, vy = normalized["validation"]
            validation = float(model(past_values=vx, future_values=vy).loss)
        history.append({"train_loss": float(np.mean(losses)), "validation_loss": validation})
        if validation < best_loss:
            best_loss, best_state, best_epoch = validation, copy.deepcopy(model.state_dict()), epoch+1
        print(f"TTM epoch {epoch+1}/{args.epochs}: validation={validation:.5f}", flush=True)
    model.load_state_dict(best_state)
    changed = [name for name, p in model.named_parameters() if name in initial and not torch.equal(p.detach(), initial[name])]
    if not changed:
        raise RuntimeError("No pretrained parameter changed; fine-tuning was not performed")
    report = {"configuration": vars(args), "pretrained_source": provenance,
              "loading_info": loading, "torch": str(torch.__version__), "transformers": transformers.__version__,
              "total_parameters": sum(p.numel() for p in model.parameters()),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "changed_pretrained_tensors": len(changed), "changed_parameter_names": changed,
              "best_validation_epoch": best_epoch, "training_seconds": time.perf_counter()-start,
              "task": "8-channel energy forecasting, 512 past hours -> 96 future hours; synthetic independent episodes"}
    for name in ("test", "stress"):
        pred = predict(name)
        past, truth = splits[name]
        seasonal = np.tile(past[:, -24:], (1, 4, 1))
        report[name] = {"zero_shot": forecast_metrics(truth, zero[name], std),
                        "fine_tuned": forecast_metrics(truth, pred, std),
                        "seasonal_naive_24h": forecast_metrics(truth, seasonal, std),
                        "dispatch_bridge": forecast_to_dispatch(pred, truth)}
        np.savez_compressed(out/f"{name}.npz", truth=truth, zero_shot=zero[name], fine_tuned=pred, seasonal_naive=seasonal)
    model.save_pretrained(out/"fine_tuned", safe_serialization=True)
    np.savez_compressed(out/"scaler.npz", mean=mean, std=std)
    np.savez_compressed(out/"dataset.npz", **{f"{k}_{part}": v[i] for k, v in splits.items()
                                             for i, part in enumerate(("past", "future"))})
    report["dataset_sha256"] = hashlib.sha256((out/"dataset.npz").read_bytes()).hexdigest()
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (out/"history.json").write_text(json.dumps(history), encoding="utf-8")
    print(json.dumps({"changed_pretrained_tensors": len(changed), "best_epoch": best_epoch,
                      "test": report["test"]}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="vendor-cache/ttm")
    parser.add_argument("--output", default="outputs/ttm")
    parser.add_argument("--train", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
