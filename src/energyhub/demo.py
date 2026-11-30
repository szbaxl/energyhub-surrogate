"""Run the complete CPU benchmark with disjoint episode splits."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import torch

from .data import scenarios, label
from .model import Surrogate, pretrain, fine_tune, predict
from .physics import ACTIONS, FEATURES, residuals, repair


def conformal_radius(truth, prediction, alpha=.1):
    """Episode-simultaneous absolute error; finite-sample rank with infinity guard."""
    scores = np.max(np.abs(truth-prediction), axis=(1, 2))
    rank = math.ceil((len(scores)+1)*(1-alpha))
    return float(np.sort(scores)[rank-1]) if rank <= len(scores) else float("inf")


def evaluate(problems, truth, raw, solver_times):
    repaired, repair_times = zip(*(repair(p, y) for p, y in zip(problems, raw)))
    repaired = np.stack(repaired)
    opt = np.array([p.c @ y.ravel() for p, y in zip(problems, truth)])
    costs = np.array([p.c @ y.ravel() for p, y in zip(problems, repaired)])
    raw_checks = [residuals(p, y) for p, y in zip(problems, raw)]
    checks = [residuals(p, y) for p, y in zip(problems, repaired)]
    flow_indices = [j for j in range(len(ACTIONS)) if j != 10]
    return {"raw_mae_mw": float(np.mean(np.abs(raw-truth)[:, :, flow_indices])),
            "repaired_mae_mw": float(np.mean(np.abs(repaired-truth)[:, :, flow_indices])),
            "raw_soc_mae_mwh": float(np.mean(np.abs(raw-truth)[:, :, 10])),
            "raw_balance_max_mw": max(r["balance_max_mw"] for r in raw_checks),
            "raw_feasible_fraction": float(np.mean([max(r.values()) <= 1e-6 for r in raw_checks])),
            "repaired_balance_max_mw": max(r["balance_max_mw"] for r in checks),
            "repaired_storage_max_mwh": max(r["storage_max_mwh"] for r in checks),
            "repaired_bound_max_mw": max(r["bound_max_mw"] for r in checks),
            "repaired_cost_gap_mean_pct": float(np.mean((costs-opt)/np.maximum(np.abs(opt), 1))*100),
            "repair_ms_per_episode": float(np.mean(repair_times)*1000),
            "solver_ms_per_episode": float(np.mean(solver_times)*1000)}, repaired


def run(args):
    if args.epochs < 1 or args.pretrain_epochs < 1 or args.ensemble < 2 or args.train < 8:
        raise ValueError("Use positive epochs, train >= 8 and ensemble >= 2")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Independent RNG streams; no time windows from the same episode cross splits.
    splits = {name: scenarios(n, args.horizon, args.seed+i, stress=name == "stress")
              for i, (name, n) in enumerate([("unlabeled", args.train*2), ("train", args.train),
                                             ("calibration", 24), ("test", 24), ("stress", 24)])}
    labeled = {k: label(v) for k, v in splits.items() if k != "unlabeled"}
    # Fit input scaling only on pretraining/training data.
    fit_x = np.concatenate([splits["unlabeled"], splits["train"]])
    mean, std = fit_x.mean(axis=(0, 1)), fit_x.std(axis=(0, 1)).clip(min=1e-5)
    xs = {k: torch.tensor((v-mean)/std, dtype=torch.float32) for k, v in splits.items()}
    predictions = {k: [] for k in ("calibration", "test", "stress")}
    histories = []
    inference_times = []
    models = []
    for member in range(args.ensemble):
        torch.manual_seed(args.seed+member)
        model = Surrogate()
        pre = pretrain(model, xs["unlabeled"], args.pretrain_epochs)
        tune = fine_tune(model, xs["train"], labeled["train"][1], labeled["train"][0], args.epochs)
        for name in predictions:
            predict(model, xs[name], labeled[name][0])  # Warm-up not timed.
            start = time.perf_counter()
            pred = predict(model, xs[name], labeled[name][0])
            elapsed = time.perf_counter()-start
            predictions[name].append(pred)
            if name == "test":
                inference_times.append(elapsed)
        torch.save({"state_dict": model.state_dict(), "mean": torch.tensor(mean),
                    "std": torch.tensor(std), "features": FEATURES, "actions": ACTIONS},
                   out / f"member_{member}.pt")
        histories.append({"pretrain": pre, "fine_tune": tune})
        models.append(model)
        print(f"Member {member+1}/{args.ensemble}: pretrain={pre[-1]:.4f}, fine-tune={tune[-1]:.4f}", flush=True)
    means = {k: np.mean(v, axis=0) for k, v in predictions.items()}
    radius = conformal_radius(labeled["calibration"][1], means["calibration"])
    report = {"scope": "Synthetic hourly linear single-hub dispatch; research prototype",
              "configuration": vars(args),
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "torch": str(torch.__version__),
                              "platform": platform.platform()},
              "conformal": {"alpha": .1, "calibration_episodes": 24,
                            "raw_dispatch_simultaneous_radius_in_1mw_1mwh_units": radius},
              "ensemble_inference_ms_per_episode": sum(inference_times)/24*1000}
    for name in ("test", "stress"):
        ps, truth, times = labeled[name]
        metrics, repaired = evaluate(ps, truth, means[name], times)
        metrics["raw_interval_episode_coverage"] = float(np.mean(np.max(np.abs(truth-means[name]), axis=(1, 2)) <= radius))
        spread = np.std(predictions[name], axis=0)
        metrics["ensemble_std_mean_mw"] = float(spread[:, :, [j for j in range(len(ACTIONS)) if j != 10]].mean())
        metrics["ensemble_soc_std_mean_mwh"] = float(spread[:, :, 10].mean())
        report[name] = metrics
        np.savez_compressed(out / f"{name}_predictions.npz", raw=means[name], repaired=repaired,
                            truth=truth, ensemble_std=np.std(predictions[name], axis=0))
    # Same supervised epochs and physics penalty, without masked pretraining.
    torch.manual_seed(args.seed)
    scratch = Surrogate()
    fine_tune(scratch, xs["train"], labeled["train"][1], labeled["train"][0], args.epochs)
    raw = predict(scratch, xs["test"], labeled["test"][0])
    report["scratch_baseline"], _ = evaluate(labeled["test"][0], labeled["test"][1], raw, labeled["test"][2])
    report["pretrained_single_member"], _ = evaluate(labeled["test"][0], labeled["test"][1], predictions["test"][0], labeled["test"][2])
    report["pretraining_note"] = "Scratch uses equal supervised steps; pretraining adds compute. Single-seed pilot, not proof of transfer benefit."
    np.savez_compressed(out / "dataset.npz", **splits,
                        **{f"{k}_dispatch": v[1] for k, v in labeled.items()})
    report["dataset_sha256"] = hashlib.sha256((out / "dataset.npz").read_bytes()).hexdigest()
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(histories), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/demo")
    parser.add_argument("--train", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--pretrain-epochs", type=int, default=60)
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
