"""Predict and repair dispatch for one externally supplied feature episode."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import Surrogate, predict
from .physics import build_problem, repair, residuals, FEATURES, ACTIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True, help=".npy array [hours, 19], see docs/data.md")
    parser.add_argument("--output", default="outputs/inference.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if tuple(checkpoint["features"]) != FEATURES or tuple(checkpoint["actions"]) != ACTIONS:
        raise ValueError("Checkpoint schema does not match this package")
    features = np.load(args.features, allow_pickle=False)
    p = build_problem(features)
    x = (torch.tensor(features, dtype=torch.float32)-checkpoint["mean"].float())/checkpoint["std"].float()
    if "horizon" in checkpoint:
        from .bnn import BayesianDispatch, posterior_samples
        model = BayesianDispatch(checkpoint["horizon"], checkpoint["width"])
        if len(features) != checkpoint["horizon"]:
            raise ValueError("BNN episode length must match its training horizon")
    else:
        model = Surrogate()
    model.load_state_dict(checkpoint["state_dict"])
    if "horizon" in checkpoint:
        raw = posterior_samples(model, x.unsqueeze(0), [p], samples=64).mean(0)[0]
    else:
        raw = predict(model, x.unsqueeze(0), [p])[0]
    fixed, elapsed = repair(p, raw)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"actions": ACTIONS, "raw": raw.tolist(), "repaired": fixed.tolist(),
                                  "raw_residuals": residuals(p, raw),
                                  "repaired_residuals": residuals(p, fixed),
                                  "repair_ms": elapsed*1000}, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
