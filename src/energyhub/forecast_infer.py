"""Load the bundled fine-tuned TTM and forecast one 512-hour energy history."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch


def main():
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    from tsfm_public import TinyTimeMixerForPrediction
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default="artifacts/ttm")
    parser.add_argument("--past", required=True, help=".npy [512,8], ordered as forecast_data.CHANNELS")
    parser.add_argument("--output", default="outputs/forecast.npy")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path(args.artifact_dir)
    past = np.load(args.past, allow_pickle=False)
    if past.shape != (512, 8) or not np.isfinite(past).all():
        raise ValueError("Expected finite [512,8] hourly history")
    scaler = np.load(root/"scaler.npz", allow_pickle=False)
    x = torch.tensor((past-scaler["mean"])/scaler["std"], dtype=torch.float32)
    model = TinyTimeMixerForPrediction.from_pretrained(root, local_files_only=True)
    model.eval()
    with torch.no_grad():
        pred = model(past_values=x.unsqueeze(0)).prediction_outputs.numpy()[0]
    pred = pred*scaler["std"]+scaler["mean"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, pred)
    print(f"Saved {pred.shape} forecast to {output}")


if __name__ == "__main__":
    main()
