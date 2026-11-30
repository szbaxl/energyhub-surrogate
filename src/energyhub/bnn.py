"""Variational Bayesian neural network; stochastic weights, not MC dropout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import scenarios, label
from .demo import evaluate
from .physics import FEATURES, ACTIONS, K


class BayesianLinear(nn.Module):
    def __init__(self, inputs, outputs, prior_std=.5):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(outputs, inputs))
        self.weight_rho = nn.Parameter(torch.full((outputs, inputs), -5.))
        self.bias_mu = nn.Parameter(torch.zeros(outputs))
        self.bias_rho = nn.Parameter(torch.full((outputs,), -5.))
        nn.init.kaiming_uniform_(self.weight_mu, a=math.sqrt(5))
        self.prior_std = prior_std

    def forward(self, x, sample=True):
        weight, bias = self.weight_mu, self.bias_mu
        if sample:
            weight = weight + F.softplus(self.weight_rho)*torch.randn_like(weight)
            bias = bias + F.softplus(self.bias_rho)*torch.randn_like(bias)
        return F.linear(x, weight, bias)

    def kl(self):
        result = self.weight_mu.new_zeros(())
        for mu, rho in ((self.weight_mu, self.weight_rho), (self.bias_mu, self.bias_rho)):
            std = F.softplus(rho)
            result = result + (torch.log(self.prior_std/std)
                               + (std.square()+mu.square())/(2*self.prior_std**2)-.5).sum()
        return result


class BayesianDispatch(nn.Module):
    def __init__(self, horizon, width=96):
        super().__init__()
        self.horizon, self.width = horizon, width
        self.layers = nn.ModuleList([BayesianLinear(horizon*len(FEATURES), width),
                                     BayesianLinear(width, width), BayesianLinear(width, horizon*K)])

    def forward(self, x, sample=True):
        z = x.flatten(1)
        for layer in self.layers[:-1]:
            z = F.silu(layer(z, sample))
        return torch.sigmoid(self.layers[-1](z, sample)).reshape(-1, self.horizon, K)

    def kl(self):
        return sum(layer.kl() for layer in self.layers)


def train(model, x, truth, problems, epochs=400, observation_std=.08):
    """Gaussian working likelihood on capacity-normalized targets + soft physics.

    NLL averaged across output coordinates; KL scaled by N * output dimension.
    The fixed observation scale is a training hyperparameter, not measured noise.
    """
    upper = torch.tensor(np.stack([p.upper for p in problems]), dtype=torch.float32)
    a = torch.tensor(np.stack([p.a for p in problems]), dtype=torch.float32)
    b = torch.tensor(np.stack([p.b for p in problems]), dtype=torch.float32)
    scale = upper.clamp(min=1.)
    target = torch.tensor(truth, dtype=torch.float32).flatten(1)/scale
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    history = []
    for epoch in range(epochs):
        fraction = model(x).flatten(1)
        dispatch = fraction*upper
        nll = ((dispatch/scale-target).square()/(2*observation_std**2)).mean()
        kl = model.kl()/(len(x)*target.shape[1])
        physics = ((torch.bmm(a, dispatch.unsqueeze(-1)).squeeze(-1)-b)/10.).square().mean()
        loss = nll + kl + .2*physics
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        history.append({"loss": float(loss.detach()), "nll": float(nll.detach()),
                        "scaled_kl": float(kl.detach()), "physics": float(physics.detach())})
        if (epoch+1) % 100 == 0:
            print(f"BNN epoch {epoch+1}: loss={history[-1]['loss']:.4f}", flush=True)
    return history


def posterior_samples(model, x, problems, samples=64):
    if samples < 2:
        raise ValueError("At least two posterior draws are required")
    model.eval()
    upper = np.stack([p.upper.reshape(-1, K) for p in problems])
    with torch.no_grad():
        return np.stack([model(x, sample=True).numpy()*upper for _ in range(samples)])


def calibrated_multiplier(truth, mean, std, alpha=.1, floor=.05):
    scores = np.max(np.abs(truth-mean)/np.maximum(std, floor), axis=(1, 2))
    rank = math.ceil((len(scores)+1)*(1-alpha))
    if rank > len(scores):
        raise ValueError("Not enough calibration episodes for a finite radius")
    return float(np.sort(scores)[rank-1])


def run(args):
    if args.train < 8 or args.epochs < 1 or args.samples < 2:
        raise ValueError("train >= 8, epochs >= 1 and samples >= 2 required")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    splits = {name: scenarios(n, args.horizon, args.seed+i, stress=name == "stress")
              for i, (name, n) in enumerate([("train", args.train), ("calibration", 24),
                                             ("test", 24), ("stress", 24)])}
    labeled = {k: label(v) for k, v in splits.items()}
    mean, std = splits["train"].mean((0, 1)), splits["train"].std((0, 1)).clip(min=1e-5)
    xs = {k: torch.tensor((v-mean)/std, dtype=torch.float32) for k, v in splits.items()}
    model = BayesianDispatch(args.horizon)
    history = train(model, xs["train"], labeled["train"][1], labeled["train"][0], args.epochs)
    draws = {k: posterior_samples(model, xs[k], labeled[k][0], args.samples)
             for k in ("calibration", "test", "stress")}
    means, stds = {k: v.mean(0) for k, v in draws.items()}, {k: v.std(0) for k, v in draws.items()}
    multiplier = calibrated_multiplier(labeled["calibration"][1], means["calibration"], stds["calibration"])
    report = {"configuration": vars(args), "method": "mean-field Gaussian variational weights; analytic KL",
              "torch": str(torch.__version__), "calibration_multiplier": multiplier,
              "uncertainty": "Weight-posterior spread only; intervals calibrated independently. No learned aleatoric noise."}
    for name in ("test", "stress"):
        ps, truth, times = labeled[name]
        report[name], fixed = evaluate(ps, truth, means[name], times)
        half = multiplier*np.maximum(stds[name], .05)
        report[name]["simultaneous_episode_coverage"] = float(np.mean(np.all(np.abs(truth-means[name]) <= half, axis=(1, 2))))
        report[name]["mean_flow_interval_width_mw"] = float((2*half[:, :, [j for j in range(K) if j != 10]]).mean())
        np.savez_compressed(out/f"{name}.npz", raw=means[name], repaired=fixed, truth=truth,
                            posterior_std=stds[name], interval_halfwidth=half)
    torch.save({"state_dict": model.state_dict(), "horizon": args.horizon, "width": model.width,
                "mean": torch.tensor(mean), "std": torch.tensor(std),
                "features": FEATURES, "actions": ACTIONS, "calibration_multiplier": multiplier}, out/"bnn.pt")
    (out/"history.json").write_text(json.dumps(history), encoding="utf-8")
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=192)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/bnn")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
