"""Compact temporal transformer with masked reconstruction pretraining."""
import math
import numpy as np
import torch
from torch import nn
from .physics import FEATURES, K


class Surrogate(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.embed = nn.Linear(len(FEATURES)*2, width)
        layer = nn.TransformerEncoderLayer(width, 4, width*2, dropout=0.,
                                           batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.reconstruction = nn.Linear(width, len(FEATURES))
        self.dispatch = nn.Linear(width, K)

    def forward(self, x, mask=None, reconstruct=False):
        if mask is None:
            mask = torch.zeros_like(x, dtype=torch.bool)
        z = self.embed(torch.cat([x.masked_fill(mask, 0.), mask.float()], dim=-1))
        # Continuous positional encoding supports different horizon lengths.
        pos = torch.arange(x.shape[1], device=x.device)[:, None]
        freq = torch.exp(torch.arange(0, z.shape[-1], 2, device=x.device)*(-math.log(10000.)/z.shape[-1]))
        encoding = torch.zeros((x.shape[1], z.shape[-1]), device=x.device)
        encoding[:, 0::2], encoding[:, 1::2] = torch.sin(pos*freq), torch.cos(pos*freq)
        z = self.encoder(z + encoding)
        return self.reconstruction(z) if reconstruct else torch.sigmoid(self.dispatch(z))


def pretrain(model, x, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    model.train()
    history = []
    for _ in range(epochs):
        mask = torch.rand_like(x) < .25
        if not mask.any():
            mask[0, 0, 0] = True
        loss = (model(x, mask, True)[mask] - x[mask]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return history


def fine_tune(model, x, targets, problems, epochs, physics_weight=.1):
    upper = torch.tensor(np.stack([p.upper for p in problems]), dtype=torch.float32)
    a = torch.tensor(np.stack([p.a for p in problems]), dtype=torch.float32)
    b = torch.tensor(np.stack([p.b for p in problems]), dtype=torch.float32)
    target = torch.tensor(targets, dtype=torch.float32).flatten(1) / upper.clamp(min=1.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    history = []
    model.train()
    for _ in range(epochs):
        fraction = model(x).flatten(1)
        y = fraction * upper
        supervised = ((y / upper.clamp(min=1.)) - target).square().mean()
        physics = ((torch.bmm(a, y.unsqueeze(-1)).squeeze(-1)-b)/10.).square().mean()
        loss = supervised + physics_weight*physics
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        history.append(float(loss.detach()))
    return history


def predict(model, x, problems):
    model.eval()
    with torch.no_grad():
        fractions = model(x).cpu().numpy()
    return fractions * np.stack([p.upper.reshape(-1, K) for p in problems])
