"""Synthetic independent daily episodes; no external data is downloaded."""
import numpy as np
from .physics import build_problem, solve


def scenarios(count, horizon=12, seed=42, stress=False):
    if count < 1 or not 2 <= horizon <= 48:
        raise ValueError("count must be positive; horizon must be in [2,48]")
    rng = np.random.default_rng(seed)
    result = []
    hour = np.arange(horizon) % 24  # One-hour steps, including partial days.
    for _ in range(count):
        scale = rng.uniform(.65, 1.35)
        cold = rng.uniform(.6, 1.5) * (1.6 if stress else 1.)
        e = scale * (7 + 2*np.sin((hour-6)*np.pi/12) + rng.uniform(0, 1, horizon))
        heat = cold * (7 + 2*np.cos(hour*np.pi/12))
        gas = rng.uniform(1, 3, horizon)
        h2 = rng.uniform(.5, 2, horizon)
        ren = np.maximum(0, np.sin((hour-6)*np.pi/12))*rng.uniform(3, 12)
        pe = 75 + 30*np.sin((hour-12)*np.pi/12) + rng.uniform(0, 20, horizon)
        if stress:
            pe *= 1.8
        caps = np.array([30, 45, 15, 20, 8, 6, 5, 4, 12.])
        caps *= rng.uniform(.85, 1.15, len(caps))
        x = np.column_stack([e, heat, gas, h2, ren, pe,
                             np.full(horizon, rng.uniform(25, 50)),
                             np.full(horizon, rng.uniform(100, 160)),
                             np.sin(hour*np.pi/12), np.cos(hour*np.pi/12),
                             np.tile(caps, (horizon, 1))])
        result.append(x)
    return np.stack(result)


def label(xs):
    problems = [build_problem(x) for x in xs]
    solved = [solve(p) for p in problems]
    return problems, np.stack([s[0] for s in solved]), np.array([s[1] for s in solved])
