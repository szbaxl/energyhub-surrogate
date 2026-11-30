"""Linear, hourly energy-hub model. All flows use MW (LHV for fuels)."""
from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import linprog

ACTIONS = ("grid", "gas", "chp_gas", "boiler_gas", "heat_pump", "electrolyzer",
           "fuel_cell", "renewable", "charge", "discharge", "soc", "h2_import")
FEATURES = ("electric_load", "heat_load", "gas_load", "h2_load", "renewable_available",
            "electricity_price", "gas_price", "h2_price", "sin_hour", "cos_hour",
            "grid_cap", "gas_cap", "chp_cap", "boiler_cap", "hp_cap", "ely_cap",
            "fc_cap", "battery_power", "battery_energy")
K = len(ACTIONS)


@dataclass
class Problem:
    features: np.ndarray
    c: np.ndarray
    a: np.ndarray
    b: np.ndarray
    upper: np.ndarray


def build_problem(features):
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("Expected finite [horizon, 19] features")
    if len(x) < 1 or np.any(x[:, :8] < 0) or np.any(x[:, 10:] <= 0):
        raise ValueError("Loads/prices must be nonnegative and capacities positive")
    # Storage capacity is an episode-level infrastructure parameter.
    if not np.allclose(x[:, 17:19], x[0, 17:19]):
        raise ValueError("Battery capacities must be constant within an episode")
    h = len(x)
    a = np.zeros((5 * h + 1, K * h))
    b = np.zeros(5 * h + 1)
    c = np.zeros((h, K))
    upper = np.empty((h, K))
    for t, row in enumerate(x):
        e, heat, gas, h2, ren, pe, pg, ph = row[:8]
        caps = row[10:]
        upper[t] = [caps[0], caps[1], caps[2], caps[3], caps[4], caps[5], caps[6],
                    ren, caps[7], caps[7], caps[8], 100.]
        c[t] = [pe, pg, 0, 0, 0, 0, 0, 0, .5, .5, 0, ph]
        sl = slice(K * t, K * (t + 1))
        a[5*t, sl] = [1, 0, .4, 0, -1, -1, 1, 1, -1, 1, 0, 0]
        a[5*t+1, sl] = [0, 0, .45, .9, 3, 0, 0, 0, 0, 0, 0, 0]
        a[5*t+2, sl] = [0, 1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0]
        a[5*t+3, sl] = [0, 0, 0, 0, 0, .7, -2, 0, 0, 0, 0, 1]
        a[5*t+4, sl] = [0, 0, 0, 0, 0, 0, 0, 0, -.95, 1/.95, 1, 0]
        b[5*t:5*t+4] = [e, heat, gas, h2]
        if t:
            a[5*t+4, K*(t-1)+10] = -1
        else:
            b[5*t+4] = .5 * caps[8]
    a[-1, K*(h-1)+10] = 1
    b[-1] = .5 * x[0, 18]
    return Problem(x, c.ravel(), a, b, upper.ravel())


def solve(problem):
    start = time.perf_counter()
    result = linprog(problem.c, A_eq=problem.a, b_eq=problem.b,
                     bounds=list(zip(np.zeros_like(problem.upper), problem.upper)), method="highs")
    if not result.success:
        raise RuntimeError(f"Dispatch LP failed: {result.message}")
    return result.x.reshape(-1, K), time.perf_counter() - start


def residuals(problem, dispatch):
    y = np.asarray(dispatch).ravel()
    if y.shape != problem.upper.shape or not np.isfinite(y).all():
        raise ValueError("Dispatch must match horizon and contain finite values")
    error = np.abs(problem.a @ y - problem.b)
    flow_rows = [5*t+j for t in range(len(problem.features)) for j in range(4)]
    storage_rows = [5*t+4 for t in range(len(problem.features))] + [len(error)-1]
    return {"balance_max_mw": float(np.max(error[flow_rows])),
            "storage_max_mwh": float(np.max(error[storage_rows])),
            "bound_max_mw": float(max(0., np.max(-y), np.max(y-problem.upper)))}


def repair(problem, prediction):
    """Minimum scaled L1 distance subject to all constraints of this LP.

    This calls an optimizer; feasibility applies only to the simplified model.
    No claim is made that projection is faster than directly solving dispatch.
    """
    y = np.asarray(prediction).ravel()
    if y.shape != problem.upper.shape or not np.isfinite(y).all():
        raise ValueError("Prediction must match horizon and contain finite values")
    n = len(y)
    eye = np.eye(n)
    start = time.perf_counter()
    result = linprog(np.r_[np.zeros(n), 1 / np.maximum(problem.upper, 1.)],
                     A_ub=np.block([[eye, -eye], [-eye, -eye]]), b_ub=np.r_[y, -y],
                     A_eq=np.c_[problem.a, np.zeros_like(problem.a)], b_eq=problem.b,
                     bounds=list(zip(np.zeros(n), problem.upper)) + [(0, None)] * n,
                     method="highs")
    if not result.success:
        raise RuntimeError(f"Repair LP failed: {result.message}")
    dispatch = result.x[:n].reshape(-1, K)
    if max(residuals(problem, dispatch).values()) > 1e-6:
        raise RuntimeError("Repair failed feasibility verification")
    return dispatch, time.perf_counter() - start
