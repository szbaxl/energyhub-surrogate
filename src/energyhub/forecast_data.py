"""Independent hourly histories for TSFM fine-tuning; entirely synthetic."""
import numpy as np

CHANNELS = ("electric_load", "heat_load", "gas_load", "h2_load", "renewable_available",
            "electricity_price", "gas_price", "h2_price")


def forecast_episodes(count, seed=42, context=512, horizon=96, stress=False):
    if count < 1 or context < 24 or horizon < 1:
        raise ValueError("Invalid forecast episode dimensions")
    rng = np.random.default_rng(seed)
    result = []
    t = np.arange(context+horizon)
    for _ in range(count):
        phase = rng.integers(0, 24)
        daily = 2*np.pi*(t+phase)/24
        weekly = np.sin(2*np.pi*t/168+rng.uniform(0, 2*np.pi))
        scale = rng.uniform(.8, 1.2)
        cold = rng.uniform(.8, 1.3)*(1.5 if stress else 1.)
        cloud = np.clip(.8+.12*np.sin(t/40)+rng.normal(0, .03, len(t)), .3, 1.)
        series = np.column_stack([
            scale*(8+2*np.sin(daily-1)+.6*weekly),
            cold*(8+2*np.cos(daily)+.7*weekly),
            2+.3*np.cos(daily)+.15*weekly,
            1.2+.2*np.sin(daily)+.08*weekly,
            np.maximum(0, np.sin(daily-np.pi/2))*9*cloud,
            (80+25*np.sin(daily-2)+5*weekly)*(1.7 if stress else 1.),
            35+2*weekly+np.cos(daily),
            130+8*weekly+3*np.sin(daily)])
        noise = rng.normal(size=series.shape)*np.array([.15, .15, .03, .02, .1, 1., .3, .8])
        result.append(np.maximum(series+noise, 0))
    all_values = np.stack(result).astype(np.float32)
    return all_values[:, :context], all_values[:, context:]
