"""Archie water saturation equation and Pickett log-log crossplot modeling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PROSPECT_PRESETS


def archie_sw(
    phi: np.ndarray,
    rt: np.ndarray,
    a: float = 1.0,
    rw: float = 0.045,
    m: float = 2.0,
    n: float = 2.0,
) -> np.ndarray:
    """Compute Archie water saturation ``Sw`` clipped to ``[0.0, 1.0]``."""
    phi_arr = np.maximum(np.asarray(phi, dtype=float), 1e-4)
    rt_arr = np.maximum(np.asarray(rt, dtype=float), 1e-4)
    sw_n = (a * rw) / ((phi_arr ** m) * rt_arr)
    sw = np.power(np.maximum(sw_n, 0.0), 1.0 / max(n, 0.1))
    return np.clip(sw, 0.0, 1.0)


def pickett_rt_line(
    phi_grid: np.ndarray,
    sw: float,
    a: float = 1.0,
    rw: float = 0.045,
    m: float = 2.0,
    n: float = 2.0,
) -> np.ndarray:
    """Compute true resistivity ``Rt`` along a constant ``Sw`` iso-saturation line."""
    phi_arr = np.maximum(np.asarray(phi_grid, dtype=float), 1e-4)
    sw_arr = np.maximum(np.asarray(sw, dtype=float), 1e-3)
    return (a * rw) / ((phi_arr ** m) * (sw_arr ** n))


def generate_reservoir_pickett_points(
    preset_name: str,
    n_points: int = 240,
    seed: int = 42,
) -> pd.DataFrame:
    """Synthesize realistic pay-zone, transition-zone, and aquifer (PHI, RT) points for a preset."""
    rng = np.random.default_rng(seed)
    cfg = PROSPECT_PRESETS[preset_name]
    phi_lo, phi_mid, phi_hi = cfg["porosity"]
    ar = cfg["archie"]
    a, rw, m, n = float(ar["a"]), float(ar["rw"]), float(ar["m"]), float(ar["n"])

    n_pay = int(n_points * 0.45)
    n_trans = int(n_points * 0.25)
    n_water = n_points - n_pay - n_trans

    zones = (
        [("油/气层段", n_pay, (cfg["sw"][0], cfg["sw"][1] + 0.06))]
        + [("过渡带", n_trans, (cfg["sw"][1] + 0.08, 0.72))]
        + [("纯水层", n_water, (0.88, 1.00))]
    )

    chunks = []
    for zname, cnt, (sw_lo, sw_hi) in zones:
        phi = np.clip(rng.normal(phi_mid, (phi_hi - phi_lo) * 0.24, size=cnt), max(phi_lo * 0.85, 0.03), min(phi_hi * 1.12, 0.42))
        sw_true = rng.uniform(sw_lo, sw_hi, size=cnt)
        rt_clean = pickett_rt_line(phi, sw_true, a=a, rw=rw, m=m, n=n)
        # Log-normal measurement scatter reflecting heterogeneity & invasion
        rt_obs = rt_clean * np.exp(rng.normal(0.0, 0.16, size=cnt))
        chunks.append(pd.DataFrame({"PHI": phi, "RT": rt_obs, "ZONE": zname}))
    return pd.concat(chunks, ignore_index=True)
