"""Petroleum system geological risk (Pg), commercial chance (Pc), and EMV decision analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PROSPECT_PRESETS
from src.volumetrics import run_monte_carlo_volumetrics


def evaluate_prospect_risk(
    eur_samples: np.ndarray,
    pg_factors: dict[str, float],
    mefs: float,
    unit_value: float,
    dev_cost: float,
    well_cost: float,
) -> dict[str, float]:
    """Compute Pg, economic probability above MEFS, Pc, Risked Mean EUR, and EMV."""
    eur = np.asarray(eur_samples, dtype=float)
    pg = float(np.prod(list(pg_factors.values())))
    econ_mask = eur >= float(mefs)
    p_econ_given_g = float(econ_mask.mean())
    pc = pg * p_econ_given_g

    unrisked_mean = float(eur.mean())
    risked_mean = pg * unrisked_mean
    cond_mean_econ = float(eur[econ_mask].mean()) if econ_mask.any() else 0.0

    npv_success = cond_mean_econ * float(unit_value) - float(dev_cost)
    emv = pc * npv_success - (1.0 - pc) * float(well_cost)

    return {
        "pg": pg,
        "p_econ_given_g": p_econ_given_g,
        "pc": pc,
        "unrisked_p50": float(np.percentile(eur, 50)),
        "unrisked_mean": unrisked_mean,
        "risked_mean": risked_mean,
        "cond_mean_econ": cond_mean_econ,
        "npv_success": npv_success,
        "emv": emv,
    }


def evaluate_default_portfolio(n_sim: int = 15000, seed: int = 42) -> pd.DataFrame:
    """Evaluate all 4 exploration prospect presets consistently for portfolio ranking."""
    rows = []
    for name, cfg in PROSPECT_PRESETS.items():
        mc = run_monte_carlo_volumetrics(
            area_km2=cfg["area_km2"],
            thickness_m=cfg["thickness_m"],
            porosity=cfg["porosity"],
            sw=cfg["sw"],
            fvf=cfg["fvf"],
            rf=cfg["rf"],
            fluid_type=cfg["fluid_type"],
            oil_density_t_m3=cfg["oil_density_t_m3"],
            n_sim=n_sim,
            seed=seed,
        )
        rk = evaluate_prospect_risk(
            eur_samples=mc["eur_samples"],
            pg_factors=cfg["pg_factors"],
            mefs=cfg["mefs"],
            unit_value=cfg["unit_value"],
            dev_cost=cfg["dev_cost"],
            well_cost=cfg["well_cost"],
        )
        # Convert gas (10^8 m3) roughly to MMboe (1e8 m3 ≈ 0.629 MMboe) for bubble-size comparability
        eq_factor = 1.0 if cfg["fluid_type"] == "oil" else 0.629
        rows.append(
            {
                "目标区": name,
                "简称": cfg["short_name"],
                "流体类型": "油" if cfg["fluid_type"] == "oil" else "气",
                "Pg (%)": round(rk["pg"] * 100.0, 1),
                "Pc (%)": round(rk["pc"] * 100.0, 1),
                "P50 EUR (MMboe)": round(rk["unrisked_p50"] * eq_factor, 1),
                "风险均值 (MMboe)": round(rk["risked_mean"] * eq_factor, 1),
                "EMV (MM USD)": round(rk["emv"], 1),
            }
        )
    return pd.DataFrame(rows).sort_values("EMV (MM USD)", ascending=False).reset_index(drop=True)
