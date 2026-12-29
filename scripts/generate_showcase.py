"""Generate all 4 showcase figures and print exact verified metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, PROSPECT_PRESETS
from src.petrophysics_pickett import archie_sw, generate_reservoir_pickett_points
from src.plotting import (
    plot_pickett_saturation,
    plot_prospect_risk_portfolio,
    plot_seismic_wedge_tuning,
    plot_volumetric_monte_carlo,
)
from src.risk_analysis import evaluate_default_portfolio, evaluate_prospect_risk
from src.seismic_wedge import simulate_wedge_tuning
from src.volumetrics import run_monte_carlo_volumetrics


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    name = "北海 Block 15/9 ROGALAND 海底扇油藏"
    cfg = PROSPECT_PRESETS[name]

    # 1. Volumetric Monte Carlo
    mc = run_monte_carlo_volumetrics(
        area_km2=cfg["area_km2"],
        thickness_m=cfg["thickness_m"],
        porosity=cfg["porosity"],
        sw=cfg["sw"],
        fvf=cfg["fvf"],
        rf=cfg["rf"],
        fluid_type=cfg["fluid_type"],
        oil_density_t_m3=cfg["oil_density_t_m3"],
        n_sim=20000,
        corr_h_phi=0.35,
        corr_phi_sw=-0.45,
        dist_type="PERT",
        seed=42,
    )
    print("\n=== MONTE CARLO VOLUMETRICS (ROGALAND) ===")
    for k, v in mc["stats"].items():
        print(f"  {k}: {v:.3f}")
    f1 = plot_volumetric_monte_carlo(mc, name, save_path=FIGURES_DIR / "01_ooip_monte_carlo_tornado.png")
    plt.close(f1)

    # 2. Risk & Portfolio
    rk = evaluate_prospect_risk(
        eur_samples=mc["eur_samples"],
        pg_factors=cfg["pg_factors"],
        mefs=cfg["mefs"],
        unit_value=cfg["unit_value"],
        dev_cost=cfg["dev_cost"],
        well_cost=cfg["well_cost"],
    )
    portfolio_df = evaluate_default_portfolio(n_sim=15000, seed=42)
    print("\n=== RISK & PORTFOLIO ===")
    print(rk)
    print(portfolio_df.to_string(index=False))
    f2 = plot_prospect_risk_portfolio(cfg["pg_factors"], rk, portfolio_df, name, save_path=FIGURES_DIR / "02_prospect_risk_portfolio.png")
    plt.close(f2)

    # 3. Archie & Pickett Crossplot
    pts = generate_reservoir_pickett_points(name, n_points=260, seed=42)
    ar = cfg["archie"]
    sw_c = archie_sw(pts["PHI"], pts["RT"], **ar)
    print(f"\n=== PICKETT (ROGALAND) === median Sw={float(sw_c.mean()*100):.1f}% (mean), pay<50%={float((sw_c<0.5).mean()*100):.1f}%")
    f3 = plot_pickett_saturation(pts, ar["a"], ar["rw"], ar["m"], ar["n"], name, save_path=FIGURES_DIR / "03_archie_pickett_plot.png")
    plt.close(f3)

    # 4. 1D Seismic Wedge Tuning
    sm = cfg["seismic"]
    wedge = simulate_wedge_tuning(**sm, max_thick_m=65.0, n_traces=131)
    print(f"\n=== SEISMIC WEDGE (ROGALAND) === R_top={wedge['r_top']:.4f}, lambda={wedge['wavelength_m']:.1f}m, tuning(lambda/4)={wedge['tuning_m']:.1f}m")
    f4 = plot_seismic_wedge_tuning(wedge, name, save_path=FIGURES_DIR / "04_seismic_wedge_tuning.png")
    plt.close(f4)

    print("\n[DONE] All 4 showcase figures saved to figures/")


if __name__ == "__main__":
    main()
