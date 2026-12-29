"""Project paths, geological prospect presets, and publication Matplotlib styling."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures"

# Four realistic exploration prospect presets (Block 15/9 presets calibrated from north-sea-well-log-facies)
PROSPECT_PRESETS: dict[str, dict] = {
    "北海 Block 15/9 ROGALAND 海底扇油藏": {
        "short_name": "ROGALAND\n海底扇",
        "fluid_type": "oil",
        "area_km2": (3.0, 6.5, 12.0),
        "thickness_m": (20.0, 60.0, 105.0),
        "porosity": (0.22, 0.29, 0.36),
        "sw": (0.15, 0.25, 0.40),
        "fvf": (1.18, 1.28, 1.40),      # Bo (m3/m3)
        "rf": (0.28, 0.38, 0.48),       # Recovery factor
        "oil_density_t_m3": 0.84,
        "pg_factors": {"烃源岩 (Source)": 0.90, "储层 (Reservoir)": 0.72, "盖层 (Seal)": 0.90, "圈闭 (Trap)": 0.78, "运聚配置 (Timing)": 0.88},
        "mefs": 40.0,          # MMbbl
        "unit_value": 18.0,    # USD/bbl net margin (post-OPEX/royalty)
        "dev_cost": 450.0,     # MM USD
        "well_cost": 35.0,     # MM USD dry hole
        "archie": {"a": 1.0, "rw": 0.045, "m": 1.95, "n": 2.0},
        "seismic": {"vp_shale": 2650.0, "rho_shale": 2.38, "vp_sand": 2300.0, "rho_sand": 2.12, "f0_hz": 32.0},
    },
    "北海 Block 15/9 VESTLAND 砂岩油藏": {
        "short_name": "VESTLAND\n中侏罗统",
        "fluid_type": "oil",
        "area_km2": (4.0, 9.0, 16.0),
        "thickness_m": (18.0, 55.0, 125.0),
        "porosity": (0.12, 0.17, 0.22),
        "sw": (0.20, 0.32, 0.48),
        "fvf": (1.15, 1.25, 1.38),
        "rf": (0.22, 0.32, 0.42),
        "oil_density_t_m3": 0.86,
        "pg_factors": {"烃源岩 (Source)": 0.95, "储层 (Reservoir)": 0.65, "盖层 (Seal)": 0.92, "圈闭 (Trap)": 0.74, "运聚配置 (Timing)": 0.85},
        "mefs": 35.0,
        "unit_value": 18.0,
        "dev_cost": 420.0,
        "well_cost": 38.0,
        "archie": {"a": 1.0, "rw": 0.04, "m": 2.0, "n": 2.0},
        "seismic": {"vp_shale": 2950.0, "rho_shale": 2.48, "vp_sand": 3250.0, "rho_sand": 2.36, "f0_hz": 30.0},
    },
    "陆相致密砂岩气藏（鄂尔多斯典型）": {
        "short_name": "致密气\n(鄂尔多斯)",
        "fluid_type": "gas",
        "area_km2": (25.0, 60.0, 120.0),
        "thickness_m": (8.0, 22.0, 45.0),
        "porosity": (0.06, 0.10, 0.14),
        "sw": (0.30, 0.45, 0.62),
        "fvf": (0.0040, 0.0050, 0.0065),  # Bg (m3/sm3)
        "rf": (0.45, 0.58, 0.72),
        "oil_density_t_m3": 0.0,
        "pg_factors": {"烃源岩 (Source)": 0.92, "储层 (Reservoir)": 0.70, "盖层 (Seal)": 0.86, "圈闭 (Trap)": 0.82, "运聚配置 (Timing)": 0.90},
        "mefs": 50.0,          # 亿方 (10^8 m3)
        "unit_value": 14.0,    # MM USD per 亿方 (~0.14 USD/m3 net margin)
        "dev_cost": 380.0,
        "well_cost": 12.0,
        "archie": {"a": 1.0, "rw": 0.06, "m": 1.85, "n": 1.9},
        "seismic": {"vp_shale": 3600.0, "rho_shale": 2.55, "vp_sand": 4050.0, "rho_sand": 2.44, "f0_hz": 35.0},
    },
    "海相礁滩碳酸盐岩油藏（塔里木典型）": {
        "short_name": "礁滩灰岩\n(塔里木)",
        "fluid_type": "oil",
        "area_km2": (3.0, 8.0, 18.0),
        "thickness_m": (15.0, 42.0, 90.0),
        "porosity": (0.05, 0.11, 0.20),
        "sw": (0.18, 0.30, 0.50),
        "fvf": (1.20, 1.35, 1.55),
        "rf": (0.18, 0.28, 0.38),
        "oil_density_t_m3": 0.82,
        "pg_factors": {"烃源岩 (Source)": 0.85, "储层 (Reservoir)": 0.55, "盖层 (Seal)": 0.92, "圈闭 (Trap)": 0.68, "运聚配置 (Timing)": 0.78},
        "mefs": 30.0,
        "unit_value": 18.0,
        "dev_cost": 520.0,
        "well_cost": 45.0,
        "archie": {"a": 1.0, "rw": 0.03, "m": 2.15, "n": 2.1},
        "seismic": {"vp_shale": 4100.0, "rho_shale": 2.60, "vp_sand": 5200.0, "rho_sand": 2.58, "f0_hz": 28.0},
    },
}


def configure_matplotlib_style() -> None:
    """Configure crisp publication styling with Windows Chinese font fallback."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.edgecolor": "#34495E",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.color": "#95A5A6",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#BDC3C7",
            "legend.framealpha": 0.92,
        }
    )
