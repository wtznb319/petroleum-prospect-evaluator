"""Correlated Monte Carlo volumetric OOIP/OGIP estimation (PERT & Triangular + Gaussian Copula)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import norm, spearmanr, triang


def _inv_marginal(u: np.ndarray, low: float, mode: float, high: float, dist_type: str = "PERT") -> np.ndarray:
    """Map uniform [0, 1] quantiles through exact PERT or Triangular inverse CDF."""
    u_c = np.clip(u, 1e-6, 1.0 - 1e-6)
    span = high - low
    if span <= 1e-12:
        return np.full_like(u_c, mode, dtype=float)
    mode_c = float(np.clip(mode, low, high))
    if dist_type.upper() == "PERT":
        alpha = 1.0 + 4.0 * (mode_c - low) / span
        beta_p = 1.0 + 4.0 * (high - mode_c) / span
        return low + span * beta_dist.ppf(u_c, alpha, beta_p)
    c = np.clip((mode_c - low) / span, 0.0, 1.0)
    return triang.ppf(u_c, c=c, loc=low, scale=span)


def _compute_inplace_and_eur(
    area_km2: np.ndarray,
    thickness_m: np.ndarray,
    porosity: np.ndarray,
    sw: np.ndarray,
    fvf: np.ndarray,
    rf: np.ndarray,
    fluid_type: str,
    oil_density_t_m3: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute primary in-place, secondary in-place unit, and recoverable EUR arrays."""
    hcpv_m3 = (area_km2 * 1e6) * thickness_m * porosity * (1.0 - sw)
    if fluid_type == "oil":
        # MMbbl primary, 10^4 t secondary
        ooip_mmbbl = (hcpv_m3 / fvf) * 6.28981 / 1e6
        ooip_wt = (hcpv_m3 / fvf) * oil_density_t_m3 / 1e4
        eur_mmbbl = ooip_mmbbl * rf
        return ooip_mmbbl, ooip_wt, eur_mmbbl
    # Gas: 亿方 (10^8 m3) primary, Bcf secondary
    ogip_1e8m3 = (hcpv_m3 / fvf) / 1e8
    ogip_bcf = ogip_1e8m3 * 3.53147
    eur_1e8m3 = ogip_1e8m3 * rf
    return ogip_1e8m3, ogip_bcf, eur_1e8m3


def _build_safe_corr(corr_h_phi: float, corr_phi_sw: float) -> np.ndarray:
    """Build a valid positive-definite 3x3 correlation matrix for (h, phi, Sw)."""
    r_h_sw = float(np.clip(corr_h_phi * corr_phi_sw * 0.6, -0.45, 0.45))
    mat = np.array(
        [
            [1.0, corr_h_phi, r_h_sw],
            [corr_h_phi, 1.0, corr_phi_sw],
            [r_h_sw, corr_phi_sw, 1.0],
        ],
        dtype=float,
    )
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.maximum(eigvals, 1e-4)
    mat_pd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(mat_pd))
    return mat_pd / np.outer(d, d)


def run_monte_carlo_volumetrics(
    area_km2: tuple[float, float, float],
    thickness_m: tuple[float, float, float],
    porosity: tuple[float, float, float],
    sw: tuple[float, float, float],
    fvf: tuple[float, float, float],
    rf: tuple[float, float, float],
    fluid_type: str = "oil",
    oil_density_t_m3: float = 0.84,
    n_sim: int = 20000,
    corr_h_phi: float = 0.35,
    corr_phi_sw: float = -0.45,
    dist_type: str = "PERT",
    seed: int = 42,
) -> dict:
    """Run correlated (Gaussian Copula) and independent Monte Carlo OOIP/OGIP simulations."""
    rng = np.random.default_rng(seed)

    # Independent uniforms for A, FVF, Rf + shared base normals for (h, phi, Sw)
    u_a = rng.random(n_sim)
    u_fvf = rng.random(n_sim)
    u_rf = rng.random(n_sim)
    z_ind = rng.standard_normal((n_sim, 3))

    corr_mat = _build_safe_corr(corr_h_phi, corr_phi_sw)
    L = np.linalg.cholesky(corr_mat)
    u_corr = norm.cdf(z_ind @ L.T)
    u_uncorr = norm.cdf(z_ind)

    a_s = _inv_marginal(u_a, *area_km2, dist_type)
    fvf_s = _inv_marginal(u_fvf, *fvf, dist_type)
    rf_s = _inv_marginal(u_rf, *rf, dist_type)

    h_c = _inv_marginal(u_corr[:, 0], *thickness_m, dist_type)
    phi_c = _inv_marginal(u_corr[:, 1], *porosity, dist_type)
    sw_c = _inv_marginal(u_corr[:, 2], *sw, dist_type)

    h_u = _inv_marginal(u_uncorr[:, 0], *thickness_m, dist_type)
    phi_u = _inv_marginal(u_uncorr[:, 1], *porosity, dist_type)
    sw_u = _inv_marginal(u_uncorr[:, 2], *sw, dist_type)

    inplace_c, inplace_sec_c, eur_c = _compute_inplace_and_eur(
        a_s, h_c, phi_c, sw_c, fvf_s, rf_s, fluid_type, oil_density_t_m3
    )
    inplace_u, _, eur_u = _compute_inplace_and_eur(
        a_s, h_u, phi_u, sw_u, fvf_s, rf_s, fluid_type, oil_density_t_m3
    )

    # Spearman rank correlation sensitivity (Tornado chart)
    drivers = {
        "含油/气面积 (A)": a_s,
        "有效厚度 (h)": h_c,
        "孔隙度 (φ)": phi_c,
        "含水饱和度 (Sw)": sw_c,
        "体积系数 (Bo/Bg)": fvf_s,
        "采收率 (Rf)": rf_s,
    }
    sens_rows = []
    for name, arr in drivers.items():
        rho, _ = spearmanr(arr, eur_c)
        rho_val = 0.0 if not np.isfinite(rho) else float(rho)
        sens_rows.append({"参数": name, "spearman_rho": rho_val})
    sensitivity_df = (
        pd.DataFrame(sens_rows)
        .assign(abs_rho=lambda d: d["spearman_rho"].abs())
        .sort_values("abs_rho", ascending=True)
        .drop(columns=["abs_rho"])
        .reset_index(drop=True)
    )

    unit_primary = "MMbbl" if fluid_type == "oil" else "亿方 (10⁸ m³)"
    unit_secondary = "万吨 (10⁴ t)" if fluid_type == "oil" else "Bcf"
    p90_c, p50_c, p10_c = np.percentile(eur_c, [10, 50, 90])
    p90_u, p50_u, p10_u = np.percentile(eur_u, [10, 50, 90])
    in_p90, in_p50, in_p10 = np.percentile(inplace_c, [10, 50, 90])
    sec_p50 = float(np.percentile(inplace_sec_c, 50))

    return {
        "fluid_type": fluid_type,
        "unit_primary": unit_primary,
        "unit_secondary": unit_secondary,
        "dist_type": dist_type,
        "n_sim": n_sim,
        "inplace_samples": inplace_c,
        "eur_samples": eur_c,
        "eur_indep_samples": eur_u,
        "inputs_df": pd.DataFrame(
            {
                "area_km2": a_s,
                "thickness_m": h_c,
                "porosity": phi_c,
                "sw": sw_c,
                "fvf": fvf_s,
                "rf": rf_s,
                "inplace": inplace_c,
                "eur": eur_c,
            }
        ),
        "sensitivity_df": sensitivity_df,
        "stats": {
            "inplace_p90": float(in_p90),
            "inplace_p50": float(in_p50),
            "inplace_p10": float(in_p10),
            "inplace_mean": float(inplace_c.mean()),
            "inplace_sec_p50": sec_p50,
            "eur_p90": float(p90_c),
            "eur_p50": float(p50_c),
            "eur_p10": float(p10_c),
            "eur_mean": float(eur_c.mean()),
            "p10_p90_ratio": float(p10_c / max(p90_c, 1e-6)),
            "indep_eur_p90": float(p90_u),
            "indep_eur_p50": float(p50_u),
            "indep_eur_p10": float(p10_u),
            "copula_p10_shift_pct": float((p10_c - p10_u) / max(p10_u, 1e-6) * 100.0),
            "copula_p90_shift_pct": float((p90_c - p90_u) / max(p90_u, 1e-6) * 100.0),
        },
    }
