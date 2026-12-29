"""Publication-grade figures for volumetric Monte Carlo, risk, Pickett, and seismic wedge."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import configure_matplotlib_style
from src.petrophysics_pickett import archie_sw, pickett_rt_line


def _save_if_requested(fig: plt.Figure, save_path: Path | str | None) -> None:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")


def plot_volumetric_monte_carlo(
    mc_res: dict,
    title: str,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 2x2 SPE-PRMS Monte Carlo OOIP/OGIP dashboard with Copula comparison & Tornado."""
    configure_matplotlib_style()
    st = mc_res["stats"]
    eur = mc_res["eur_samples"]
    eur_u = mc_res["eur_indep_samples"]
    unit = mc_res["unit_primary"]

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.6))
    fig.subplots_adjust(hspace=0.33, wspace=0.26, top=0.89, bottom=0.08)
    fig.suptitle(
        f"{title} — 容积法蒙特卡洛储量评估 ({mc_res['dist_type']} · N={mc_res['n_sim']:,})",
        fontsize=14.8,
        fontweight="bold",
        y=0.955,
    )

    # (a) EUR PDF Histogram
    ax = axes[0, 0]
    p_hi = float(np.percentile(eur, 99.2))
    ax.hist(eur[eur <= p_hi], bins=48, density=True, color="#2E86C1", alpha=0.72, edgecolor="white", lw=0.4)
    for label, val, col, ls in [
        (f"P90: {st['eur_p90']:.1f}", st["eur_p90"], "#C0392B", "--"),
        (f"P50: {st['eur_p50']:.1f}", st["eur_p50"], "#27AE60", "-"),
        (f"均值: {st['eur_mean']:.1f}", st["eur_mean"], "#8E44AD", "-."),
        (f"P10: {st['eur_p10']:.1f}", st["eur_p10"], "#E67E22", "--"),
    ]:
        ax.axvline(val, color=col, lw=1.8, ls=ls, label=f"{label} {unit}")
    ax.set_xlabel(f"可采储量 EUR ({unit})", fontsize=9.8)
    ax.set_ylabel("概率密度", fontsize=9.8)
    ax.set_title("(a) 可采储量概率密度分布 (PDF)", fontsize=11.4, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.0)

    # (b) SPE-PRMS Exceedance Curve (Correlated Copula vs Independent)
    ax = axes[0, 1]
    qs = np.linspace(0.5, 99.5, 199)
    vals_c = np.percentile(eur, 100.0 - qs)
    vals_u = np.percentile(eur_u, 100.0 - qs)
    ax.plot(vals_c, qs, color="#1F618D", lw=2.2, label="高斯 Copula 相关抽样")
    ax.plot(vals_u, qs, color="#7F8C8D", lw=1.8, ls="--", label="参数独立抽样 (对照)")
    for y_prob, x_val, lbl, col in [
        (90, st["eur_p90"], "P90", "#C0392B"),
        (50, st["eur_p50"], "P50", "#27AE60"),
        (10, st["eur_p10"], "P10", "#E67E22"),
    ]:
        ax.scatter([x_val], [y_prob], color=col, s=58, zorder=5, edgecolors="black", linewidths=0.6)
        ax.axhline(y_prob, color=col, lw=0.7, ls=":", alpha=0.65)
        ax.annotate(f"{lbl}: {x_val:.1f}", xy=(x_val, y_prob), xytext=(8, 4), textcoords="offset points", fontsize=8.0, fontweight="bold", color=col)
    ax.set_xlim(0, p_hi)
    ax.set_ylim(0, 104)
    ax.set_xlabel(f"可采储量 EUR ({unit})", fontsize=9.8)
    ax.set_ylabel("超越概率 P(EUR ≥ x) (%)", fontsize=9.8)
    ax.set_title(
        f"(b) SPE-PRMS 期望曲线（相关性使 P10 偏移 {st['copula_p10_shift_pct']:+.1f}%）",
        fontsize=11.1,
        fontweight="bold",
        pad=8,
    )
    ax.legend(loc="upper right", fontsize=8.2)

    # (c) Tornado Sensitivity Chart (Spearman Rank Correlation)
    ax = axes[1, 0]
    sdf = mc_res["sensitivity_df"]
    rhos = sdf["spearman_rho"].to_numpy()
    colors = ["#27AE60" if r >= 0 else "#E74C3C" for r in rhos]
    bars = ax.barh(range(len(sdf)), rhos, color=colors, edgecolor="#34495E", lw=0.6)
    ax.axvline(0.0, color="#2C3E50", lw=1.0)
    ax.set_xlim(-1.05, 1.05)
    ax.set_yticks(range(len(sdf)))
    ax.set_yticklabels(sdf["参数"].tolist(), fontsize=9.2, fontweight="bold")
    for bar, r in zip(bars, rhos):
        offset = 0.03 if r >= 0 else -0.03
        ha = "left" if r >= 0 else "right"
        ax.text(r + offset, bar.get_y() + bar.get_height() / 2, f"{r:+.2f}", va="center", ha=ha, fontsize=8.2, fontweight="bold", color="#1B2631")
    ax.set_xlabel("Spearman 秩相关系数（正=增储，负=减储）", fontsize=9.5)
    ax.set_title("(c) 储量不确定性龙卷风敏感性图 (Tornado)", fontsize=11.4, fontweight="bold", pad=8)

    # (d) Key Input Joint Scatter (PHI vs EUR colored by Sw)
    ax = axes[1, 1]
    idf = mc_res["inputs_df"].sample(n=min(3000, len(mc_res["inputs_df"])), random_state=42)
    sc = ax.scatter(idf["porosity"], idf["eur"], c=idf["sw"], cmap="coolwarm_r", s=12, alpha=0.58, edgecolors="none", rasterized=True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.025)
    cb.set_label("含水饱和度 Sw", fontsize=9)
    ax.set_xlabel("孔隙度 φ (v/v)", fontsize=9.8)
    ax.set_ylabel(f"可采储量 EUR ({unit})", fontsize=9.8)
    ax.set_title("(d) 孔隙度–含水饱和度联动对储量的影响", fontsize=11.4, fontweight="bold", pad=8)

    _save_if_requested(fig, save_path)
    return fig


def plot_prospect_risk_portfolio(
    pg_factors: dict[str, float],
    risk_summary: dict[str, float],
    portfolio_df: pd.DataFrame,
    prospect_name: str,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 1x2 figure: 5-Factor Petroleum System Radar + Portfolio EMV Bubble Chart."""
    configure_matplotlib_style()
    fig = plt.figure(figsize=(15.6, 6.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.28], wspace=0.26, left=0.06, right=0.96, top=0.74, bottom=0.13)
    fig.suptitle(
        f"含油气系统地质成功概率 (Pg = {risk_summary['pg']*100:.1f}%) 与多圈闭组合决策排序",
        fontsize=14.8,
        fontweight="bold",
        y=0.955,
    )

    # (a) Polar Radar Chart
    ax_r = fig.add_subplot(gs[0, 0], projection="polar")
    labels = list(pg_factors.keys())
    vals = list(pg_factors.values())
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    vals_c = vals + vals[:1]
    angles_c = angles + angles[:1]
    ax_r.plot(angles_c, vals_c, color="#2980B9", lw=2.2, marker="o", ms=7)
    ax_r.fill(angles_c, vals_c, color="#5DADE2", alpha=0.35)
    ax_r.set_theta_offset(np.pi / 2)
    ax_r.set_theta_direction(-1)
    ax_r.set_xticks(angles)
    ax_r.set_xticklabels(labels, fontsize=8.6, fontweight="bold")
    ax_r.tick_params(axis="x", pad=10)
    ax_r.set_ylim(0, 1.05)
    ax_r.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax_r.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.5)
    ax_r.set_title(
        f"(a) {prospect_name}\nPg={risk_summary['pg']*100:.1f}% | Pc={risk_summary['pc']*100:.1f}% | EMV=${risk_summary['emv']:.0f}M",
        fontsize=9.8,
        fontweight="bold",
        pad=26,
    )

    # (b) Portfolio Risk vs Reward Bubble Chart
    ax_b = fig.add_subplot(gs[0, 1])
    sizes = np.clip(portfolio_df["风险均值 (MMboe)"].to_numpy() * 14.0, 120, 1500)
    sc = ax_b.scatter(
        portfolio_df["Pg (%)"],
        portfolio_df["P50 EUR (MMboe)"],
        s=sizes,
        c=portfolio_df["EMV (MM USD)"],
        cmap="RdYlGn",
        alpha=0.88,
        edgecolors="#1B2631",
        linewidths=1.2,
        zorder=4,
    )
    cb = fig.colorbar(sc, ax=ax_b, fraction=0.046, pad=0.025)
    cb.set_label("期望货币价值 EMV (MM USD)", fontsize=9)
    for _, r in portfolio_df.iterrows():
        ax_b.annotate(
            f"{r['简称'].replace(chr(10), ' ')}\nEMV=${r['EMV (MM USD)']:.0f}M",
            xy=(r["Pg (%)"], r["P50 EUR (MMboe)"]),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color="#1B2631",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.86, "edgecolor": "#BDC3C7", "lw": 0.6},
            zorder=5,
        )
    x_min = max(0, float(portfolio_df["Pg (%)"].min()) - 8)
    x_max = min(100, float(portfolio_df["Pg (%)"].max()) + 10)
    y_max = float(portfolio_df["P50 EUR (MMboe)"].max()) * 1.28
    ax_b.set_xlim(x_min, x_max)
    ax_b.set_ylim(0, y_max)
    ax_b.set_xlabel("综合地质成功概率 Pg (%)", fontsize=10)
    ax_b.set_ylabel("无风险 P50 EUR (MMboe 油当量)", fontsize=10)
    ax_b.set_title("(b) 多圈闭勘探组合评价气泡图（气泡大小=风险均值）", fontsize=11.3, fontweight="bold", pad=10)

    _save_if_requested(fig, save_path)
    return fig


def plot_pickett_saturation(
    points_df: pd.DataFrame,
    a: float,
    rw: float,
    m: float,
    n: float,
    title: str,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 1x2 Archie/Pickett log-log crossplot + exponent sensitivity analysis."""
    configure_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.4))
    fig.subplots_adjust(wspace=0.25, top=0.83, bottom=0.14)
    fig.suptitle(
        f"{title} — Archie 含水饱和度与 Pickett 双对数交会图 (a={a}, Rw={rw}, m={m}, n={n})",
        fontsize=14.2,
        fontweight="bold",
        y=0.95,
    )

    # (a) Classic Log-Log Pickett Plot
    ax = axes[0]
    zone_colors = {"油/气层段": "#E74C3C", "过渡带": "#F39C12", "纯水层": "#2980B9"}
    for zname, grp in points_df.groupby("ZONE"):
        ax.scatter(
            grp["PHI"],
            grp["RT"],
            s=28,
            alpha=0.72,
            color=zone_colors.get(str(zname), "#7F8C8D"),
            edgecolors="white",
            linewidths=0.3,
            label=str(zname),
            zorder=4,
        )
    phi_grid = np.logspace(np.log10(0.03), np.log10(0.45), 100)
    for sw_val, ls, col in [(1.0, "-", "#1F618D"), (0.75, "--", "#148F77"), (0.50, "-.", "#D68910"), (0.25, ":", "#C0392B")]:
        rt_line = pickett_rt_line(phi_grid, sw_val, a=a, rw=rw, m=m, n=n)
        ax.plot(phi_grid, rt_line, color=col, ls=ls, lw=1.7, label=f"Sw = {int(sw_val*100)}%", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.03, 0.45)
    ax.set_ylim(0.1, 1000)
    ax.set_xlabel("孔隙度 φ (v/v，对数坐标)", fontsize=10)
    ax.set_ylabel("真电阻率 Rt (ohm·m，对数坐标)", fontsize=10)
    ax.set_title("(a) 经典 Pickett 双对数等饱和度交会图", fontsize=11.4, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.6, ncol=2)

    # (b) Calculated Sw Distribution & Cementation Exponent (m) Sensitivity
    ax = axes[1]
    sw_calc = archie_sw(points_df["PHI"].to_numpy(), points_df["RT"].to_numpy(), a=a, rw=rw, m=m, n=n)
    ax.hist(sw_calc * 100.0, bins=24, color="#5DADE2", alpha=0.65, edgecolor="white", lw=0.5, label=f"当前 m={m:.2f} 分布")
    ax.axvline(50.0, color="#C0392B", lw=1.5, ls="--", label="油/水层经验界限 Sw=50%")
    pay_pct = float((sw_calc < 0.50).mean() * 100.0)
    for dm, col in [(-0.20, "#27AE60"), (0.20, "#8E44AD")]:
        sw_alt = archie_sw(points_df["PHI"].to_numpy(), points_df["RT"].to_numpy(), a=a, rw=rw, m=max(1.2, m + dm), n=n)
        ax.axvline(float(np.median(sw_alt) * 100.0), color=col, lw=1.4, ls=":", label=f"m={m+dm:.2f} 中位 Sw={np.median(sw_alt)*100:.1f}%")
    ax.text(
        0.03,
        0.96,
        f"中位 Sw = {np.median(sw_calc)*100:.1f}%\n有效油气层占比 (Sw<50%) = {pay_pct:.1f}%",
        transform=ax.transAxes,
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color="#1B2631",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.90, "edgecolor": "#2980B9", "lw": 0.8},
    )
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 42)
    ax.set_xlabel("Archie 计算含水饱和度 Sw (%)", fontsize=10)
    ax.set_ylabel("采样点频数", fontsize=10)
    ax.set_title("(b) 含水饱和度分布与胶结指数 m 敏感性", fontsize=11.4, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.8)

    _save_if_requested(fig, save_path)
    return fig


def plot_seismic_wedge_tuning(
    wedge_res: dict,
    title: str,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 2x2 1D synthetic seismic wedge model & Widess tuning analysis figure."""
    configure_matplotlib_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.6))
    fig.subplots_adjust(hspace=0.33, wspace=0.24, top=0.89, bottom=0.08)
    fig.suptitle(
        f"{title} — 雷克子波合成地震楔状模型（f0 = {wedge_res['f0_hz']:.0f} Hz · 调谐厚度 λ/4 = {wedge_res['tuning_m']:.1f} m）",
        fontsize=14.5,
        fontweight="bold",
        y=0.955,
    )

    # (a) Ricker Wavelet & Spectrum
    ax = axes[0, 0]
    ax.plot(wedge_res["t_wave_ms"], wedge_res["wavelet"], color="#1F618D", lw=2.0, label="零相位 Ricker 子波")
    ax.fill_between(wedge_res["t_wave_ms"], 0, wedge_res["wavelet"], where=(wedge_res["wavelet"] >= 0), color="#5DADE2", alpha=0.45)
    ax.fill_between(wedge_res["t_wave_ms"], wedge_res["wavelet"], 0, where=(wedge_res["wavelet"] < 0), color="#E6B0AA", alpha=0.45)
    ax.set_xlim(-60, 60)
    ax.set_xlabel("时间 (ms)", fontsize=9.8)
    ax.set_ylabel("归一化振幅", fontsize=9.8)
    ax.set_title(
        f"(a) 零相位 Ricker 子波（顶反射 R={wedge_res['r_top']:+.3f}，波长 λ={wedge_res['wavelength_m']:.1f} m）",
        fontsize=10.8,
        fontweight="bold",
        pad=8,
    )
    ax.legend(loc="upper right", fontsize=8.2)

    # (b) 2D Acoustic Impedance Wedge
    ax = axes[0, 1]
    h_arr = wedge_res["thicknesses"]
    t_ms = wedge_res["t_ms"]
    im = ax.imshow(
        wedge_res["ai_section"] / 1000.0,
        aspect="auto",
        cmap="viridis",
        extent=[h_arr[0], h_arr[-1], t_ms[-1], t_ms[0]],
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cb.set_label("声阻抗 AI (km/s·g/cm³)", fontsize=8.8)
    ax.axvline(wedge_res["tuning_m"], color="#F4D03F", lw=1.6, ls="--", label=f"λ/4 = {wedge_res['tuning_m']:.1f} m")
    ax.set_xlabel("砂体真厚度 h (m)", fontsize=9.8)
    ax.set_ylabel("双程旅行时 TWT (ms)", fontsize=9.8)
    ax.set_title("(b) 泥岩-砂岩-泥岩楔状体声阻抗模型", fontsize=11.3, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=8.0)

    # (c) 2D Synthetic Seismic Section
    ax = axes[1, 0]
    vmax = float(np.max(np.abs(wedge_res["seis_section"])))
    im_s = ax.imshow(
        wedge_res["seis_section"],
        aspect="auto",
        cmap="seismic",
        vmin=-vmax,
        vmax=vmax,
        extent=[h_arr[0], h_arr[-1], t_ms[-1], t_ms[0]],
    )
    cb_s = fig.colorbar(im_s, ax=ax, fraction=0.046, pad=0.025)
    cb_s.set_label("合成地震振幅", fontsize=8.8)
    ax.axvline(wedge_res["tuning_m"], color="#2C3E50", lw=1.6, ls="--", label=f"Widess 调谐点 {wedge_res['tuning_m']:.1f} m")
    ax.set_xlabel("砂体真厚度 h (m)", fontsize=9.8)
    ax.set_ylabel("双程旅行时 TWT (ms)", fontsize=9.8)
    ax.set_title("(c) 合成地震剖面（波峰/波谷干涉过渡）", fontsize=11.3, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=8.0)

    # (d) Widess Tuning Curve (Composite Amplitude vs True Thickness)
    ax = axes[1, 1]
    amp = wedge_res["peak_amp"]
    ax.plot(h_arr, amp, color="#C0392B", lw=2.2, label="复合反射最大振幅 |A(h)|")
    ax.axhline(wedge_res["resolved_amp"], color="#7F8C8D", lw=1.3, ls=":", label=f"单界面基准 |R|={wedge_res['resolved_amp']:.3f}")
    ax.axvline(wedge_res["tuning_m"], color="#2980B9", lw=1.6, ls="--", label=f"理论调谐 λ/4={wedge_res['tuning_m']:.1f} m")
    idx_peak = int(np.argmax(amp))
    ax.scatter([h_arr[idx_peak]], [amp[idx_peak]], color="#E74C3C", s=65, edgecolors="black", zorder=5)
    ax.annotate(
        f"实测峰值: h={h_arr[idx_peak]:.1f} m\n(调谐干涉放大 {amp[idx_peak]/max(wedge_res['resolved_amp'],1e-6):.2f}×)",
        xy=(h_arr[idx_peak], amp[idx_peak]),
        xytext=(16, -24),
        textcoords="offset points",
        fontsize=8.0,
        fontweight="bold",
        color="#922B21",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FDEDEC", "edgecolor": "#C0392B", "lw": 0.7},
        arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 0.9},
    )
    ax.set_xlim(0, h_arr[-1])
    ax.set_ylim(0, float(amp.max()) * 1.24)
    ax.set_xlabel("砂体真厚度 h (m)", fontsize=9.8)
    ax.set_ylabel("复合反射最大振幅", fontsize=9.8)
    ax.set_title("(d) Widess 振幅调谐曲线（薄层识别分辨率下限）", fontsize=11.3, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=8.0)

    _save_if_requested(fig, save_path)
    return fig
