"""Interactive Streamlit workbench for petroleum prospect evaluation.

Launch locally:
    .venv\\Scripts\\streamlit.exe run app.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROSPECT_PRESETS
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

st.set_page_config(
    page_title="圈闭储量蒙特卡洛与井震评价工作台",
    page_icon="⛽",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _cached_portfolio(n_sim: int = 12000) -> pd.DataFrame:
    return evaluate_default_portfolio(n_sim=n_sim, seed=42)


def main() -> None:
    st.title("⛽ 圈闭储量蒙特卡洛、成藏风险与井震评价工作台")
    st.caption(
        "油气勘探目标评价定量工具箱 · 容积法高斯 Copula 蒙特卡洛储量（OOIP/OGIP） · "
        "含油气系统 Pg 与 EMV 决策 · Archie/Pickett 含水饱和度 · 1D 雷克子波楔状调谐模型"
    )

    preset_name = st.selectbox("选择典型勘探目标区预设（与北海 15/9 测井项目参数联动）", list(PROSPECT_PRESETS.keys()), index=0)
    cfg = PROSPECT_PRESETS[preset_name]
    is_oil = cfg["fluid_type"] == "oil"
    unit_lbl = "MMbbl" if is_oil else "亿方 (10⁸ m³)"

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎲 容积法蒙特卡洛 (OOIP/OGIP)",
            "🧭 成藏风险 Pg 与 EMV 决策",
            "⚡ Archie 与 Pickett 交会图",
            "🌊 合成地震楔状调谐模型",
        ]
    )

    # ---------------- Tab 1: Volumetric Monte Carlo ----------------
    with tab1:
        c_cfg1, c_cfg2, c_cfg3, c_cfg4 = st.columns(4)
        with c_cfg1:
            dist_type = st.radio("边际分布类型", ["PERT", "Triangular"], horizontal=True)
        with c_cfg2:
            n_sim = st.select_slider("蒙特卡洛模拟次数", options=[5000, 10000, 20000, 50000], value=20000)
        with c_cfg3:
            corr_h_phi = st.slider("相关性 ρ(h, φ)", -0.5, 0.8, 0.35, 0.05)
        with c_cfg4:
            corr_phi_sw = st.slider("相关性 ρ(φ, Sw)", -0.8, 0.2, -0.45, 0.05)

        with st.expander("展开自定义地质参数三点估计 (Min / Mode / Max)", expanded=False):
            p1, p2, p3 = st.columns(3)
            with p1:
                a_lo, a_md, a_hi = cfg["area_km2"]
                area_t = (
                    st.number_input("面积 A Min (km²)", value=float(a_lo), min_value=0.1),
                    st.number_input("面积 A Mode (km²)", value=float(a_md), min_value=0.1),
                    st.number_input("面积 A Max (km²)", value=float(a_hi), min_value=0.2),
                )
                f_lo, f_md, f_hi = cfg["fvf"]
                fvf_t = (
                    st.number_input("Bo/Bg Min", value=float(f_lo), format="%.4f", min_value=0.0005),
                    st.number_input("Bo/Bg Mode", value=float(f_md), format="%.4f", min_value=0.0005),
                    st.number_input("Bo/Bg Max", value=float(f_hi), format="%.4f", min_value=0.0005),
                )
            with p2:
                h_lo, h_md, h_hi = cfg["thickness_m"]
                thick_t = (
                    st.number_input("有效厚度 h Min (m)", value=float(h_lo), min_value=0.5),
                    st.number_input("有效厚度 h Mode (m)", value=float(h_md), min_value=0.5),
                    st.number_input("有效厚度 h Max (m)", value=float(h_hi), min_value=1.0),
                )
                r_lo, r_md, r_hi = cfg["rf"]
                rf_t = (
                    st.number_input("采收率 Rf Min", value=float(r_lo), min_value=0.05, max_value=0.95),
                    st.number_input("采收率 Rf Mode", value=float(r_md), min_value=0.05, max_value=0.95),
                    st.number_input("采收率 Rf Max", value=float(r_hi), min_value=0.05, max_value=0.95),
                )
            with p3:
                ph_lo, ph_md, ph_hi = cfg["porosity"]
                phi_t = (
                    st.number_input("孔隙度 φ Min", value=float(ph_lo), min_value=0.01, max_value=0.50),
                    st.number_input("孔隙度 φ Mode", value=float(ph_md), min_value=0.01, max_value=0.50),
                    st.number_input("孔隙度 φ Max", value=float(ph_hi), min_value=0.02, max_value=0.55),
                )
                sw_lo, sw_md, sw_hi = cfg["sw"]
                sw_t = (
                    st.number_input("含水饱和度 Sw Min", value=float(sw_lo), min_value=0.05, max_value=0.90),
                    st.number_input("含水饱和度 Sw Mode", value=float(sw_md), min_value=0.05, max_value=0.90),
                    st.number_input("含水饱和度 Sw Max", value=float(sw_hi), min_value=0.06, max_value=0.95),
                )

        mc = run_monte_carlo_volumetrics(
            area_km2=area_t,
            thickness_m=thick_t,
            porosity=phi_t,
            sw=sw_t,
            fvf=fvf_t,
            rf=rf_t,
            fluid_type=cfg["fluid_type"],
            oil_density_t_m3=cfg["oil_density_t_m3"],
            n_sim=int(n_sim),
            corr_h_phi=float(corr_h_phi),
            corr_phi_sw=float(corr_phi_sw),
            dist_type=dist_type,
            seed=42,
        )
        ms = mc["stats"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(f"地质储量 P50 ({'OOIP' if is_oil else 'OGIP'})", f"{ms['inplace_p50']:.1f} {unit_lbl}")
        k2.metric("EUR P90 (保守)", f"{ms['eur_p90']:.1f} {unit_lbl}")
        k3.metric("EUR P50 (中位)", f"{ms['eur_p50']:.1f} {unit_lbl}")
        k4.metric("EUR P10 (乐观)", f"{ms['eur_p10']:.1f} {unit_lbl}", delta=f"Copula {ms['copula_p10_shift_pct']:+.1f}%")
        k5.metric("P10 / P90 不确定比", f"{ms['p10_p90_ratio']:.2f}")

        fig1 = plot_volumetric_monte_carlo(mc, preset_name)
        st.pyplot(fig1, width="stretch")
        png_buf = io.BytesIO()
        fig1.savefig(png_buf, format="png", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig1)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "📥 下载储量模拟仪表盘 (PNG)",
                data=png_buf.getvalue(),
                file_name="ooip_monte_carlo_dashboard.png",
                mime="image/png",
                width="stretch",
            )
        with dl2:
            csv_bytes = mc["inputs_df"].head(5000).to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 下载抽样明细 (前 5,000 条 CSV)",
                data=csv_bytes,
                file_name="monte_carlo_samples.csv",
                mime="text/csv",
                width="stretch",
            )

    # ---------------- Tab 2: Petroleum System Risk & EMV ----------------
    with tab2:
        st.subheader("含油气系统五要素成藏概率 (Pg) 与期望货币价值 (EMV)")
        pg_cols = st.columns(5)
        pg_factors: dict[str, float] = {}
        for col, (fname, default_p) in zip(pg_cols, cfg["pg_factors"].items()):
            with col:
                pg_factors[fname] = st.slider(fname, 0.10, 1.00, float(default_p), 0.01)

        ec1, ec2, ec3, ec4 = st.columns(4)
        with ec1:
            mefs = st.number_input(f"最小经济规模 MEFS ({unit_lbl})", value=float(cfg["mefs"]), min_value=1.0)
        with ec2:
            unit_val = st.number_input("单位净收益 (USD/bbl 或 MM$/亿方)", value=float(cfg["unit_value"]), min_value=1.0)
        with ec3:
            dev_cost = st.number_input("开发总投资 (MM USD)", value=float(cfg["dev_cost"]), min_value=10.0)
        with ec4:
            well_cost = st.number_input("单口探井干井成本 (MM USD)", value=float(cfg["well_cost"]), min_value=1.0)

        rk = evaluate_prospect_risk(mc["eur_samples"], pg_factors, mefs, unit_val, dev_cost, well_cost)
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("综合地质成功率 Pg", f"{rk['pg']*100:.1f}%")
        r2.metric("商业成功率 Pc", f"{rk['pc']*100:.1f}%")
        r3.metric(f"风险均值 ({unit_lbl})", f"{rk['risked_mean']:.1f}")
        r4.metric("期望货币价值 EMV", f"${rk['emv']:.1f}M")

        portfolio_df = _cached_portfolio()
        fig2 = plot_prospect_risk_portfolio(pg_factors, rk, portfolio_df, preset_name)
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)
        st.dataframe(portfolio_df, width="stretch", hide_index=True)

    # ---------------- Tab 3: Archie & Pickett Crossplot ----------------
    with tab3:
        st.subheader("Archie 含水饱和度与 Pickett 双对数交会分析")
        ar = cfg["archie"]
        ac1, ac2, ac3, ac4, ac5 = st.columns([1, 1, 1, 1, 1.4])
        with ac1:
            a_val = st.number_input("岩性系数 a", value=float(ar["a"]), min_value=0.4, max_value=2.0, step=0.05)
        with ac2:
            rw_val = st.number_input("地层水电阻率 Rw (Ω·m)", value=float(ar["rw"]), min_value=0.005, max_value=1.0, format="%.3f", step=0.005)
        with ac3:
            m_val = st.slider("胶结指数 m", 1.30, 2.80, float(ar["m"]), 0.05)
        with ac4:
            n_val = st.slider("饱和度指数 n", 1.30, 2.80, float(ar["n"]), 0.05)
        with ac5:
            csv_up = st.file_uploader("上传实测 CSV（需含 PHI, RT 列，可选）", type=["csv"])

        if csv_up is not None:
            pts_df = pd.read_csv(csv_up)
            if not {"PHI", "RT"}.issubset(pts_df.columns):
                st.error("上传的 CSV 必须包含 `PHI` 和 `RT` 两列。")
                pts_df = generate_reservoir_pickett_points(preset_name, n_points=260, seed=42)
            elif "ZONE" not in pts_df.columns:
                pts_df["ZONE"] = "上传测井点"
        else:
            pts_df = generate_reservoir_pickett_points(preset_name, n_points=260, seed=42)

        sw_calc = archie_sw(pts_df["PHI"].to_numpy(), pts_df["RT"].to_numpy(), a=a_val, rw=rw_val, m=m_val, n=n_val)
        pk1, pk2, pk3 = st.columns(3)
        pk1.metric("中位含水饱和度 Sw", f"{np.median(sw_calc)*100:.1f}%")
        pk2.metric("平均含油/气饱和度 Sh", f"{(1.0 - np.mean(sw_calc))*100:.1f}%")
        pk3.metric("有效油气层占比 (Sw<50%)", f"{(sw_calc < 0.50).mean()*100:.1f}%")

        fig3 = plot_pickett_saturation(pts_df, a_val, rw_val, m_val, n_val, preset_name)
        st.pyplot(fig3, width="stretch")
        plt.close(fig3)

    # ---------------- Tab 4: 1D Seismic Wedge Tuning ----------------
    with tab4:
        st.subheader("1D 雷克子波合成地震楔状模型与 Widess 调谐厚度")
        sm = cfg["seismic"]
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        with sc1:
            vp_sh = st.number_input("围岩泥岩 Vp (m/s)", value=float(sm["vp_shale"]), min_value=1500.0, max_value=6500.0, step=50.0)
        with sc2:
            rho_sh = st.number_input("围岩密度 ρ (g/cm³)", value=float(sm["rho_shale"]), min_value=1.8, max_value=3.0, step=0.02)
        with sc3:
            vp_sd = st.number_input("砂体储层 Vp (m/s)", value=float(sm["vp_sand"]), min_value=1500.0, max_value=6500.0, step=50.0)
        with sc4:
            rho_sd = st.number_input("储层密度 ρ (g/cm³)", value=float(sm["rho_sand"]), min_value=1.6, max_value=3.0, step=0.02)
        with sc5:
            f0 = st.slider("子波主频 f₀ (Hz)", 15.0, 65.0, float(sm["f0_hz"]), 1.0)

        wedge = simulate_wedge_tuning(vp_sh, rho_sh, vp_sd, rho_sd, f0_hz=f0, max_thick_m=65.0, n_traces=131)
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("顶界面反射系数 R", f"{wedge['r_top']:+.3f}")
        w2.metric("主波长 λ", f"{wedge['wavelength_m']:.1f} m")
        w3.metric("Widess 调谐厚度 (λ/4)", f"{wedge['tuning_m']:.1f} m")
        w4.metric("储层声阻抗 AI", f"{wedge['z_sand']/1000:.2f} km/s·g/cm³")

        fig4 = plot_seismic_wedge_tuning(wedge, preset_name)
        st.pyplot(fig4, width="stretch")
        plt.close(fig4)


if __name__ == "__main__":
    main()
