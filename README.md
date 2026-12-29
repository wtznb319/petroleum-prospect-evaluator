# Petroleum Prospect Evaluator

**圈闭储量蒙特卡洛（OOIP/OGIP）、含油气系统成藏风险（Pg/EMV）、Archie/Pickett 饱和度与 1D 合成地震楔状调谐工作台**

面向油气勘探目标评价与井震结合分析的纯 Python 开源工具箱。零外部大数据集依赖，内置 4 个典型含油气目标区预设（其中两个挪威北海 Block 15/9 预设参数直接取自 [`north-sea-well-log-facies`](https://github.com/wtznb319/north-sea-well-log-facies) 实测统计，另含鄂尔多斯致密气与塔里木礁滩灰岩典型参数），通过 `Streamlit` 提供实时交互式评价界面。

---

## 三尺度油气勘探开源工具矩阵

| 尺度 | 开源仓库 | 核心方法与产出 |
| :--- | :--- | :--- |
| **微米级 · 岩心/薄片** | [`thin-section-porosity-analyzer`](https://github.com/wtznb319/thin-section-porosity-analyzer) | 三算法蓝色铸体孔隙分割、分水岭拆解、形态分类与合成真值基准（IoU 97.6%） |
| **米级 · 测井/盆地** | [`north-sea-well-log-facies`](https://github.com/wtznb319/north-sea-well-log-facies) | 118 口井 QC、岩石物理、Block 15/9 连井对比、防泄露盲井 XGBoost & TreeSHAP |
| **圈闭级 · 储量/风险/井震** | **`petroleum-prospect-evaluator`（本仓库）** | 高斯 Copula 蒙特卡洛储量、5 要素成藏风险与 EMV、Pickett 交会图、Widess 楔状调谐 |

---

## 一、核心功能与效果预览

### 1. 容积法高斯 Copula 蒙特卡洛储量评估（OOIP / OGIP）

支持 **PERT / Triangular** 三点分布与 **高斯 Copula 参数相关性建模**（$\rho(h,\phi)$、$\rho(\phi,S_w)$），对比相关与独立抽样对尾部风险的影响，自动输出 SPE-PRMS **P90 / P50 / P10 / Mean** 及 Spearman 龙卷风敏感性排序。

- **Block 15/9 ROGALAND 海底扇预设实测（N = 20,000）**：
  - 地质储量 **OOIP P50 = `415.2 MMbbl`（`5,544.7 万吨`）**；
  - 可采储量 **EUR P90 / P50 / P10 = `86.4 / 156.7 / 265.9 MMbbl`**（不确定比 `P10/P90 = 3.08`）；
  - 参数相关性使乐观端 **P10 偏移 `+4.0%`**、保守端 **P90 偏移 `-3.8%`**，定量呈现忽略参数联动会低估储量风险尾部。

![容积法蒙特卡洛储量评估与龙卷风敏感性图](figures/01_ooip_monte_carlo_tornado.png)

### 2. 含油气系统五要素成藏风险（$P_g$）与多圈闭组合 EMV 决策

| 目标区预设 | 流体 | $P_g$ (%) | $P_c$ (%) | 无风险 P50 (MMboe) | 风险均值 (MMboe) | EMV (MM USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 北海 Block 15/9 ROGALAND 海底扇油藏 | 油 | 40.0 | 40.0 | 157.1 | 67.5 | **1013.6** |
| 北海 Block 15/9 VESTLAND 砂岩油藏 | 油 | 35.7 | 34.4 | 95.5 | 37.7 | **503.2** |
| 陆相致密砂岩气藏（鄂尔多斯典型） | 气 | 40.9 | 34.1 | 54.4 | 25.0 | **384.1** |
| 海相礁滩碳酸盐岩油藏（塔里木典型） | 油 | 22.8 | 14.1 | 36.3 | 9.7 | **32.3** |

![含油气系统五要素成藏概率雷达图与多圈闭组合气泡图](figures/02_prospect_risk_portfolio.png)

### 3. Archie 含水饱和度与 Pickett 双对数交会图

支持实时调节岩性系数 $a$、地层水电阻率 $R_w$、胶结指数 $m$ 与饱和度指数 $n$，并支持上传实测 CSV（`PHI`, `RT` 列）开展等饱和度线拟合与 $m$ 值敏感性分析。

![Archie 含水饱和度与 Pickett 双对数交会图](figures/03_archie_pickett_plot.png)

### 4. 1D 雷克子波合成地震楔状模型与 Widess 调谐厚度

以 Block 15/9 `ROGALAND` 砂泥岩声阻抗参数为例（`f0 = 32 Hz`）：顶界面反射系数 **`R = -0.128`**，主波长 **`λ = 71.9 m`**，理论 Widess 调谐厚度 **`λ/4 = 18.0 m`**，复合波干涉峰值出现在 **`h = 14.0 m`（振幅放大 `1.45×`）**。

![1D 雷克子波合成地震楔状模型与调谐曲线](figures/04_seismic_wedge_tuning.png)

---

## 二、仓库结构

```text
petroleum-prospect-evaluator/
├── app.py                        # 4 标签页 Streamlit 交互评价工作台
├── README.md
├── LICENSE                       # MIT License
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py                 # 4 个典型目标区预设与 Matplotlib 样式
│   ├── volumetrics.py            # PERT/Triangular + 高斯 Copula 蒙特卡洛引擎
│   ├── risk_analysis.py          # 五要素 Pg、经济门槛 Pc 与 EMV 组合评价
│   ├── petrophysics_pickett.py   # Archie 含水饱和度与 Pickett 等饱和度线
│   ├── seismic_wedge.py          # Ricker 子波、声阻抗楔状体与调谐分析
│   └── plotting.py               # 出版级储量/风险/Pickett/楔状调谐成图
├── scripts/
│   └── generate_showcase.py      # 一键复现全部展示图件与量化指标
└── figures/
    ├── 01_ooip_monte_carlo_tornado.png
    ├── 02_prospect_risk_portfolio.png
    ├── 03_archie_pickett_plot.png
    └── 04_seismic_wedge_tuning.png
```

---

## 三、快速开始

```powershell
# 1. 创建虚拟环境并安装依赖（推荐 uv）
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. 启动 Streamlit 交互工作台
.venv\Scripts\streamlit.exe run app.py

# 3. 复现全部 4 张 300 DPI 展示图件
.venv\Scripts\python.exe scripts\generate_showcase.py
```

---

## 四、开源协议

本仓库全部代码采用 [MIT License](LICENSE) 开源。
