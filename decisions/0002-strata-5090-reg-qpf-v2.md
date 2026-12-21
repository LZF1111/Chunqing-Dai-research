# 0002 Issue #4 `REG-QPF-06H-v2` 单卡 RTX 5090 STRATA-Lite 与 HRRR 延迟窗口多源更新协议

## 状态

**Proposed — 待 `@qililili` 确认冻结**

## 背景

GitHub Issue [#4](https://github.com/LZF1111/Chunqing-Dai-research/issues/4)（v1.0 设计方案）原计划围绕俄克拉何马城单一小区（`225 km × 195 km`），采用自建 `GFS + 3 km WRF + 2012 WRFDA 3D-Var（仅同化少数 ASOS 站地面风温）` 搭配 `3 层回归 U-Net + 3 种子 × 4 运动扰动` 构建 0–6 h 极端降水混合概率预报系统。

经主审计员 `LZF1111` 评审与 2022–2026 前沿文献核验（见 [`research/rsi_report_20261221.md`](../research/rsi_report_20261221.md)），v1.0 存在四项结构性缺陷：

1. **物理与算力倒挂**：NOAA 业务 HRRR 本身已是逐小时 3 km GSI 混合 3DEnVar（同化 NEXRAD 三维雷达、探空、卫星辐射率及高密度 Mesonet），俄克拉何马更处于 NSSL WoFS（15 min 36 成员 EnKF）主场；自建仅同化稀疏地面风温的 3D-Var 在 `~200 km` 区域内约 4 小时即被 GFS 侧边界冲刷，算力昂贵且物理上无法战胜免费业务 HRRR。
2. **0–1 h 负提前量算术矛盾**：整点起报 `T`、发布时刻 `T_pub = T + Δt_proc`（如 `05:05 UTC`），若第 1 目标窗取 `[T, T+1h)`，按定义“提前量 = 首个达标窗左端点 − 产品可用时刻”恒为 **`-Δt_proc`（负值）**，永远无法满足 `>= 30 min` 及时命中条件。
3. **单小区样本严重稀缺**：单一 OKC 小区全年独立 `10×10 km` 面平均 `>= 20 mm/h` 强降水天气过程屈指可数，校准集一分为二（概率映射拟合 + 触发阈值选择）后统计功效崩溃，无法支撑 1,000 次过程级配对 Bootstrap `95% CI > 0`。
4. **模型与评分脱离 2024–2026 前沿**：传统对数回归 U-Net 严重平滑强对流极值，手工运动扰动缺乏动力学一致性。

## 候选方案

- **方案 A（保留 v1.0 原路线）**：继续自建 GFS + 3 km WRF + WRFDA 3D-Var 成对 4 年回报，搭配 3 层回归 U-Net。
- **方案 B（全量复刻大机构重型扩散仿真）**：复刻 99 变量 3D 自回归扩散模型（类 StormCast），多步（20–50 步）扩散采样生成集合。单张消费级 GPU 训练与实时采样成本过高。
- **方案 C（推荐并落地为 `REG-QPF-06H-v2` 元案例）**：
  - **物理切口**：砍掉自建 WRFDA 3D-Var，直接复用免费公开的业务 **HRRR（含降水 + CAPE/CIN/0–6km 风切变/850hPa 水汽通量/温度递减率等对流环境场）**，聚焦业务 HRRR 无法消除的 **45–90 分钟计算发布延迟窗口（Latency Gap）**，融合 `[T-60m, T]` 内实时 **MRMS 10 min 雨率序列与趋势、GOES-R ABI C13 红外亮温及降温率（$\Delta T_b/\Delta t$）、地面中尺度站辐合/露点/冷池气压跃变**。
  - **单卡 RTX 5090 核心架构**：借鉴 **NVIDIA STRATA**（Hu et al., arXiv:2606.31248, 2026）的 **10 min 局部因果重叠 `128×128×8` Tile 分块训练 + NATTEN 局部邻域注意力 + 区域经纬度度量 Axial RoPE + 2 层 Pixel-DiT 像素空间去混叠解码器 + 25% 重叠余弦窗无缝拼接**，结合 **ECMWF AIFS-CRPS** 与 **DeepMind WeatherNext 2 (FGN)** 的**连续物理坐标傅里叶函数空间注噪（单次前向生成 16 成员跨 Tile 相位一致集合）+ 多尺度（像素 / 10 km 分区 / 30 km 邻域）almost-fair twCRPS 损失**，并以 6 步残差最优传输 Flow Matching（`L2b`）作为同骨干帕累托对照。
  - **协议修复与扩域**：默认采用前移 30 min 滑窗 `[T+30m, T+90m) ... [T+330m, T+390m)` 修复 0–1 h 负提前量（同时保留整点对齐辅助对照）；将验证核心区扩至美南大平原（OK–KS–N.TX，`512×512 km` 核心区 + `128 km` 缓冲带）4–8 月暖季强对流窗口。

## 选择结果

拟选择 **方案 C（`REG-QPF-06H-v2`）**，并在仓库 `strata_qpf/`、`configs/` 与 `tests/test_strata_qpf.py` 中率先冻结零泄漏协议、重叠 Tile 余弦无缝拼接数学内核、L0/L1 特征消融强基线、单卡 RTX 5090 STRATA-Lite + FGN/RFM 引擎与不可篡改门控；与既有 Issue #1 P0 AOD（`src/`）完全解耦共存。

## 选择理由

1. **物理增量清晰可证伪**：直接检验延迟窗口内雷达、静止卫星红外降温率与地面站跃变在孤立对流初生（`CI`）、组织化飑线（`MCS`）和层状雨（`stratiform`）下相对过时业务 NWP 的真实信息增益。
2. **单卡 RTX 5090 (32 GB) 算力精确闭合**：`rtx5090_base`（`89.04M` 参数，`128×128×8` Tile，`D=512`，8 层 3D Patch-DiT + 2 层 Pixel-DiT，16 成员 FGN，3 步课程 Rollout，BF16+FP8+Activation Checkpointing）峰值训练显存精确核算为 **`18.14 GB`**（距 32 GB 留有 `13.86 GB` 安全余量）；全区域 `384×384`（`768×768 km`）16-Tile 无缝拼接单步 16 成员推理仅需 **`~1.04 s`**（比 6 步残差 Flow Matching 快 `6×`）。
3. **四阶基线先验信号**：在投入 GPU 深度训练前，先通过 `L0`（气候 / HRRR 原值 / STEPS 概率光流外推）与 `L1`（`10×10 km` 分区级概率分位数模型的三档特征消融）验证多源延迟窗口信号是否统计显著。

## 影响范围

- 新增配置：[`configs/reg_qpf_v2_benchmark.json`](../configs/reg_qpf_v2_benchmark.json)、[`configs/reg_qpf_v2_benchmark.yaml`](../configs/reg_qpf_v2_benchmark.yaml)、[`configs/rtx5090_strata_lite.json`](../configs/rtx5090_strata_lite.json)
- 新增核心包：`strata_qpf/`（`protocol.py`, `tiling.py`, `synthetic_meta_case.py`, `metrics.py`, `baselines.py`, `model_5090.py`, `train_5090.py`, `runner.py`, `gate.py`）
- 新增单测：[`tests/test_strata_qpf.py`](../tests/test_strata_qpf.py)
- 新增文档与核验文献库：[`docs/ISSUE4_AUDIT_AND_META_CASE_V2.md`](../docs/ISSUE4_AUDIT_AND_META_CASE_V2.md)、[`docs/RTX5090_STRATA_REPRODUCTION_PLAN.md`](../docs/RTX5090_STRATA_REPRODUCTION_PLAN.md)、`research/rsi_evidence_20261221.json`、`research/rsi_report_20261221.md`
- **零破坏范围**：Issue #1 P0 AOD 的全部脚本、配置、协议与门控保持 100% 原样兼容。

## 待研究负责人（`@qililili`）确认后冻结的 6 项问题

详见 [`docs/ISSUE4_AUDIT_AND_META_CASE_V2.md`](../docs/ISSUE4_AUDIT_AND_META_CASE_V2.md) 第五节（路线主次取舍、美南大平原 vs 国内风云四号+雷达拼图数据源选择、滑窗 vs 整点标签主次、HRRR 对流环境变量清单、极端阈值分层、单卡 5090 存储盘阵预算）。

## 生效日期

2026-12-21（作为软件审计与合成元案例验收基线立即生效；真实数据晋级门控待 `@qililili` 书面回复 Issue #4 并确认上述 6 项冻结参数后转为 `Accepted`）。

## 确认人

待定（拟由 `@qililili` 答复后，经 `@LZF1111` 复核确认）。

## 数据或文档依据

- Issue #4 原文与 `LZF1111` 评审意见
- [`research/rsi_evidence_20261221.json`](../research/rsi_evidence_20261221.json)（16 条带 SHA-256 审计哈希链的 2022–2026 核验文献与开源底座）
- Hu et al. (2026), *STRATA: Scaling Storm-Resolving Atmospheric AI Simulation to the Entire Planet*, arXiv:2606.31248
- Lang et al. (2025/2026), *AIFS-CRPS*, https://doi.org/10.1038/s44387-026-00073-7
- Alet, Price et al. (2025), *Skillful joint probabilistic weather forecasting from marginals (FGN / WeatherNext 2)*, arXiv:2506.10772
