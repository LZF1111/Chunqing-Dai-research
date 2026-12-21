# 针对业务 HRRR 存在 45-90 分钟发布延迟的物理缝隙，如…

- **课题编号**：`20261221092824283-a558e3`
- **所属领域 / 场景**：大气遥感与区域强对流概率预报 · 0-6h 极端降水 Autoresearch (单卡 RTX 5090)
- **核心问题**：针对业务 HRRR 存在 45-90 分钟发布延迟的物理缝隙，如何融合延迟窗口内实时 MRMS 雷达、GOES-R 红外亮温变率与地面中尺度站观测，并借鉴 NVIDIA STRATA（局部 Tile + 3D 邻域注意力 + PixelDiT 去混叠）与 AIFS-CRPS/FGN（尺度感知单步神经集合）思想，在单张 RTX 5090 (32GB) 上建立可严格审计、零泄漏的 0-6h 区域极端降水概率预报元案例（REG-QPF-06H-v2）与 Autoresearch 框架？
- **主导假设**：以公开业务 HRRR（含降水 + 3D 对流环境热动力场）替代自建低配 WRFDA 3D-Var，聚焦 45-90 分钟发布延迟窗口内多源实时观测条件化更新，结合 STRATA 启发局部 Tile PixelDiT + 多尺度面雨量 twCRPS 单步神经集合（FGN），可在单张 RTX 5090 上实现显著优于单一业务 NWP 与传统回归 U-Net 的 0-6h 极端降水概率预报。
- **当前状态**：进行中 · **SHA-256 审计链完整性**：校验通过（共 18 块）

## 研究行动蓝图（Meta-Case）

# 元案例与代码框架蓝图：REG-QPF-06H-v2（Issue #4 审计重塑 · 单卡 RTX 5090）

## 1. 审计结论与课题重塑（回应 LZF1111 对 Issue #4 v1.0 的 6 条硬评审）
- 砍掉低性价比自建 WRFDA 3D-Var：NOAA 业务 HRRR 本身已是 3 km 逐小时 GSI-3DEnVar（同化三维 NEXRAD 雷达、卫星、探空与高密度 Mesonet）；自建仅同化稀疏地面风温的 3D-Var 无法战胜免费 HRRR，且 4 年成对 9h WRF 回报在约 200 km 区域内 4h 即被 GFS 侧边界冲刷。
- 锁定真实物理缝隙（Latency Gap）：业务 HRRR 不可避免存在 45–90 分钟计算与发布延迟。起报时刻 T 可用的最新 HRRR 未看到过去 60 分钟刚发生的对流初生（CI）、出流边界地面风温压跃变与 GOES-R 红外亮温骤降（ΔTb/Δt）。
- 锁定真实算法前沿（单卡 RTX 5090 可打穿）：
  1) 借鉴 NVIDIA STRATA (arXiv:2606.31248)：10 分钟尺度局部 Tile 分块训练 + NATTEN 局部邻域注意力 + 轻量 PixelDiT 像素空间去混叠解码 + 余弦窗重叠 Tile 融合，使单张 RTX 5090 (32GB, BF16/FP8) 能高效训练和推理 km 级区域高分辨场。
  2) 借鉴 ECMWF AIFS-CRPS 与 DeepMind WeatherNext 2 (FGN)：以多尺度面雨量聚合 almost-fair CRPS + 极端尾部加权（twCRPS）训练单步函数空间注噪（FGN）神经集合，直接生成 16 成员联合一致空间轨迹；与轻量残差 Flow Matching / 扩散基线在精度、极值尾部、FSS 和推理延迟上正面帕累托对照。
- 彻底修清 v1.0 两处硬伤：
  1) 修复 0–1h 负提前量硬伤：明确区分起报时刻 T、实际发布时刻 T_pub = T + latency（<=5 min）与前移滑窗目标窗 [T+30min, T+90min) ... [T+330min, T+390min)（以及整点对齐辅助窗），保证第 1 窗口理论提前量 >= 25-30 min；非整点高频 10 min MRMS 积分与整点 QPE Pass2 分别登记评分。
  2) 扩域 + 暖季强对流窗口解决样本稀缺：将试验区由单个 OKC 小区（225x195 km）扩至美南大平原（OK-KS-N.TX，约 512x512 km @ 1 km 或 256x256 @ 2 km 核心区 + 128 km 外延缓冲）的 4-8 月暖季强对流季，独立强雨过程数提升 5-8 倍，支持按年 + 按子区双重盲测。

## 2. 最小验证样板（Meta-Case v2.0，单卡 5090 · 1-2 周跑通首轮科学信号）
- 基准编号：REG-QPF-06H-v2（与仓库既有 P0 AOD 审计资产并行保留、互不破坏）
- 输入协议（严格防泄漏 available_at <= T 且 valid_end <= T）：
  * 物理背景：最新已发布 HRRR（记录 cycle 与 latency_min），含 APCP 小时降水 + 关键对流环境场（CAPE、CIN、0-6km 风切变、850hPa 水汽通量/露点、700-500hPa 垂直温度递减率）。
  * 延迟窗口实时观测（过去 60 min，6x10 min 窗）：MRMS 即时雨率及趋势（PrecipRate & ΔR/Δt）、GOES-R ABI C13 红外亮温及降温率（Tb & ΔTb/Δt）、地面 ASOS/Mesonet 风温湿压跃变、静态地形 DEM 与有效覆盖掩码（缺测不填 0）。
- 四阶递增模型阶梯：L0（HRRR 原值 / 气候 / 概率光流外推）-> L1（10x10 km 分区级 Tabular / LightGBM 分位数与概率强基线）-> L2a（STRATA-Lite FGN-CRPS 单步神经集合）-> L2b（STRATA-Lite Residual Flow Matching 对照）。
- 单卡 RTX 5090 预算：128x128 重叠 Tile 训练 + 25% 重叠余弦融合推理，~40M-110M 参数，BF16/FP8 + Activation Checkpointing + torch.compile，显存稳控 14-22 GB。
- 不可篡改评分门控：及时命中率（固定虚警上限下）、1/5/20 km FSS、先成员面积聚合再求分区概率、Brier/BSS、almost-fair CRPS、twCRPS、P10-P90 覆盖率与宽度、对流模态分层（CI/MCS/层状）、完整天气过程配对 Bootstrap 95% CI，及 5 类边界单测（跨午夜、累计窗错位、晚到观测拦截、重复提醒归并、严重缺测）。

## 阶段推进记录

### 问题框定 · 进行中
明确你想解决的具体业务/科研问题、应用边界与初步猜想。

### 全网遍历与速查库 · 待开始
自动提炼中英双语检索词，收集 GitHub 开源代码、OpenAlex 与 arXiv 论文。

### 元案例构建 · 进行中
融合开源基线、论文线索与人机共研想法，生成可落地的行动蓝图。
- **阶段结论**：[AI 协同] 以公开业务 HRRR（含降水 + 3D 对流环境热动力场）替代自建低配 WRFDA 3D-Var，聚焦 45-90 分钟发布延迟窗口内多源实时观测条件化更新，结合 STRATA 启发局部 Tile PixelDiT + 多尺度面雨量 twCRPS 单步神经集合（FGN），可在单张…

### RSI / AutoResearch 变体实验 · 待开始
每次验证一个改动：指标变好就晋级保留（Keep），变差就回退留档（Discard）。

### 复盘与客户转向 · 待开始
结合实验结论或客户沟通调整新方向（Pivot），或收敛导出可审计成果包。

## 可复核证据速查库（共 16 条）

- **[GitHub · AI 协同精选补录]** [karpathy/autoresearch](https://github.com/karpathy/autoresearch) (2026-12-21)
  - 摘要：固定预算、受限修改面、自动 Keep/Discard 棘轮的 Autoresearch 实验机制参考实现。
  - SHA-256 指纹：`135ff7df517e7c71135f6b49103525ec740a995616990491ad25043b7b510efb`

- **[GitHub · AI 协同精选补录]** [pySTEPS/pysteps](https://github.com/pySTEPS/pysteps) (2026-12-21)
  - 摘要：开源概率降水短临外推库（STEPS 集合外推），作为 L0 概率外推强基线。
  - SHA-256 指纹：`6850d4c35a3577bc68261a4da7d63036be833f9995d5b931542351b2ce893d88`

- **[GitHub · AI 协同精选补录]** [SHI-Labs/NATTEN](https://github.com/SHI-Labs/NATTEN) (2026-12-21)
  - 摘要：高性能 2D/3D 局部邻域注意力 CUDA/PyTorch 库，是单卡 RTX 5090 复现 STRATA 3D 邻域注意力线性复杂度的首选算子底座。
  - SHA-256 指纹：`60156d1861242a223614c0b9afdb976958f1fd5f09fd99dc139264ca84b577ef`

- **[GitHub · AI 协同精选补录]** [NVIDIA/earth2studio](https://github.com/NVIDIA/earth2studio) (2026-12-21)
  - 摘要：NVIDIA 开放气象推理与 Score-Based Data Assimilation (SDA) 工作流框架，支持 HRRR/GFS/StormCast 接入。
  - SHA-256 指纹：`5e9ef8bccc054f32ade4ff24ec84e42ab313de81b7a0acd45daeebaa276541a4`

- **[GitHub · AI 协同精选补录]** [NVIDIA/physicsnemo](https://github.com/NVIDIA/physicsnemo) (2026-12-21)
  - 摘要：NVIDIA 官方物理 AI 训练框架，包含 CorrDiff、StormCast 区域气象模型训练配方与分布式/混合精度工程范式。
  - SHA-256 指纹：`d2480db0101f527106432067c53b6bcf5677d335eeceb23d7b3844de1a11d079`

- **[论文 · AI 协同精选补录]** [Aardvark Weather (Allen et al., Nature 2025) & FuXi-DA (Xu et al., npj CAS 2025)](https://doi.org/10.1038/s41586-025-08897-0) (2026-12-21)
  - 摘要：现代 AI 资料同化范式：从原始稀疏站点与卫星观测端到端同化预报，替代低配传统 3D-Var。
  - SHA-256 指纹：`6e95f06394093bd53fd19b43e89498436a03645a595be34ef4699fdbf69974d2`

- **[论文 · AI 协同精选补录]** [WoFS & WoFSCast (Heinselman et al. 2024; Skinner et al. 2025; Flora & Potvin, GRL 2025)](https://doi.org/10.1029/2024GL112383) (2026-12-21)
  - 摘要：NSSL 俄克拉何马 15 分钟 36 成员 EnKF 预警系统及其图神经网络仿真器，定义了美南大平原 0-6h 对流预警最高业务水位。
  - SHA-256 指纹：`ed6ca17100927355ebed71fb70edd7ce3e4efffadab4aa2bf782fd5acbabdf4d`

- **[论文 · AI 协同精选补录]** [HRRR Part I & II (Dowell et al. / James et al., Weather and Forecasting, 2022)](https://doi.org/10.1175/WAF-D-21-0151.1) (2026-12-21)
  - 摘要：NOAA 业务 3 km 逐小时循环对流可分辨模式，已通过 GSI-3DEnVar 与雷达潜热逼近同化三维雷达、卫星、探空与地面站，是必须正视的强业务物理基准。
  - SHA-256 指纹：`56d19e503f66d8e6642abd2bbebf44577aa8ba35727a430712f67565df93fb40`

- **[论文 · AI 协同精选补录]** [CasCast: Skillful High-resolution Precipitation Nowcasting via Cascaded Modelling (Gong et al., ICML 2024)](https://arxiv.org/abs/2402.04290) (2026-12-21)
  - 摘要：级联确定性大尺度运动与潜空间扩散 Transformer，极端强降水指标显著跃升。
  - SHA-256 指纹：`2bc7c38cc10edeaac6ae9bd73b4e245f5dceccec247155e4bd1bc0cd27742a71`

- **[论文 · AI 协同精选补录]** [DiffCast: A Unified Framework via Residual Diffusion for Precipitation Nowcasting (Yu et al., CVPR 2024)](https://arxiv.org/abs/2312.06734) (2026-12-21)
  - 摘要：确定性骨干 + 残差扩散用于雷达短临降水，显著提升强回波极值与细节保真度。
  - SHA-256 指纹：`edfe0211159c8344ace92e6a085ba148c2a99b27e6bb86e419e9fd1d92fc1fdf`

- **[论文 · AI 协同精选补录]** [MetNet-3: Deep Learning for Day Forecasts from Sparse Observations (Andrychowicz et al., Google DeepMind, 2023)](https://arxiv.org/abs/2306.06079) (2026-12-21)
  - 摘要：联合输入 HRRR 分析场 + NEXRAD 雷达 + GOES 卫星 + 稀疏地面站输出 1-4km 0-24h 概率降水，证明无需自建 WRF 即可融合稀疏观测。
  - SHA-256 指纹：`d20af71718be359de65da1da136b54f769fdf1ca9edf270eedd519d1f4213a7d`

- **[论文 · AI 协同精选补录]** [WeatherNext 2 / Functional Generative Networks (Alet, Price et al., DeepMind, 2025)](https://arxiv.org/abs/2506.10772) (2026-12-21)
  - 摘要：函数空间注噪 (FGN) 单次前向生成空间联合一致的多成员集合，比 GenCast 快约 8 倍且 CRPS 胜出，极适合单卡 RTX 5090 科研。
  - SHA-256 指纹：`c2ccd65d970f05d5c4415f766a7cf62c71dc425cb201c6428eeef27840dde944`

- **[论文 · AI 协同精选补录]** [AIFS-CRPS: Ensemble forecasting using a model trained with a loss function based on CRPS (Lang et al., ECMWF, 2025/2026)](https://doi.org/10.1038/s44387-026-00073-7) (2026-12-21)
  - 摘要：ECMWF 业务化原生 almost-fair CRPS 神经集合，单步前向即可生成校准概率集合，极大降低单卡采样成本。
  - SHA-256 指纹：`f23a5890fe05840b3f25f28a2fe32add4ca71606f4fd8af3ba94da7edfb459e6`

- **[论文 · AI 协同精选补录]** [CorrDiff: Residual corrective diffusion modeling for km-scale atmospheric downscaling (Mardani et al., Commun. Earth Environ. 2025)](https://doi.org/10.1038/s43247-025-02042-5) (2026-12-21)
  - 摘要：确定性回归抓均值 + 残差扩散恢复 km 级强降水高频结构与多成员集合，彻底超越传统 MSE U-Net。
  - SHA-256 指纹：`742cf2536a121e21d663a2c36d1a48d0860ba0adf120f19fd7379d93a8dd7a5b`

- **[论文 · AI 协同精选补录]** [StormCast: Kilometer-scale convection-allowing model emulation using generative diffusion modeling (Pathak et al., Sci. Adv. 2026)](https://arxiv.org/abs/2408.10958) (2026-12-21)
  - 摘要：NVIDIA 基于自回归扩散仿真 3 km HRRR 99 个三维大气变量，展示 km 级风暴尺度 AI 仿真前沿水位。
  - SHA-256 指纹：`5e30acaad0f8201177f392edce21628af7a1d0b90c7f473b21cdf96c9df42025`

- **[论文 · AI 协同精选补录]** [STRATA: Scaling Storm-Resolving Atmospheric AI Simulation to the Entire Planet (Hu et al., NVIDIA/DOE, 2026)](https://arxiv.org/abs/2606.31248) (2026-12-21)
  - 摘要：首个全球 4.9km 10分钟步长风暴解析自回归 AI 模拟器；核心创新：10min 局部因果 Tile 分块训练 + 重叠融合拼接 + 3D 邻域注意力 + StereoRoPE + PixelDiT 像素空间去混叠解码器；比 SCREAM 物理模型能效高约 50x。
  - SHA-256 指纹：`f142c9d404a9ee8c197f4dfba1ebc8dbe0b21c620d6cd9b807ffb22ba3951ff0`

## SHA-256 不可篡改审计哈希链
- `#1` 2026-12-21T09:28:24.283Z · **ai.case.created** · 针对业务 HRRR 存在 45-90 分钟发布延迟的物理缝隙，如… [大气遥感与区域强对流概率预报 · 0-6h 极端降水 Autoresearch (单卡 RTX 5090)] · `2c7ecd77b72d14a3…`
- `#2` 2026-12-21T09:28:24.294Z · **ai.evidence.added** · [论文] STRATA: Scaling Storm-Resolving Atmospheric AI Simulation to the Entire Planet (Hu et al., NVIDIA/DOE, 2026) (https://arxiv.org/abs/2606.31248) · `5a02a63b9dc1bc00…`
- `#3` 2026-12-21T09:28:24.302Z · **ai.evidence.added** · [论文] StormCast: Kilometer-scale convection-allowing model emulation using generative diffusion modeling (Pathak et al., Sci. Adv. 2026) (https://arxiv.org/abs/2408.10958) · `f2a0e10e760ed4d7…`
- `#4` 2026-12-21T09:28:24.315Z · **ai.evidence.added** · [论文] CorrDiff: Residual corrective diffusion modeling for km-scale atmospheric downscaling (Mardani et al., Commun. Earth Environ. 2025) (https://doi.org/10.1038/s43247-025-02042-5) · `a6c082da1311ae75…`
- `#5` 2026-12-21T09:28:24.321Z · **ai.evidence.added** · [论文] AIFS-CRPS: Ensemble forecasting using a model trained with a loss function based on CRPS (Lang et al., ECMWF, 2025/2026) (https://doi.org/10.1038/s44387-026-00073-7) · `5eaccc2d16c82d88…`
- `#6` 2026-12-21T09:28:24.327Z · **ai.evidence.added** · [论文] WeatherNext 2 / Functional Generative Networks (Alet, Price et al., DeepMind, 2025) (https://arxiv.org/abs/2506.10772) · `cbddffa75dadfcd5…`
- `#7` 2026-12-21T09:28:24.334Z · **ai.evidence.added** · [论文] MetNet-3: Deep Learning for Day Forecasts from Sparse Observations (Andrychowicz et al., Google DeepMind, 2023) (https://arxiv.org/abs/2306.06079) · `509d0a297798925a…`
- `#8` 2026-12-21T09:28:24.341Z · **ai.evidence.added** · [论文] DiffCast: A Unified Framework via Residual Diffusion for Precipitation Nowcasting (Yu et al., CVPR 2024) (https://arxiv.org/abs/2312.06734) · `b2dbf3502cc40ba9…`
- `#9` 2026-12-21T09:28:24.347Z · **ai.evidence.added** · [论文] CasCast: Skillful High-resolution Precipitation Nowcasting via Cascaded Modelling (Gong et al., ICML 2024) (https://arxiv.org/abs/2402.04290) · `e619be504edd9186…`
- `#10` 2026-12-21T09:28:24.352Z · **ai.evidence.added** · [论文] HRRR Part I & II (Dowell et al. / James et al., Weather and Forecasting, 2022) (https://doi.org/10.1175/WAF-D-21-0151.1) · `c9557dcf0563039b…`
- `#11` 2026-12-21T09:28:24.358Z · **ai.evidence.added** · [论文] WoFS & WoFSCast (Heinselman et al. 2024; Skinner et al. 2025; Flora & Potvin, GRL 2025) (https://doi.org/10.1029/2024GL112383) · `49504815fa91ab34…`
- `#12` 2026-12-21T09:28:24.363Z · **ai.evidence.added** · [论文] Aardvark Weather (Allen et al., Nature 2025) & FuXi-DA (Xu et al., npj CAS 2025) (https://doi.org/10.1038/s41586-025-08897-0) · `5412b3bc9cfc63c5…`
- `#13` 2026-12-21T09:28:24.369Z · **ai.evidence.added** · [GitHub] NVIDIA/physicsnemo (https://github.com/NVIDIA/physicsnemo) · `d95b60775355952b…`
- `#14` 2026-12-21T09:28:24.374Z · **ai.evidence.added** · [GitHub] NVIDIA/earth2studio (https://github.com/NVIDIA/earth2studio) · `d0c81c6789a5449f…`
- `#15` 2026-12-21T09:28:24.380Z · **ai.evidence.added** · [GitHub] SHI-Labs/NATTEN (https://github.com/SHI-Labs/NATTEN) · `eca0b1a0a5442d6d…`
- `#16` 2026-12-21T09:28:24.386Z · **ai.evidence.added** · [GitHub] pySTEPS/pysteps (https://github.com/pySTEPS/pysteps) · `5c996dfc27727866…`
- `#17` 2026-12-21T09:28:24.393Z · **ai.evidence.added** · [GitHub] karpathy/autoresearch (https://github.com/karpathy/autoresearch) · `bed08c2891a07091…`
- `#18` 2026-12-21T09:28:24.400Z · **ai.meta_case.synthesized** · 融合思路更新蓝图：以公开业务 HRRR（含降水 + 3D 对流环境热动力场）替代自建低配 WRFDA 3D-Var，聚焦 45-90 分钟发布延迟窗口内多源实时观测条件化更新，结合 STRATA 启发局部 Tile PixelDiT + … · `4bbc074b06213512…`
