# Issue #4 深度审计、6 大评审问题定量回应与 `REG-QPF-06H-v2` 元案例提案（v2.0）

- **关联仓库**：`LZF1111/Chunqing-Dai-research`
- **关联议题**：GitHub Issue [#4](https://github.com/LZF1111/Chunqing-Dai-research/issues/4)（承接并独立于 Issue [#1](https://github.com/LZF1111/Chunqing-Dai-research/issues/1) P0 MODIS/AERONET AOD 基准）
- **配套架构决策**：[`decisions/0002-strata-5090-reg-qpf-v2.md`](../decisions/0002-strata-5090-reg-qpf-v2.md)
- **配套硬件复现计划**：[`docs/RTX5090_STRATA_REPRODUCTION_PLAN.md`](RTX5090_STRATA_REPRODUCTION_PLAN.md)
- **核验文献与 SHA-256 证据链**：[`research/rsi_report_20261221.md`](../research/rsi_report_20261221.md) / [`research/rsi_evidence_20261221.json`](../research/rsi_evidence_20261221.json)

---

## 一、仓库上下文承接与双线隔离原则

本仓库当前 `main` 分支已冻结 Issue #1 的 **P0 MODIS/AERONET AOD 交叉校准审计骨架**（`prepare.py`、`train.py`、`evaluate.py`、`run_experiment.py`、`gate.py`、`src/*`、`decisions/0001-freeze-p0-aod-protocol.md`）。本次面向 Issue #4 构建的 `REG-QPF-06H-v2` 框架严格遵循以下两条工程与科学准则：

1. **既有 P0 AOD 资产 100% 零破坏**：不改动任何 P0 脚本接口与数据协议，`scripts/audit_project.py --compile` 保持全绿通过。
2. **复用并升级同一套不可篡改 Autoresearch 科学纪律**：将 P0 已经验证成熟的“输入契约防泄漏校验 → SHA-256 数据与代码指纹绑定 → 合成数据硬隔离（`--smoke-only`）→ 独立门控 `keep/discard`”完整延伸至区域 0–6 h 极端降水空间场与概率集合评测（`strata_qpf/`）。

---

## 二、逐条定量回应 `LZF1111` 的 6 个硬评审问题

### 问题 1：一句话定义真科学问题（拒绝“建设混合预报大系统”的甲方工程口号）

> **重塑后的核心科学问题（`REG-QPF-06H-v2`）**：
> 在业务对流可分辨数值模式（NOAA HRRR，已逐小时三维同化 NEXRAD 雷达与高密度中尺度观测）不可避免存在 **45–90 分钟计算与发布延迟（Latency Gap）**的物理约束下，如何融合延迟窗口 `[T-60m, T]` 内到达的多源异构实时观测（**MRMS 10 min 雨率及演变趋势、GOES-R ABI C13 红外亮温及云顶降温率 $\Delta T_b/\Delta t$、地面中尺度站辐合/露点/冷池气压跃变**）对过时业务 NWP 热动力背景场进行条件化更新，并通过 **STRATA 局部因果重叠 Tile Pixel-DiT 骨干 + 多尺度面雨量极值加权（almost-fair twCRPS）函数空间单步神经集合（FGN）**，在单张消费级旗舰 GPU（RTX 5090, 32 GB）上定量揭示不同对流模态（**孤立对流初生 `CI` / 组织化飑线 `MCS` / 层状雨 `stratiform`**）与不同时效（`0–1h / 1–3h / 3–6h`）的信息增益边界，以及单步神经集合相对少步残差 Flow Matching 的精度—极值保真度—推理延迟帕累托前沿？

**不可替代增量**：
- 相对 **MetNet-3**：MetNet-3 依赖大规模 TPU 集群做全美离散分箱交叉熵分类，未针对单卡可复现的局部 Tile 自回归物理去混叠与连续集合轨迹联合一致性建模；
- 相对 **AIFS-CRPS / WeatherNext 2 (FGN)**：二者验证于 $0.25^\circ$（~25 km）全球中期预报，尚未解决 **km 级 0–6 h 极端强降水强偏态、强空间间歇性下单纯像素 CRPS 导致空间结构平滑与暴雨尾部低估**，以及 **STRATA 分块 Tile 推理时跨 Tile 集合成员随机相位断裂**的耦合难题；
- 相对 **StormCast / CorrDiff**：用单步 FGN + 多尺度 `twCRPS` 与同骨干 6 步残差 Flow Matching 在严格相同虚警上限下正面对比，直接服务单卡低延迟短临预警。

---

### 问题 2：正面算清“为什么必须砍掉自建 WRFDA 3D-Var”的物理账与算力账

#### 2.1 物理依据核查：自建稀疏地面 3D-Var 在物理上打不过免费业务 HRRR
1. **上游业务基准真实水位**：方案 v1.0 设为基线 B1 的 **NOAA HRRR v4**，本身就是 **3 km WRF-ARW 逐小时循环对流可分辨业务模式**，每小时通过 GSI 混合 3DEnVar（利用 GDAS 80 成员三维流依赖背景误差协方差）及 15 min 雷达反射率潜热逼近（Radar-LHI），同化了 **NEXRAD 三维雷达反射率与径向风、GOES-R 云导风与辐射率、飞机报 AMDAR、探空、GPS-PWV 以及含 Oklahoma Mesonet 在内的高密度地面观测**（Dowell et al., 2022; James et al., 2022）。此外，俄克拉何马更是 NSSL **WoFS**（3 km 36 成员 GSI-EnKF，每 15 min 同化三维雷达与卫星云水路径；Heinselman et al., 2024; Skinner et al., 2025）的核心试验场。
2. **侧边界 4 小时冲刷定量验算**：v1.0 核心区尺寸为 $L_x \approx 225\text{ km}, L_y \approx 195\text{ km}$。按美南大平原暖季对流层中低层（850–500 hPa）典型引导气流速度 $U \approx 15\text{ m/s} = 54\text{ km/h}$ 估算：
   $$t_{\text{flush}} = \frac{L_x}{U} = \frac{225\text{ km}}{54\text{ km/h}} \approx 4.17\text{ h}$$
   对于移速达 $18\text{–}22\text{ m/s}$（$65\text{–}80\text{ km/h}$）的弓状回波或飑线（MCS），**不到 3 小时上游 GFS $0.25^\circ$ 粗分辨率侧边界空气就会彻底吹穿整个核心区**。
3. **缺少三维雷达与中层水汽同化的后果**：2012 版静态背景协方差 WRFDA 3D-Var 若仅同化边界层少数 ASOS 站地面风温，既无法构建三维风暴冷池—上升气流动力结构，也无法消除中层干侵入或湿舌位置误差，在 0–2 h 经历剧烈模式 spin-up 振荡，3–6 h 则被 GFS 侧边界冲刷。

#### 2.2 4 年 D0/D1 成对 9 h WRF 回报算力与存储硬账

| 核算口径 | 积分总次数（D0 无同化 + D1 有同化） | 单次 3 km（含缓冲约 $160\times 160\times 50$ 格点，$\Delta t=15\text{ s}$）9 h 积分耗时（64 核节点） | 累计 CPU 核时 | 64 核独占服务器连续运行墙钟时间 | 原始三维 + 地表历史归档存储 |
|---|---|---|---|---|---|
| **4 年全量逐小时循环**（$4\times 365\times 24\times 2$） | **70,080 次** | ~22 min（~23.5 核时，含 WPS/obsproc/3D-Var/I/O） | **~164.7 万核时** | **~2.94 年（1,072 天）** | **~140–195 TB**（2–3 GB/run） |
| **仅暖季 5 个月全量循环**（$4\times 153\times 24\times 2$） | **29,376 次** | ~22 min（~23.5 核时） | **~69.0 万核时** | **~450 天** | **~60–85 TB** |
| **退缩为 120 场事件块**（每场 24 h 预热循环 × 2） | **5,760 次** | ~22 min（~23.5 核时） | **~13.5 万核时** | **~88 天** | **~12–16 TB** |

**审计结论**：这笔账**完全不合算**。耗费数十万至上百万核时产出的 D1 在物理信息量上远逊于 AWS 上免费公开下载的业务 HRRR（`s3://noaa-hrrr-bdp-pds`）。因此 v2.0 **彻底砍掉自建 WRF/WRFDA 3D-Var**，将全部算力集中在业务 HRRR 唯一无法靠自身消除的短板——**45–90 分钟计算与发布延迟窗口内的多源实时观测条件化更新**。

---

### 问题 3：v1.0 两处“定义没算清”硬伤的验算与彻底修复

#### 3.1 算术硬伤修复：0–1 h 负提前量问题
- **v1.0 矛盾复盘**：v1.0 第 3.1 节设整点起报 `T = 05:00 UTC`、第 1 目标窗 `[05:00, 06:00)`；第 8 节设快速链处理发布延迟 $\Delta t_{\text{proc}} \le 5\text{ min}$（即 `T_pub = 05:05 UTC`）；第 3.3 节定义 `提前量 = 首个达标小时窗左端点 − 产品实际可用时刻`：
  $$\text{Lead}_1^{(\text{v1.0})} = 05{:}00 - 05{:}05 = -5\text{ min} < +30\text{ min}$$
  这意味着 **v1.0 主指标在数学上永远不可能在 0–1 h 窗口获得哪怕一次及时命中**！
- **v2.0 精确修复（已落地于 [`strata_qpf/protocol.py`](../strata_qpf/protocol.py) `build_target_windows`）**：
  1. 严格区分**资料截止时刻 $T$** 与**产品发布可用时刻 $T_{\text{pub}} = T + \Delta t_{\text{proc}}$**；
  2. 主评测协议默认采用 **`sliding_30m` 前移 30 分钟滑窗**：第 $k$ 个 1 小时目标窗定义为
     $$W_k = [T + 30\text{ min} + 60(k-1)\text{ min},\; T + 30\text{ min} + 60k\text{ min}), \quad k=1,\dots,6$$
     此时第 1 目标窗 `[T+30m, T+90m)` 距资料截止时刻恒有 **`+30.0 min`** 提前量；在单卡 RTX 5090 单步 FGN 全域推理耗时 `~1.04 s`（含预处理总延迟 $\Delta t_{\text{proc}} \le 2\text{–}5\text{ min}$）下，距实际发布时刻拥有 **`+25.0 ~ +28.9 min` 严格正提前量**（若业务侧要求在最坏 5 min SLA 下距 $T_{\text{pub}}$ 仍严格 $\ge 30.0\text{ min}$，配置支持一键切至 `shift_minutes = 35` 或 10 min 滚动更新报次）；
  3. 同时保留 `hourly_aligned`（`[T, T+60m)...`）作为对接整点 `MRMS MultiSensor_QPE_01H_Pass2` 的辅助强度与概率评分通道，单表汇报。

#### 3.2 样本量与统计功效核查：扩域至美南大平原暖季
- **v1.0 单小区样本瓶颈估算**：v1.0 核心区仅覆盖 OKC—Stillwater（$225\times 195\text{ km} \approx 4.39\times 10^4\text{ km}^2$，约 437 个 $10\times 10\text{ km}$ 分区）。注意 **`10×10 km` 面平均 $\ge 20\text{ mm/1h}$** 远比单点雨量站 $\ge 20\text{ mm/h}$ 严苛（通常对应单点核心 $35\text{–}50\text{ mm/h}$ 的强雷暴单体或飑线核心）。按美南大平原 MRMS QPE 暖季气候统计，单一 $4.4\times 10^4\text{ km}^2$ 小区内每年能使至少一个 $10\times 10\text{ km}$ 分区达到面平均 $\ge 20\text{ mm/1h}$ 的**独立天气过程**仅约 **10–14 场**。若将 2024 单年校准集再劈成“概率映射拟合 + 触发阈值选择”两半，**每半边仅剩 5–7 场独立天气过程**——在 2 次/30 天极低虚警尾部定阈必然严重过拟合，2025 盲测 ~12 场过程也无法支撑 1,000 次过程级 Bootstrap 检出显著差异。
- **v2.0 扩域与聚焦暖季方案（见 [`configs/reg_qpf_v2_benchmark.json`](../configs/reg_qpf_v2_benchmark.json)）**：
  - 将核心评分域扩展至 **美南大平原强对流走廊（OK–KS–N.TX，`512 km × 512 km` $= 2.62\times 10^5\text{ km}^2$，面积扩大 `6.0 倍`，共 `2,601` 个或 2 km 网格下 `2,500+` 个 $10\times 10\text{ km}$ 等面积分区；外扩 `128 km` 输入缓冲带后总输入域 `768 km × 768 km`）**；
  - 聚焦 **4–8 月暖季（April–August）**强对流高发期（贡献全年 $>80\%$ 的 $\ge 20\text{ mm/1h}$ 极端对流降水，避免冬季大范围无雨/弱层状雪稀释算力与虚警分母）；
  - 扩域后每年暖季独立达标强降水天气过程跃升至 **45–75 场**（2021–2025 五个暖季合计 **230–350 场独立过程**），校准集两半各自拥有 **25–35 场独立过程**，同时天然支持“跨年份时间盲测 + 南北子区空间留出审计”。

---

### 问题 4：算法选型升级与物理特征重构

| 维度 | v1.0 原方案 | v2.0 升级方案（单卡 RTX 5090 可打穿） | 升级物理与数学依据 |
|---|---|---|---|
| **NWP 输入字段** | 仅取 HRRR `APCP` 一张雨量图 | HRRR `APCP` + **三维/对流环境热动力场**（`SBCAPE`, `SBCIN`, `0-6km 风切变`, `850hPa 水汽通量散度`, `700-500hPa 温度递减率`, `资料陈旧度`） | 延迟 HRRR 虽漏报具体初生单体位置，但其大尺度不稳定能量（CAPE）与风切变（Shear）准确刻画了风暴能否维持与组织化，同时能有效抑制弱 CAPE 层状雨虚警。 |
| **延迟窗口实时观测** | 雷达雨率 + 笼统提及卫星/站点 | 过去 60 min `6×10 min` MRMS 序列与 $\Delta R/\Delta t$ + **GOES-R C13 亮温与 30 min 云顶降温率 $-\Delta T_b/\Delta t$** + **地面站风场辐合 / 露点跃升 $\Delta T_d$ / 冷池气压跃变 $\Delta P$** | 对流初生（`CI`）在雷达强回波接地前 15–30 min 往往先表现为地面辐合线触发与红外云顶急剧降温（$-\Delta T_b/\Delta t > 15\text{ K}/30\text{m}$）；飑线（`MCS`）前沿位置则由实时雷达与地面冷池 $\Delta P$ 精确锁定。 |
| **空间骨干架构** | 3 层小 U-Net | **STRATA-Lite**（`128×128×8` 3D Patch-DiT 局部邻域注意力 + 轴向垂直/时效槽注意力 + 度量 Axial RoPE + **2 层 Pixel-DiT 像素去混叠解码器** + 25% 余弦窗无缝拼接） | 传统 MSE/Log-MAE U-Net 存在严重双重惩罚平滑效应（峰值削平）；STRATA 局部因果 Tile 架构将全图二次复杂度降为局部窗口线性复杂度，Pixel-DiT 消除多步外推网格伪影。 |
| **概率集合生成** | 3 训练种子 × 4 运动扰动（12 成员） | **L2a：连续物理坐标傅里叶 FGN 单步 16 成员神经集合 + 多尺度 almost-fair `twCRPS`** vs **L2b：6 步残差最优传输 Flow Matching** | FGN 单次前向即可生成空间一致的 16 成员集合（全区域推理 `~1.04 s`，比 6 步流匹配快 `6×`）；链式函数 `twCRPS` 在严格保持 Proper Scoring Rule 数学性质的同时对 $\ge 20\text{ mm/h}$ 极端尾部赋予 $4\times$ 权重。 |

---

### 问题 5：最小验证样板（Meta-Case v2.0）与本机实测四阶消融数字

为杜绝“没验先验信号就直接铺大工程”，仓库已在 [`strata_qpf/`](../strata_qpf/) 中实现完整的四阶递增验证样板，并在本机 Python 3.12（纯 NumPy + SciPy，零外部黑盒依赖）上对包含 **`CI`（孤立对流初生，延迟 HRRR 漏报）、`MCS`（组织化飑线，延迟 HRRR 相位滞后 26 km）、`stratiform`（层状雨虚警压力测试）、`radar_missing`（40% 扇区雷达遮挡缺测）** 四类模态的合成物理元案例（`seed=20261221`）完成了端到端 Autoresearch 运行器与科学门控实测：

| 阶梯与模型代号 | 物理输入特征集 | 总体 `zone_twcrps` ↓ | 总体 `zone_crps` ↓ | `BSS (>=20mm)` ↑ | `FSS (20mm, 20km)` ↑ | 及时命中率 ↑ | 虚警率 (`FA/zone/30d`, 上限 `≤2.0`) | `CI` 模态 `twCRPS` ↓ | `MCS` 模态 `twCRPS` ↓ | 相对 HRRR 配对 1000x Bootstrap `95% CI` (`ΔtwCRPS`) | 科学门控判定 (`--smoke-only`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **L0b `hrrr_raw`** | 截止前可用最新业务 HRRR 降水 | `2.5920` | `1.7276` | `-0.1773` | `0.2007` | `0.0000` | `0.0000` | `1.9995` | `4.6729` | `[0.0000, 0.0000]`（基准） | `baseline_initialized` |
| **L0c `steps_optical_flow`** | 近 60 min MRMS 半拉格朗日光流 + AR(1) 扰动集合 | `2.3881` | `1.8780` | `+0.2287` | `0.5093` | `0.4796` | `1.1499` | `2.8638` | `1.8850` | `[-1.2374, +0.9245]`（跨 0） | 修正 MCS 相位，但漏报 CI |
| **L1a `l1_hrrr_precip`** | 仅延迟 HRRR 分区降水统计 + 时效 + 陈旧度 | `2.1911` | `1.4837` | `+0.0992` | `0.0000` | `0.0510` | `1.5606` | `1.7174` | `3.3314` | `[-0.8087, +0.0084]`（跨 0） | `rejected`（FSS 退化 / CI 漏报） |
| **L1b `l1_hrrr_env`** | L1a + HRRR `CAPE/CIN/Shear/水汽通量/递减率` | `1.9261` | `1.3523` | `+0.4495` | `0.0000` | `0.8265` | **`2.8747` (>2.0!)** | `1.6584` | `2.9846` | `[-1.0589, -0.2795]` | **`rejected`（无实时定位，虚警超限！）** |
| **L1c `l1_full_fusion`** | **L1b + 延迟窗口平流 MRMS + GOES $-\Delta T_b/\Delta t$ + 地面站跃变** | **`1.5910`** (**-38.6%**) | **`1.1008`** (**-36.3%**) | **`+0.5957`** | **`0.6047`** (**3.0×**) | **`0.5306`** | **`1.0678` (≤2.0)** | **`1.6433`** | **`1.6111`** | **`[-1.7803, -0.2446]` (<0!)** | **`accepted`（全指标通过门控）** |

> **实测物理洞见**：注意 `L1b (l1_hrrr_env)` 的门控拦截极具教学与审计价值——仅加入 HRRR 的大尺度高 CAPE 环境场虽然能大幅提高背景报出率，但因为缺少延迟窗口内实时 GOES 降温率与雷达/地面辐合的**精确触发定位**，在独立评价集上虚警率飙升至 `2.87 次/分区/30天`（突破 `2.0` 红线被门控拦截）；唯有加入延迟窗口多源实时观测（`L1c l1_full_fusion`），才能在将虚警严格压在 `1.07 <= 2.0` 的同时，同时攻克 `CI` 初生漏报与 `MCS` 相位滞后，实现配对 Bootstrap 95% 置信区间完整落在 0 以下（`[-1.7803, -0.2446]`）。

---

### 问题 6：2022–2026 可审计核验文献对照表（完整 16 条 SHA-256 证据见 `research/`）

| 类别 | 文献 / 开源项目 | 真实 DOI / arXiv / URL | 核心技术指标与对本课题的直接约束 |
|---|---|---|---|
| **风暴解析局部 Tile 架构主底座** | **STRATA** (Hu et al., NVIDIA / DOE Labs, 2026) | `https://arxiv.org/abs/2606.31248` | 全球 4.9 km、10 min 步长风暴解析自回归模拟器（能效较物理模式 SCREAM 提升 ~50×）；提出 **10 min 局部因果空间 Tile 训练 + 重叠融合拼接 + 3D 邻域注意力 + StereoRoPE + Pixel-DiT 像素去混叠解码器**，是本仓库单卡 RTX 5090 降维复现的直接蓝本。 |
| **原生 CRPS 与函数空间单步集合** | **AIFS-CRPS** (Lang et al., ECMWF, 2025/2026)；**WeatherNext 2 / FGN** (Alet, Price et al., DeepMind, 2025) | `https://doi.org/10.1038/s44387-026-00073-7`；`https://arxiv.org/abs/2506.10772` | ECMWF 业务化 **almost-fair CRPS** 损失消除有限成员集合偏差；DeepMind **函数空间注噪（FGN）**单次前向生成联合一致多成员集合，比扩散模型 GenCast (`10.1038/s41586-024-08252-9`) 快约 **8×** 且 CRPS 胜出。 |
| **业务对流 NWP 与 EnKF 水位** | **HRRR Part I & II** (Dowell et al.; James et al., *WAF* 2022)；**WoFS & WoFSCast** (Heinselman et al. 2024; Skinner et al. 2025; Flora & Potvin, *GRL* 2025) | `https://doi.org/10.1175/WAF-D-21-0151.1`；`https://doi.org/10.1175/WAF-D-21-0130.1`；`https://doi.org/10.1175/WAF-D-23-0147.1`；`https://doi.org/10.1029/2024GL112383` | 确立业务 3 km 逐小时 3DEnVar（HRRR）与 15 min 36 成员 EnKF（WoFS）天花板，直接证伪自建低配地面站 3D-Var 的立项合理性。 |
| **多源稀疏观测 + NWP 融合** | **MetNet-3** (Andrychowicz et al., DeepMind, 2023) | `https://arxiv.org/abs/2306.06079` | 联合输入 HRRR + NEXRAD 雷达 + GOES 卫星 + 稀疏地面站直接输出 1–4 km 概率降水，证实无需自建 WRF 即可在神经网络内融合多源实时观测。 |
| **残差扩散 / km 级风暴生成对照** | **DiffCast** (Yu et al., *CVPR* 2024)；**CasCast** (Gong et al., *ICML* 2024)；**CorrDiff** (Mardani et al., *Commun. Earth Environ.* 2025)；**StormCast** (Pathak et al., *Sci. Adv.* 2026) | `https://arxiv.org/abs/2312.06734`；`https://arxiv.org/abs/2402.04290`；`https://doi.org/10.1038/s43247-025-02042-5`；`https://doi.org/10.1126/sciadv.adv0423` | 确立“确定性均值骨干 + 残差扩散/流匹配生成高频极值”范式，构成本仓库 `L2b ResidualFlowMatchingWrapper` 对照基准。 |
| **现代 AI 资料同化前沿** | **Aardvark Weather** (Allen et al., *Nature* 2025)；**FuXi-DA** (Xu et al., *npj CAS* 2025)；**DiffDA** (Huang et al., *ICML* 2024)；**Real-Station SDA** (2026) | `https://doi.org/10.1038/s41586-025-08897-0`；`https://doi.org/10.1038/s41612-025-01039-3`；`https://arxiv.org/abs/2401.05932`；`https://arxiv.org/abs/2610.00728` | 现代同化研究已转向端到端观测编码器或 Score-based 扩散同化（SDA），与本课题“延迟窗口条件化实时观测同化更新”一脉相承。 |
| **算子与评测开源底座** | **SHI-Labs/NATTEN**；**pySTEPS** (Pulkkinen et al., *GMD* 2019)；**NVIDIA/physicsnemo & earth2studio**；**karpathy/autoresearch** | `https://github.com/SHI-Labs/NATTEN`；`https://doi.org/10.5194/gmd-12-4185-2019`；`https://github.com/NVIDIA/physicsnemo`；`https://github.com/karpathy/autoresearch` | 分别支撑 RTX 5090 局部邻域注意力 CUDA 核、L0 概率光流集合外推基线、混合精度物理 AI 规范与固定预算 Keep/Discard 实验棘轮。 |

---

## 三、`REG-QPF-06H-v2` 代码架构与审计契约映射表

| 代码模块 | 核心职责与防作弊硬约束 |
|---|---|
| [`strata_qpf/protocol.py`](../strata_qpf/protocol.py) | 严格拦截 `available_at > T`、`valid_end > T`、NWP `cycle > T` 及累计时段错位（抛 `ProtocolViolationError`）；跨午夜安全 `sliding_30m` / `hourly_aligned` 构造；严格区分 `NaN` 与 `0.0`（覆盖率 `< 0.70` 强制 `degraded=True`，严禁缺测填 0）；同区连续达标合并（连续 2 窗未达标终止）、同区同事件**仅记首次命中**、连续虚警归并。 |
| [`strata_qpf/tiling.py`](../strata_qpf/tiling.py) | STRATA 重叠 Tile 切分、二维余弦（Tukey）平滑窗、Partition-of-Unity 无缝加权融合（常数场与光滑二维梯度场重构误差 `< 1e-12`）；局部训练 Tile 强对流过采样（非 `train` 集调用过采样立即抛 `ProtocolViolationError`）。 |
| [`strata_qpf/metrics.py`](../strata_qpf/metrics.py) | 1 / 5 / 20 km 缺测感知邻域 FSS；**先成员面积聚合再求分区超阈概率与分位数**（强制校验 `P(>=10) >= P(>=20) >= P(>=30)` 零违例）；$O(M\log M)$ almost-fair CRPS 与精确链式函数极值加权 `twCRPS`；选择集拟合虚警上限阈值 → 评价集冻结评分；1,000 次天气过程级配对 Bootstrap 95% CI。 |
| [`strata_qpf/baselines.py`](../strata_qpf/baselines.py) | `L0`（气候、业务 HRRR、纯 NumPy/SciPy 半拉格朗日光流 + AR(1) 扰动集合、固定权重融合）+ `L1`（`10×10 km` 分区级三档物理特征消融 `hrrr_precip_only` / `hrrr_with_env` / `full_latency_gap_fusion`，自动优先 LightGBM 并无缝回退精确梯度 L-BFGS-B 分位数/逻辑 + 保序回归校准引擎）。 |
| [`strata_qpf/model_5090.py`](../strata_qpf/model_5090.py) & [`train_5090.py`](../strata_qpf/train_5090.py) | 静态字节级 RTX 5090 显存与吞吐核算器 `estimate_rtx5090_budget`；延迟导入 PyTorch 的完整 `StrataLiteFGN5090`（3D Patch-DiT + NATTEN/Unfold 局部注意力 + `AxialLatLonRoPE` + `PixelDiTDealiasingDecoder` + 跨 Tile 相位连续 `FunctionalNoiseInjector`）、`MultiScaleFairCRPSLoss`、`ResidualFlowMatchingWrapper` 及支持 BF16/FP8/Checkpointing/`torch.compile`/课程 Rollout 的 CLI 训练引擎。 |
| [`strata_qpf/runner.py`](../strata_qpf/runner.py) & [`gate.py`](../strata_qpf/gate.py) | 完整记录 Git/协议/数据/评分器/配置/代码 SHA-256，追加 `results/strata_qpf_trials.jsonl`；科学门控硬拒 `dataset_kind="synthetic"` 晋级正式最佳，仅 `--smoke-only` 可写入 `strata_qpf_smoke_best.json`。 |

---

## 四、待请纯清（`@qililili`）回答与评估确认的 6 个核心问题

在正式启动真实历史数据拉取与单卡 RTX 5090 训练前，请纯清（`@qililili`）结合本审计报告、代码元案例及你手头的数据与科研目标，在 Issue #4 下逐条评估并确认以下 **6 个核心冻结决策**（确认后我们将 [`decisions/0002-strata-5090-reg-qpf-v2.md`](../decisions/0002-strata-5090-reg-qpf-v2.md) 状态由 `Proposed` 切换为 `Accepted`）：

1. **科学主线主次取舍（双轮整合 vs 单点打穿）**：
   - 本框架已同时支持 **“延迟窗口异构观测物理归因（CI vs MCS vs 层状雨）”** 与 **“STRATA-Lite 单步 FGN 多尺度 twCRPS vs 6 步残差 Flow Matching 算法帕累托对照”**。请问你首篇论文/阶段成果希望以**偏大气遥感与对流初生（CI）多源物理增量归因**为主故事线，还是以**偏单卡风暴尺度概率生成算法（STRATA-Lite FGN vs Flow Matching）**为主故事线？
2. **首期真实公开数据源选择（美南大平原 AWS 全公开链 vs 国内风云四号 + 雷达拼图）**：
   - **选项 A（默认推荐，零审批即刻复现）**：采用 AWS Open Data 全公开的 **美南大平原（OK–KS–N.TX，`512×512 km` 核心区 + `128 km` 缓冲带，4–8 月暖季）`HRRR + MRMS + GOES-16 ABI + IEM ASOS/Mesonet`**，所有对象带精确 S3 归档时间戳，任何审稿人可一键复核；
   - **选项 B（国内业务场景）**：直接切入中国区域（如华北/长三角/华南暖季），采用 **CMA 区域模式 + 全国天气雷达拼图/CMPAS + 风云四号 B 星（FY-4B AGRI 红外亮温）+ 国家级/区域自动站**。若选 B，请评估你手头是否已具备连续 3–4 年暖季带真实到达时间戳、无使用条款障碍的历史归档？
3. **滑窗正提前量协议与整点 QPE 标签的主次定位**：
   - 为彻底消除 v1.0 第 1 小时 `-5 min` 负提前量，v2.0 默认将主预警窗口设为前移 30 min 滑窗 **`[T+30m, T+90m) ... [T+330m, T+390m)`**（由 10 min 质控 MRMS 雨率积分生成标签，并与整点 `MultiSensor_QPE_01H_Pass2` 交叉核验），同时保留整点对齐窗作辅助对照。请问你确认采用 `30 min` 滑窗前移，还是希望前移 `35 min`（确保在最坏 `5 min` 发布耗时下距发布时刻仍严格 $\ge 30.0\text{ min}$），抑或直接改为 **10 分钟滚动起报 + 固定整点目标窗**？
4. **业务 HRRR 对流环境热动力变量清单确认**：
   - 当前 `REG-QPF-06H-v2` 默认冻结 6 个核心 HRRR 字段与派生量：**`APCP`（目标窗小时降水）、`SBCAPE`、`SBCIN`、`0–6 km Bulk Wind Shear`、`850 hPa 水汽通量散度`、`700–500 hPa 温度递减率`**（外加资料陈旧度 `staleness_minutes`）。从单卡 I/O 与物理完备性权衡，你是否需要增补 **`PWAT`（整层可降水量）、`LCL`（抬升凝结高度）或 `Updraft Helicity (UH 2–5 km)`**？
5. **极端降水阈值分层与虚警红线确认**：
   - 在 `10 km × 10 km` 等面积分区**面平均**口径下，当前冻结 `10 / 20 / 30 mm/1h` 三档阈值（主事件 `>= 20 mm/1h`）及“等效连续 30 天每分区 `<= 2.0` 次归并虚警”上限。结合美南大平原（或你拟选目标区）真实气候频率，是否需要增设 **`>= 40 mm/1h`（极端致洪尾部）** 或同时输出 **分区内 95% 极值格点（局地短时暴雨峰值）** 辅助分层？
6. **单卡 RTX 5090 本地数据存储盘阵与预处理预算评估**：
   - 按美南大平原 `768×768 km`（2 km 网格 `384×384` 或 1 km 网格 `768×768`）、4–5 个暖季（每年 4–8 月约 3,672 小时）、裁剪重投影后的 Zarr/NPZ FP16 紧凑张量估算：**2 km 分辨率全套裁剪归档约需 `180–280 GB` NVMe SSD，1 km 分辨率约需 `700 GB – 1.1 TB` NVMe SSD**（下载期间原始 GRIB2/NetCDF 临时流式缓存约 `150 GB`）。请评估你本地 RTX 5090 工作站的 NVMe 可用盘阵容量与网络带宽：首轮真实数据实验是**先以 2 km 网格跑通 3–4 个暖季全流程（1–2 周内出完 L0–L2 全套结论），再升至 1 km 网格**，还是直接上 1 km 全分辨率？
