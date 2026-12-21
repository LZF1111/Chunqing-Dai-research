# 本地研究上下文（Issue #1 & Issue #4 双线并存）

## 来源

- 仓库：https://github.com/LZF1111/Chunqing-Dai-research
- Issue #1（P0 MODIS/AERONET AOD）：https://github.com/LZF1111/Chunqing-Dai-research/issues/1
- Issue #4（`REG-QPF-06H-v2` 区域 0–6h 极端降水概率预报 & 单卡 RTX 5090 STRATA 复现）：https://github.com/LZF1111/Chunqing-Dai-research/issues/4
- 本地快照更新日期：2026-12-21

---

## Track 1：Issue #1 — P0 MODIS/AERONET AOD 交叉校准

### 当前目标

建立可以长期运行和审计的 atmospheric remote sensing autoresearch。优先推进 P0 MODIS/AERONET AOD 交叉校准，后续扩展到其他遥感反演方向。

### 当前阶段

当前阶段是 M0 审计和真实数据准备。仓库根目录入口（`prepare.py`, `train.py`, `evaluate.py`, `run_experiment.py`, `gate.py`, `src/*`）完整服务于 P0 AOD 基准：

- 配准 CSV 的字段和数值检查、按年份时间切分与按站点留出切分
- 均值、官方卫星 AOD、岭回归、随机森林和 MLP 基线
- 固定评估指标、单次实验日志与结果门控入口

真实 MODIS/AERONET 文件下载和自动空间配准仍属于接入工作。接入完成前，合成样例只能用于软件检查。

### 进入 M1 的条件

真实数据 manifest 已冻结，时间和站点留出结果已生成，所有基线均已记录，数据泄漏审计通过，且 `gate.py` 已经在多个 seed 上验证过接受和拒绝逻辑。

---

## Track 2：Issue #4 — `REG-QPF-06H-v2` 单卡 RTX 5090 STRATA-Lite 区域极端降水概率预报

### 课题重塑与核心目标

针对 Issue #4 v1.0 审计暴露出的“低配自建 WRFDA 3D-Var 算力倒挂、0–1h 负提前量、单小区强事件样本过薄、U-Net 平滑极值”四大问题，建立 `REG-QPF-06H-v2` 元案例与代码框架（位于 `strata_qpf/`、`configs/`、`docs/`、`research/`、`tests/`，**对 Track 1 零侵入**）：

1. **物理真缝隙**：砍掉自建 WRF 3D-Var，以公开业务 **HRRR（降水 + CAPE/CIN/风切变/水汽通量等对流环境场）** 为物理背景，专攻 HRRR **45–90 min 发布延迟窗口（Latency Gap）**内的多源实时观测条件化更新（MRMS 10 min 雨率及趋势、GOES-R C13 红外亮温及降温率 $\Delta T_b/\Delta t$、地面站风温湿压跃变）。
2. **单卡 RTX 5090 算法底座**：复现 **NVIDIA STRATA (arXiv:2606.31248)** 核心局部因果架构（`128×128×8` 重叠空间 Tile 训练 + NATTEN 局部邻域注意力 + 轴向垂直/时效槽注意力 + 区域度量 Axial RoPE + 2 层 Pixel-DiT 像素空间去混叠解码 + 25% 重叠余弦窗无缝拼接），融合 **AIFS-CRPS / WeatherNext 2 (FGN)** 连续坐标傅里叶函数注噪单步 16 成员集合与多尺度 almost-fair `twCRPS` 损失，并提供 6 步残差 Flow Matching 正面对照。

### 进入真实数据 S1/S2 的前置条件

1. `tests/test_strata_qpf.py` 全套因果边界、滑窗正提前量、Tile 无缝拼接、成员先面积聚合、L0/L1 特征消融、RTX 5090 显存预算核算与科学门控单测 100% 通过。
2. 研究负责人 `@qililili` 在 Issue #4 回复审计文档 [`docs/ISSUE4_AUDIT_AND_META_CASE_V2.md`](docs/ISSUE4_AUDIT_AND_META_CASE_V2.md) 中的 6 个核心问题，冻结 [`decisions/0002-strata-5090-reg-qpf-v2.md`](decisions/0002-strata-5090-reg-qpf-v2.md)。
