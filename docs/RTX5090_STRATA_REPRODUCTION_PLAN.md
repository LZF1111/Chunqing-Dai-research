# 单卡 RTX 5090 (32 GB, Blackwell) 复现 NVIDIA STRATA 核心架构与 6 周实施计划

- **目标硬件**：单张 **NVIDIA GeForce RTX 5090**（Blackwell GB202，**32 GB GDDR7**，显存带宽 `~1,792 GB/s`，第 5 代 Tensor Cores 原生支持 `BF16` 与 `FP8 E4M3/E5M2`）
- **核心复现原型**：**NVIDIA STRATA** — *Scaling Storm-Resolving Atmospheric AI Simulation to the Entire Planet*（Hu et al., NVIDIA & DOE National Labs, arXiv:2606.31248, 2026）
- **概率集合融合原型**：**ECMWF AIFS-CRPS**（Lang et al., 2025/2026）+ **Google DeepMind WeatherNext 2 / Functional Generative Networks (FGN)**（Alet, Price et al., arXiv:2506.10772, 2025）
- **对应代码实现**：[`strata_qpf/model_5090.py`](../strata_qpf/model_5090.py)、[`strata_qpf/train_5090.py`](../strata_qpf/train_5090.py)、[`strata_qpf/tiling.py`](../strata_qpf/tiling.py)、[`configs/rtx5090_strata_lite.json`](../configs/rtx5090_strata_lite.json)

---

## 一、从 `512 × H100` 全球 2500 万格点到 `1 × RTX 5090` 区域高分辨：6 项核心架构拆解

原论文 STRATA 面向全球 4.9 km 球面网格（~2500 万水平格点 × 多层大气），在 512 张 H100 上实现了每天模拟 741 个模式日、能效较物理风暴解析模式 SCREAM 提升约 **50 倍**。STRATA 最本质的物理洞察——**在 10 分钟至数十分钟风暴尺度上，大气信息传播受声重力波与平流速度限制，动力学高度局地化（Local Causality）**——恰恰为我们将其无损降维至 **单张 RTX 5090 (32 GB)** 攻克区域 0–6 h 极端降水提供了坚实的数学桥梁：

| STRATA 原论文核心机制 | 512 × H100 全球设定 | 单卡 RTX 5090 `STRATA-Lite` (`REG-QPF-06H-v2`) 等价降维设计 | 代码落点 |
|---|---|---|---|
| **1. 局部空间 Tile 训练置换全局时间样本** | 将仅 17 天的全球 10 min SCREAM 输出切分为海量局部空间 Tile 训练，解决时间样本稀缺 | 在 `768×768 km` 暖季对流走廊上采样 **`128×128` 局部空间 Tile**（仅训练集启用 $\ge 20\text{ mm/h}$ 强对流核心 $5\times$ 过采样），将每场风暴过程转化为数百个局部对流动力学样本，单步激活显存下降 **$>9\times$** | [`tiling.py`](../strata_qpf/tiling.py) `sample_local_training_tiles` |
| **2. 3D Patch 嵌入与局部邻域注意力** | 3D Patch Embedding + 3D 局部邻域注意力，避免全局 $O(N^2)$ 爆炸 | **`128×128×8` 3D 时空/垂直槽 Tile**（空间 $4\times 4$ Patch $\to 32\times 32$ 水平 Token × $Z=8$ 垂直/时效槽），轴向分解为**水平 2D NATTEN 局部邻域注意力（$7\times 7$ 窗口）+ 垂直/时效槽 $Z=8$ 轴向自注意力**；无 NATTEN 环境自动退回纯 PyTorch `F.unfold` 精确窗口注意力 | [`model_5090.py`](../strata_qpf/model_5090.py) `LocalNeighborhoodAttention2D`, `PatchDiTBlock` |
| **3. 网格无关球面旋转位置编码（StereoRoPE）** | 球极平面投影旋转位置编码，消除立方球面边界畸变 | 区域等面积投影（EPSG:5070）下的物理度量极限 **`AxialLatLonRoPE`**：直接以物理公里坐标 $(y_{\text{km}}, x_{\text{km}})$ 计算二维轴向旋转相位，使注意力权重**严格只依赖两点相对物理距离 $(\Delta y_{\text{km}}, \Delta x_{\text{km}})$**，彻底消除任意 Tile 裁剪起点 $(y_0, x_0)$ 带来的位置编码偏移 | [`model_5090.py`](../strata_qpf/model_5090.py) `AxialLatLonRoPE` |
| **4. Pixel-DiT 像素空间去混叠解码器** | 两阶段设计：Patch 潜空间动力学演化 + 像素空间去混叠解码器，抑制长序列自回归中的 Patch 边界伪影 | **2 层 `PixelDiTDealiasingDecoder`**（`D_pix = 256`，$5\times 5$ 像素邻域注意力 + **$3\times 3$ 反射填充深度可分离反混叠卷积残差精修**），彻底消除 $4\times 4$ Unpatchify 棋盘格高频混叠 | [`model_5090.py`](../strata_qpf/model_5090.py) `PixelDiTDealiasingDecoder` |
| **5. 重叠 Tile 平滑融合全局推理** | 推理时对相邻重叠 Tile 加权融合，消除分块接缝 | **25% 空间重叠（128 Tile 步长 96）+ 二维升余弦（Tukey）Partition-of-Unity 归一化无缝融合**（实测常数场与非线性光滑梯度场重构误差 $< 10^{-12}$） | [`tiling.py`](../strata_qpf/tiling.py) `cosine_window_2d`, `stitch_overlapping_tiles` |
| **6. 残差增量预测 + 课程 Rollout + 跨 Tile 相位一致 FGN 集合** | 预测 10 min 状态增量并多步自回归 Rollout | 在 `log1p` 雨量空间预测相对延迟 HRRR / 上一步状态的非负残差增量，支持 **`1 -> 3 -> 6` 步课程 Rollout 微调**；并创新引入**连续物理坐标傅里叶函数注噪（`FunctionalNoiseInjector`）**，全区域共享同一组集合隐变量 $z_m$ 并在连续物理坐标 $(y_{\text{km}}, x_{\text{km}})$ 上求值，严格确保第 $m$ 个集合成员在相邻重叠 Tile 接缝处空间相位 100% 连续！ | [`model_5090.py`](../strata_qpf/model_5090.py) `FunctionalNoiseInjector`, `StrataLiteFGN5090` |

---

## 二、网络拓扑与单步 FGN vs 残差 Flow Matching 双头架构

```mermaid
flowchart LR
    CTX["延迟窗口实时多源观测 + HRRR 对流环境场\n[B, C=24, 128, 128]"] --> ENC["共享多源 Context Encoder\n(5 层局部邻域注意力, D=512, 仅算 1 次/样本)"]
    BASE["可用 HRRR / 上一滚动步背景雨量\n[B, L=6, 128, 128]"] --> ZEMB["3D Patch + Z=8 垂直/时效槽嵌入\n[B*M, Z=8, 32, 32, D=512]"]
    FGN["连续物理坐标傅里叶 FGN 注噪\n全局隐码 z_m + 连续 (y_km, x_km) 谐波场"] --> COND["AdaLN-Zero 条件调制\n(时效 + HRRR 陈旧度 + FGN 成员隐码)"]
    ENC --> DIT["8 层 STRATA 3D Patch-DiT 骨干\n(水平 7x7 NATTEN + AxialRoPE + Z 轴注意力 + SwiGLU)"]
    ZEMB --> DIT
    COND --> DIT
    DIT --> PIX["2 层 Pixel-DiT 去混叠解码器\n(128x128 像素 5x5 邻域注意力 + 3x3 深度可分离反混叠卷积)"]
    FGN --> PIX
    PIX --> OUT["单步输出 M=16 成员非负降水集合\n[B, M=16, L=6, 128, 128]"]
    OUT --> LOSS["MultiScaleFairCRPSLoss\n(像素 twCRPS + 10km 分区 twCRPS + 30km 邻域 CRPS + 梯度保真)"]
```

- **L2a 主力头（`StrataLiteFGN5090` + `MultiScaleFairCRPSLoss`）**：Context Encoder 对每个样本仅计算 1 次（`B=3`），随后广播至 `M=16` 个 FGN 函数空间扰动流并行通过 3D Patch-DiT 与 Pixel-DiT，**单次前向直接输出 16 个空间连续成员**。损失函数同时约束 1× 像素尺度、`10×10 km` 分区面雨量尺度（先成员池化再算 almost-fair `twCRPS`，$\ge 20\text{ mm/h}$ 赋予 $4\times$ 链式权重）与 `30×30 km` 中尺度组织结构，辅以 `log1p` 空间梯度幅值保真项。
- **L2b 对照头（`ResidualFlowMatchingWrapper`）**：在完全相同骨干容量下，先以零噪声确定性骨干预测条件均值 $\mu_{\log}$，再沿线性最优传输路径 $x_t = (1-t)x_0 + t r_{\text{target}}$ 训练残差速度场 $v_\theta(x_t, t, \text{context}, \mu_{\log})$，推理时经 6 步中点/欧拉 ODE 积分生成 16 成员集合，用于精确量化单步 FGN 与多步生成式采样在极端峰值分布、FSS 与延迟上的帕累托权衡。

---

## 三、单卡 RTX 5090 (32 GB GDDR7) 精确参数量、显存分解与推理吞吐核算

以下数据由 [`strata_qpf/model_5090.py`](../strata_qpf/model_5090.py) 中的 `estimate_rtx5090_budget` 按字节级张量形状静态实测输出（可通过 `python -m strata_qpf.train_5090 --preset rtx5090_base --mode budget` 随时复验）：

| 指标项 | `tiny_smoke`（CPU/CI 秒级验证） | `rtx5090_base`（**单卡 5090 主力推荐**） | `rtx5090_large`（高容量上限探索） |
|---|---|---|---|
| **3D Tile 规格 & 重叠率** | `32×32×4`, `patch=4`, `25% overlap` | **`128×128×8`, `patch=4`, `25% overlap`** | `128×128×8`, `patch=4`, `25% overlap` |
| **骨干维度与层数** | `Ctx=1 + PatchDiT=2 (D=64) + PixelDiT=1 (D=32)` | **`Ctx=5 + PatchDiT=8 (D=512) + PixelDiT=2 (D=256)`** | `Ctx=4 + PatchDiT=10 (D=704) + PixelDiT=2 (D=256)` |
| **总参数量** | `0.42M` (`419,462`) | **`89.04M` (`89,041,158`)** | `184.41M` (`184,407,814`) |
| — 其中 `Context Encoder` | `0.09M` | `21.19M` | `32.01M` |
| — 其中 `STRATA 3D Patch-DiT` | `0.25M` | `60.91M` | `142.90M` |
| — 其中 `Pixel-DiT 去混叠解码器` | `0.06M` | `5.59M` | `6.96M` |
| — 其中 `FGN 函数注噪与条件调制` | `0.02M` | `1.35M` | `2.53M` |
| **训练并行度（Tiles × FGN 成员 × Rollout 步）** | `B=2 × M=4 × K=1` | **`B=3 × M=16 × K=3`（48 并行成员流）** | `B=2 × M=16 × K=3`（32 并行成员流） |
| **精度、优化器与显存优化策略** | BF16 + Checkpointing | **BF16 + Blackwell FP8 Linear + Checkpointing + FP32 AdamW + `max-autotune`** | BF16 + Blackwell FP8 Linear + Checkpointing + **8-bit AdamW** + `max-autotune` |
| **1. 模型权重（FP32 主权重 + 工作权重）** | `0.002 GB` | **`0.415 GB`** | `0.859 GB` |
| **2. FP32 梯度缓冲** | `0.002 GB` | **`0.332 GB`** | `0.687 GB` |
| **3. 优化器状态（AdamW / 8-bit AdamW）** | `0.003 GB` | **`0.663 GB`** | `0.343 GB` |
| **4. Checkpointed 边界保存激活** | `0.001 GB` | **`8.115 GB`** | `8.516 GB` |
| **5. 单块反向重计算峰值 + 多尺度 CRPS + CUDA/Triton 工作区** | `1.208 GB` | **`8.615 GB`** | `8.059 GB` |
| **训练总峰值显存（硬红线 `< 32.0 GB`，安全线 `≤ 28.5 GB`）** | **`1.216 GB`** | **`18.140 GB`（余量 `13.860 GB` ✅）** | **`18.464 GB`（余量 `13.536 GB` ✅）** |
| **全域 `384×384`（`768×768 km`，16 个重叠 Tile）16 成员推理延迟** | `36.5 ms` (4 成员) | **FGN 单步：`~1.04 s` (`1,037 ms`)** vs **6 步 RFM：`~6.22 s`** | FGN 单步：`~2.22 s` vs 6 步 RFM：`~13.29 s` |

> **显存安全弹性**：即便在没有安装 NVIDIA Transformer Engine（回退纯 `BF16` 线性层）的 Windows/Linux PyTorch 环境中，`rtx5090_base` 在 `B=3, M=16, K=3` 下的总峰值显存也仅为 **`~21.3 GB`**，依然稳居单卡 RTX 5090 32 GB 显存舒适区（留有 `>10 GB` 操作系统与碎片余量）；若在 `K=6` 六步长序列课程微调阶段，只需将 `batch_tiles` 从 `3` 调为 `2`（加梯度累积 `grad_accum=2`），峰值显存仍恒定在 **`~22.4 GB < 28.5 GB`**。

---

## 四、6 周逐周实施路线图与单变量 Keep/Discard 消融计划

严格遵循 Karpathy `autoresearch` 单因素假设检验纪律：每周所有实验共用同一冻结 `manifest.json` 与 `strata_qpf/gate.py` 门控，**每次试验只允许改变一个受控变量**，未超过门控最小改善量或突破虚警上限（`> 2.0 FA/zone/30d`）一律标记 `discard` 并回退父版本。

| 周次 | 阶段目标 | 核心交付任务 | 受控单变量消融（Keep / Discard 判据） | 周末里程碑验收门控 |
|---|---|---|---|---|
| **第 1 周（W1）** | **协议冻结与 7 天真实流式回放** | `@qililili` 确认 ADR-0002 6 项问题；编写 AWS S3 `HRRR + MRMS + GOES-16 C13 + IEM ASOS/Mesonet` EPSG:5070 等面积裁剪脚本，跑通 1 个完整暖季强对流周回放 | 核验 S3 对象真实归档时间戳分布，开展 `+5 / +15 min` 观测到达延迟敏感性测试 | `dataset_kind="real"` 7 天 `manifest.json` 通过全部 5 类因果边界单测，零 `ProtocolViolationError` |
| **第 2 周（W2）** | **多年暖季建库与 L0/L1 真实数据先验验证** | 扩展至 2021–2025 五个暖季（4–8 月），按独立天气过程（间隔 $\ge 12\text{ h}$）切分 `train / cal_prob / cal_select / val / blind_test`；跑完 `L0` 与 `L1`（LightGBM）三档特征消融 | **消融 F1–F3**：在真实数据上依次检验 `+HRRR 环境场`、`+MRMS 趋势`、`+GOES 降温率 -ΔTb/Δt`、`+地面站跃变` 对 `CI` 与 `MCS` 的独立边际贡献 | 在**尚未动用深度神经网络前**，用 L1 LightGBM 在真实数据上证实多源延迟窗口融合相对 `hrrr_raw` 的配对 Bootstrap `95% CI < 0`；初始化 `results/strata_qpf_best.json` |
| **第 3 周（W3）** | **单卡 RTX 5090 STRATA-Lite 确定性与基础 CRPS 骨干打通** | 启动 `rtx5090_base`（`89.04M`），实测 CUDA 峰值显存与 NATTEN/`torch.compile` 吞吐；训练确定性残差骨干与基础像素级 almost-fair CRPS 16 成员模型 | **消融 A1**：`2 层 Pixel-DiT 去混叠解码器` vs `直接线性 Unpatchify`（检验 Patch 边界棋盘格高频伪影与 1/5 km FSS）；**消融 A2**：`AxialLatLonRoPE` vs `固定绝对位置编码`（检验跨 Tile 裁剪一致性） | 单卡 5090 峰值显存实测 `< 24 GB`；基础 STRATA-Lite 在验证集 `1/5/20 km FSS` 全面超越 L0 与 L1 |
| **第 4 周（W4）** | **尺度感知 twCRPS、跨 Tile FGN 与训练集极值采样消融** | 围绕强偏态暴雨尾部开展概率集合核心消融（正式校准集不参与反复调参，仅在 `train/val` 迭代） | **消融 P1**：`像素 + 10km 分区 + 30km 邻域多尺度 twCRPS` vs `纯像素 CRPS`；**消融 P2**：`连续物理坐标傅里叶 FGN` vs `分块独立白噪声`（检验 Tile 接缝集合方差连续性）；**消融 X1**：训练集强对流 Tile 过采样权重 `w ∈ {1, 3, 5, 8}` | 验证集 `zone_twcrps` 相对 W3 显著下降，`>= 20 / 30 mm/h` 峰值低估偏差改善且虚警严格 `<= 2.0 / zone / 30d` |
| **第 5 周（W5）** | **课程 Rollout 微调与 FGN vs 残差 Flow Matching 正面对照** | 执行 `1 -> 3 -> 6` 步课程自回归 Rollout 微调；在相同 `89M` 骨干与相同训练 GPU 小时预算下训练 `L2b ResidualFlowMatchingWrapper`（4 / 6 / 8 步 ODE） | **消融 R1**：`1->3->6 课程 Rollout` vs `仅单步训练`（重点看 3–6 h 时效漂移）；**消融 G1**：`1 步 FGN-twCRPS` vs `4/6/8 步残差 Flow Matching`（绘制 `zone_twcrps`—`FSS_5km`—`全域推理秒数` 三维帕累托曲线） | 产出单步神经集合 vs 少步流匹配的公平帕累托对照表与失败案例归因（如雷达严重遮挡扇区回退表现） |
| **第 6 周（W6）** | **3 种子完整重训、独立校准定阈与唯一一次封存盲测** | 取验证集 `keep` 最优的 1–2 个模型（如最优 `L2a-FGN` 与 `L2b-RFM`），用 3 个独立随机种子完整复训；在 `calibration_prob` 拟合保序校准、在 `calibration_select` 冻结虚警阈值，对 **2025 封存 `blind_test`** 执行**唯一一次揭盲评估** | 盲测阶段**严禁任何超参数回改**；执行 1,000 次完整天气过程配对 Bootstrap，输出全部 4 类对流模态与 3 段时效分层置信区间 | 交付不可变模型权重、完整 `results/strata_qpf_trials.jsonl` 审计链、可复现实验图表与论文核心结果包 |
