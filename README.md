# Chunqing-Dai-research

持续推进气象与大气遥感相关的可审计 Autoresearch 工作，按周更新研究结果。仓库当前并行承载两条严格隔离、统一门控纪律的研究主线：

1. **Track 1（Issue [#1](https://github.com/LZF1111/Chunqing-Dai-research/issues/1)）**：**P0 MODIS/AERONET AOD 交叉校准基准**（根目录入口 `prepare.py` / `train.py` / `evaluate.py` / `run_experiment.py` / `gate.py` 与 `src/`）。
2. **Track 2（Issue [#4](https://github.com/LZF1111/Chunqing-Dai-research/issues/4)）**：**`REG-QPF-06H-v2` 区域 0–6h 极端降水概率预报 & 单卡 RTX 5090 (32 GB) 复现 NVIDIA STRATA 核心架构**（`strata_qpf/` / `configs/` / `docs/` / `research/` / `tests/`）。

---

## Track 2（Issue #4）：单卡 RTX 5090 STRATA-Lite 区域极端降水概率预报（`REG-QPF-06H-v2`）

### 核心设计与文档索引

- **审计结论、6 大评审问题定量回应与元案例 v2.0**：[`docs/ISSUE4_AUDIT_AND_META_CASE_V2.md`](docs/ISSUE4_AUDIT_AND_META_CASE_V2.md)（含待请 `@qililili` 评估确认的 6 个核心冻结问题）
- **单卡 RTX 5090 (32 GB, Blackwell BF16/FP8) STRATA 复现与 6 周实施计划**：[`docs/RTX5090_STRATA_REPRODUCTION_PLAN.md`](docs/RTX5090_STRATA_REPRODUCTION_PLAN.md)
- **架构决策记录（ADR-0002）**：[`decisions/0002-strata-5090-reg-qpf-v2.md`](decisions/0002-strata-5090-reg-qpf-v2.md)
- **带 SHA-256 哈希链的 16 条 2022–2026 核验文献库**：[`research/rsi_report_20261221.md`](research/rsi_report_20261221.md) / [`research/rsi_evidence_20261221.json`](research/rsi_evidence_20261221.json)
- **冻结评测协议与 5090 模型三档配置**：[`configs/reg_qpf_v2_benchmark.json`](configs/reg_qpf_v2_benchmark.json) / [`configs/rtx5090_strata_lite.json`](configs/rtx5090_strata_lite.json)

### 一键运行全套审计单测与合成元案例消融（仅需标准库 + NumPy + SciPy）

```powershell
# 1. 运行全套自动化审计测试（覆盖 Issue #4 强制 5 类边界算例、滑窗正提前量、STRATA Tile 余弦无缝拼接 <1e-6、
#    先成员面积聚合单调性、CRPS/twCRPS/FSS、L0/L1 延迟窗口特征消融、RTX 5090 32GB 显存核算及 P0 AOD 无回归检查）
python -m unittest discover -s tests -v

# 2. 核算单卡 RTX 5090 (32 GB) 参数量、激活重计算显存分解与全区域 Tile 推理吞吐（无需 GPU 即可静态核验）
python -m strata_qpf.train_5090 --preset rtx5090_base --mode budget

# 3. 生成合成物理元案例（CI 对流初生 / MCS 飑线相位滞后 / 层状雨 / 雷达严重缺测）并跑通 L0 vs L1 Autoresearch 门控冒烟
python -c "from pathlib import Path; from strata_qpf.synthetic_meta_case import generate_synthetic_meta_case; generate_synthetic_meta_case(Path('data/processed_qpf_smoke'))"
python -m strata_qpf.runner --model hrrr_raw --data-dir data/processed_qpf_smoke --experiment-id qpf-smoke-hrrr --hypothesis "Operational delayed HRRR L0 baseline"
python -m strata_qpf.gate --candidate artifacts/strata_qpf/qpf-smoke-hrrr/metrics.json --experiment-id qpf-smoke-hrrr --initialize --smoke-only --replace-best
python -m strata_qpf.runner --model l1_full_fusion --data-dir data/processed_qpf_smoke --experiment-id qpf-smoke-l1-fusion --hypothesis "Latency-gap MRMS+GOES+SFC+HRRR-env fusion improves CI/MCS twCRPS"
python -m strata_qpf.gate --candidate artifacts/strata_qpf/qpf-smoke-l1-fusion/metrics.json --experiment-id qpf-smoke-l1-fusion --smoke-only
```

### 单卡 RTX 5090 (PyTorch >= 2.4) 完整训练、课程 Rollout 与无缝 Tile 推理启动命令

```powershell
# 安装单卡 RTX 5090 依赖组（PyTorch >= 2.4, NATTEN 局部邻域注意力, bitsandbytes 8-bit AdamW）
python -m pip install -e ".[rtx5090,lgbm]"

# 1. 实测 RTX 5090 CUDA 峰值显存与单步 BF16/FP8 吞吐基准
python -m strata_qpf.train_5090 --preset rtx5090_base --mode benchmark --precision bf16 --compile

# 2. L2a：STRATA-Lite + FGN 16 成员多尺度 almost-fair twCRPS 单步局部 Tile 训练（带训练集强对流过采样）
python -m strata_qpf.train_5090 --preset rtx5090_base --head fgn_crps --mode train --data-dir data/processed_qpf_smoke --epochs 20 --compile

# 3. STRATA 1 -> 3 -> 6 步课程自回归 Rollout 微调（抑制多步外推漂移与 Patch 边界混叠）
python -m strata_qpf.train_5090 --preset rtx5090_base --head fgn_crps --mode rollout_finetune --curriculum-steps 1,3,6 --checkpoint artifacts/rtx5090_run/strata_5090_rtx5090_base_fgn_crps.pt --data-dir data/processed_qpf_smoke --epochs 9 --compile

# 4. L2b 对照：同骨干 6 步残差最优传输 Flow Matching 训练
python -m strata_qpf.train_5090 --preset rtx5090_base --head rfm --mode train --data-dir data/processed_qpf_smoke --epochs 20 --compile

# 5. 全区域 25% 重叠余弦窗无缝拼接 + 连续物理坐标 FGN 相位一致集合推理
python -m strata_qpf.train_5090 --preset rtx5090_base --head fgn_crps --mode infer --checkpoint artifacts/rtx5090_run/strata_5090_rtx5090_base_fgn_crps.pt --data-dir data/processed_qpf_smoke
```

---

## Track 1（Issue #1）：P0 MODIS/AERONET AOD 基准

当前处于 P0 的 M0 审计和启动阶段，目标是建立一个可复现的 MODIS/AERONET AOD 基准。仓库已经固定数据契约、时间切分、基线模型、指标和实验记录格式，并补充了从零启动说明、代理工作协议和结果门控。

详细研究方向和验收规则记录在 GitHub Issue [#1](https://github.com/LZF1111/Chunqing-Dai-research/issues/1) 和 [`program.md`](program.md) 中。

### 快速开始（P0 AOD）

项目使用 Python 3.10 或更高版本。新用户先阅读 [`GETTING_STARTED.md`](GETTING_STARTED.md)，再用仓库内的合成样例验证完整流程。

```powershell
python -m pip install -e .
python scripts/generate_example_data.py
python prepare.py --input data/example_collocations.csv --dataset-kind synthetic
python train.py --model satellite --data-dir data/processed --artifact-dir artifacts/satellite
python evaluate.py --data-dir data/processed --artifact-dir artifacts/satellite --split validation
python run_experiment.py --model ridge --data-dir data/processed --experiment-id smoke-ridge --hypothesis "Verify the complete smoke-test execution path"
python gate.py --candidate artifacts/smoke-ridge/validation_metrics.json --experiment-id smoke-ridge --initialize --smoke-only
```

样例数据只用于检查程序入口和结果格式，不能作为科学结论。真实实验需要按照 [`data/README.md`](data/README.md) 生成 MODIS/AERONET 配准数据，并保存数据版本和文件哈希。

### P0 AOD 入口

- [`prepare.py`](prepare.py) 验证配准数据、执行确定性的时间或站点切分，并生成 manifest。
- [`train.py`](train.py) 训练均值、卫星原值、岭回归、随机森林和小型 MLP 基线。
- [`evaluate.py`](evaluate.py) 使用固定评估逻辑输出总体指标和 AOD 分层指标。
- [`run_experiment.py`](run_experiment.py) 在固定超时下运行一次实验，保存完整日志并追加 JSONL 记录。
- [`gate.py`](gate.py) 根据固定的指标门槛接受、拒绝或初始化一个实验基线。
- [`scripts/run_seed_sweep.py`](scripts/run_seed_sweep.py) 在多个 seed 上重复同一假设并生成汇总结果。
- [`program.md`](program.md) 定义研究目标、可修改范围、资源预算和接受规则。
- [`AGENT_PROMPT.md`](AGENT_PROMPT.md) 定义交给实验代理的启动提示词和每轮工作协议。
- [`AUDIT_REPORT.md`](AUDIT_REPORT.md) 保存最近一次仓库审计结论和待办项。
