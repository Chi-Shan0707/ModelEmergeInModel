# COOKBOOK（中文）

本手册已根据最新实现更新，面向两个目标：

1. 复现论文图（基于原始仓库与 paper_data）。
2. 运行一个可维护、可训练、可推理的最小版本（已落地到 simple_gpn_interpretability_code）。

---

## 1. 当前状态总览

你现在有两套路径：

- 路径 A（论文复现优先）：simple_gpn_interpretability
- 路径 B（工程可运行优先）：simple_gpn_interpretability_code

路径 B 已经完成最小闭环：

- 连续 2D 世界构造（坐标范围 [-4, 4]）
- 4-6 token 场景生成与 gaze 序列采样
- 最小 GRU 网络训练
- checkpoint 推理评估


---

## 2. 新实现目录（simple_gpn_interpretability_code）

### 2.1 核心入口

- run_minimal_train.py
  - 训练入口，支持 profile 与超参数覆写。
- run_inference.py
  - 推理入口，加载 checkpoint 评估 per-timestep accuracy。

### 2.2 包内模块

- minimal_gpn/world.py
  - TokenWorld、gaze 序列、批量 world 生成。
  - 包含 build_4x4_range_world（按 [-4,4] 连续范围构造）。
- minimal_gpn/model.py
  - MinimalGPN（SharedLinear + GRU + readout）。
- minimal_gpn/dataset.py
  - process_data + OnTheFlySeqDataset（在线采样训练样本）。
- minimal_gpn/train.py
  - 训练循环、checkpoint 保存、评估函数。
- minimal_gpn/config.py
  - quick-smoke / medium-gpu8g / paper-like-ref 配置。
- minimal_gpn/utils.py
  - seed、device、run_dir、json 保存。

### 2.3 依赖

- requirements.txt

---

## 3. 快速开始（推荐先跑这条）

如果你继续用 qwenenv，可直接执行：

```bash
cd simple_gpn_interpretability_code

# 快速冒烟训练
conda run -n qwenenv python run_minimal_train.py \
  --profile quick-smoke \
  --device cuda \
  --output-dir outputs \
  --run-name smoke_qwen

# 推理评估（不画图版本）
conda run -n qwenenv python run_inference.py \
  --checkpoint outputs/smoke_qwen/epoch_1.pth \
  --test-worlds 50
```

已验证本地可生成：

- outputs/smoke_qwen/epoch_0.pth
- outputs/smoke_qwen/epoch_1.pth
- outputs/smoke_qwen/run_config.json
- outputs/smoke_qwen/train_history.json
- outputs/smoke_qwen/eval_metrics.json

---

## 4. 8GB GPU 的中等训练配置

默认 profile 就是 medium-gpu8g：

```bash
cd simple_gpn_interpretability_code
conda run -n qwenenv python run_minimal_train.py \
  --profile medium-gpu8g \
  --device cuda \
  --output-dir outputs \
  --run-name medium8g

conda run -n qwenenv python run_inference.py \
  --checkpoint outputs/medium8g/epoch_19.pth \
  --test-worlds 500
```

查看可用 profile：

```bash
conda run -n qwenenv python run_minimal_train.py --list-profiles
```

---

## 5. 与论文/原仓库配置的差异

当前最小实现是“可跑通优先”，不是“全分析复现优先”。

保留：

- 最小任务设定（token + displacement -> next token）
- 连续世界采样与 on-the-fly 训练
- GRU 主干

刻意简化：

- 不包含 decoder SVM 与 intervention 分析
- 不包含 notebook 全图产线
- 默认 profile 低于论文强度，便于 8GB GPU 稳定运行

若要更接近原始设置，可用：

- profile: paper-like-ref

---

## 6. 论文图复现路径（原仓库保留）

如果你的目标是出论文图，而不是维护训练工程，走这条：

1. 进入 simple_gpn_interpretability。
2. 打开并运行 paper_plots.ipynb。
3. 需要重跑解码时，使用 decoding_analysis/run_decoders.ipynb。

这一路径依赖 paper_data 里的现成模型与结果，最省事。

---

## 7. 已知坑点（原仓库）与当前规避

原仓库里有一些不完整点，最小实现中已规避：

1. setup/data_processing.py 的 process_data 调用签名不一致。
2. setup/train_model.py 中 WandB/工具函数耦合导致直接运行不稳定。
3. analysis 相关模块在当前快照下存在依赖缺口。

当前 simple_gpn_interpretability_code 通过以下方式规避：

- 统一 process_data 单参数接口。
- 去除 WandB 强依赖。
- 训练与推理脚本独立可运行。
- run_inference.py 改为仅在 --save-plot 时才导入 matplotlib。

---

## 8. 推荐工作流

### Level 1（确认链路）

- 运行 quick-smoke（2 epoch），确认 checkpoint 和 eval_metrics 产出。

### Level 2（8GB GPU 实用训练）

- 运行 medium-gpu8g，观察 train_history 与 tail accuracy。

### Level 3（论文接近设置）

- 切到 paper-like-ref，再按需增加 epoch/批量。

### Level 4（完整论文机制分析）

- 回到 simple_gpn_interpretability 跑解码与干预分析 notebook。

---

## 9. 一句话总结

现在这个 workspace 已经同时具备：

- 一套“论文图复现”路径（simple_gpn_interpretability）
- 一套“工程可运行”路径（simple_gpn_interpretability_code）

如果你下一步是继续做模型开发与实验迭代，优先使用 simple_gpn_interpretability_code。
