# COOKBOOK（中文）

本文档面向这个 workspace 的当前快照，目标是：

1. 先快速读懂论文在做什么。
2. 再读懂代码各目录各自负责什么。
3. 最后给出“论文每个部分如何复现”的可执行流程。

---

## 1. 论文速读（先建立全局心智模型）

论文：**A Minimal Task Reveals Emergent Path Integration and Object-Location Binding in a Predictive Sequence Model**（arXiv:2602.03490）

### 1.1 任务设定（最小世界建模）

- 场景是 2D 连续空间中的 token 世界（字母标签）。
- 每个场景含 4-6 个 token，坐标范围约为 [-4, 4]。
- 模型每一步输入：
  - 当前 token 标签（26 维 one-hot）
  - 一条“眼跳位移”向量（2 维）
- 目标输出：下一步 token 标签（26 分类）。

### 1.2 模型与训练

- 核心模型是 3 层 GRU，hidden size 512。
- 训练目标是 next-token prediction（交叉熵）。
- 训练后冻结参数，在新场景中只靠序列内信息进行“上下文学习”（in-context learning）。

### 1.3 论文核心结论（和后文代码复现一一对应）

1. **Figure 1C**：模型在新场景中，随时间步推进准确率上升，约在 35 步后进入高位。
2. **Figure 2B**：可以从隐状态线性解码出标签和绝对位置，支持 path integration 解释。
3. **Figure 2C**：一致的 label-position tuple 解码优于“独立解码乘积基线”，支持绑定（binding）解释。
4. **Figure 3A/3B**：干预实验显示记忆既稳定又可塑：
   - 改标签时会先受旧绑定干扰，再逐渐覆盖。
   - 在 35 步或 100 步后新增 token，都能学会新绑定。
5. **Figure 4**：可学习 OOD 的 label-position 组合（例如训练中受限的 `k` 位置在测试中泛化）。

---

## 2. Workspace 结构解读（按功能分层）

### 2.1 入口文件

- `simple_gpn_interpretability/paper_plots.ipynb`
  - 用于复现实验图（主要是“加载现成结果并作图”）。
- `simple_gpn_interpretability/decoding_analysis/run_decoders.ipynb`
  - 用于重跑标签/位置/tuple 解码器。
- `simple_gpn_interpretability/setup/train_model.py`
  - 用于从零训练 GRU。

### 2.2 代码模块

- `simple_gpn_interpretability/setup/model.py`
  - 定义 `GP_model`，包含普通前向和手动 GRU 展开（可返回层隐状态与门控）。
- `simple_gpn_interpretability/setup/token_world.py`
  - 世界与序列生成核心：`TokenWorld`、`generate_world_seq`、`expand_sequence` 等。
- `simple_gpn_interpretability/setup/sequence_maker.py`
  - 构造特定干预数据（如改标签、五边形世界等）的脚本入口。
- `simple_gpn_interpretability/decoding_analysis/decoders.py`
  - SVM 解码器（label / tuple / position）。
- `simple_gpn_interpretability/decoding_analysis/decoder_helpers.py`
  - 提取隐状态、批量跑解码、存储结果、绘图。
- `simple_gpn_interpretability/Intervention_analysis/intervention_helpers.py`
  - 干预分析指标统计与作图。

### 2.3 论文资产（已给好）

- `simple_gpn_interpretability/paper_data/model/final_epoch_79.pth`
  - 预训练模型权重。
- `simple_gpn_interpretability/paper_data/sequences/*.pkl`
  - 各类测试序列（pentagon、change/add/always_k 等）。
- `simple_gpn_interpretability/paper_data/results/*.pkl`
  - 预先计算好的解码结果。

结论：你可以不训练模型，直接复现实验图。

---

## 3. 快速复现（优先推荐：直接复现论文图）

### 3.1 环境准备

在 `simple_gpn_interpretability` 目录执行：

```bash
conda env create -f environment.yml
conda activate interpretability-env
```

然后打开 notebook：

```bash
cd simple_gpn_interpretability
jupyter notebook
```

### 3.2 一键路线（最省事）

1. 打开并顺序运行 `paper_plots.ipynb`。
2. 若只想看论文主图，优先运行各个 markdown 标题后的代码单元（Scene Example / Accuracy / Decoding / Intervention）。
3. 图会保存到 `paper_data/graphs_dir`（部分单元使用 `graphs_dir`，见“已知坑点”）。

---

## 4. 论文各部分如何复现（逐项对应）

下面按照论文逻辑从 Figure 1 到 Figure 4 给“代码入口 + 操作步骤 + 输出”。

### 4.1 Figure 1：模型与 in-context 学习曲线

#### A/B（概念图和结构）

- 架构代码：`setup/model.py`。
- 数据世界构造：`setup/token_world.py`。

#### C（准确率随时间步变化）

- 主入口：`paper_plots.ipynb` 的 **Accuracy of the Model per sequence step** 小节。
- 使用数据：
  - `paper_data/sequences/pentagon_worlds.pkl`
  - `paper_data/model/final_epoch_79.pth`
- 关键调用：`accuracy_token`、`average_metrics`、`plot_distribution`。

输出：`Accuracy per timestep` 曲线（95% CI）。

---

### 4.2 Figure 2A：五边形世界可视化

- 主入口：`paper_plots.ipynb` 的 **Scene Example** 小节。
- 关键调用：`assign_token_colors` + `plot_token_world`。

如果你要重新生成五边形序列：

- 入口脚本：`setup/sequence_maker.py`
- 关键函数：`pentagon_shape(...)`、`expand_sequence(...)`、`save_list(...)`
- 输出文件：`paper_data/sequences/pentagon_worlds.pkl`

---

### 4.3 Figure 2B：标签/位置解码（label & position decoding）

有两种方式。

#### 方式 A：直接用预计算结果作图（最快）

- 在 `paper_plots.ipynb` 的 **Label & Position Decoding** 小节运行。
- 加载：
  - `paper_data/results/position_decoder.pkl`
  - `paper_data/results/label_decoder.pkl`
- 作图函数：`plot_decoder(...)`（`decoding_analysis/decoder_helpers.py`）。

#### 方式 B：自己重跑解码器

- 打开 `decoding_analysis/run_decoders.ipynb`。
- 主要流程：
  1. 加载 `pentagon_worlds.pkl` 和预训练模型。
  2. `collect_hidden_states(...)` 提取各层隐状态。
  3. `run_label_decoder(...)` 跑 label 解码。
  4. `run_tuple_decoder(..., mode="position")` 跑 position 解码。

默认输出会写到 `decoding_analysis/results/`（带时间戳文件名）。

---

### 4.4 Figure 2C：tuple 绑定效应（与基线对比）

#### 直接复现（建议）

- 在 `paper_plots.ipynb` 的 **Tuple Decoding** 小节运行。
- 读取：
  - `paper_data/results/tuple_decoder.pkl`
  - `paper_data/results/combined_label_position_decoder.pkl`
- 关键函数：
  - `load_metric_files(...)`
  - `merge_results(...)`
  - `finalize_metrics(...)`
  - `plot_pos_label_panels(...)`

解释：`combined_label_position_decoder.pkl` 扮演“独立分量乘积基线”相关数据来源。

---

### 4.5 Figure 3A：Token Change（改标签）

- 主入口：`paper_plots.ipynb` 的 **Token Change** 与 **Token Change Origin**。
- 使用序列：`paper_data/sequences/change_at_35.pkl`。

关键分析：

1. `compute_binned_accuracy(...)`
   - 比较“改变位置”和“未改变位置”的准确率轨迹。
2. `analyze_changed_errors(...)` + `plot_changed_errors_bar(...)`
   - 分解错误来源（旧标签干扰 vs 其他错误），对应论文中“重学习早期/后期窗口”。

---

### 4.6 Figure 3B：Token Addition（新增 token）

- 主入口：`paper_plots.ipynb` 的 **Token Addition Error**。
- 使用序列：
  - `paper_data/sequences/add_at_35.pkl`
  - `paper_data/sequences/add_at_100.pkl`
- 核心：`compute_binned_accuracy(..., property_fn1=lambda t: t.hidden)`。

这部分对应“在较早或较晚时间步加入新 token，都能在上下文中学会新绑定”。

---

### 4.7 Figure 4：Tuple Generalization（OOD 组合泛化）

- 主入口：`paper_plots.ipynb` 的 **Tuple Generalization**。
- 使用序列：`paper_data/sequences/always_k.pkl`。
- 分组定义：
  - `property_fn1=lambda t: t.label == "k"`
  - `property_fn2=lambda t: t.coordinates == (1,1)`

对应论文结论：模型可将已知 token 和已知位置进行新的（训练外）组合绑定。

---

## 5. 从零重跑全流程（不依赖 paper_data 的进阶路线）

如果你不是“重画论文图”，而是想完整重建 pipeline：

1. 先用 `setup/token_world.py` + `setup/sequence_maker.py` 生成训练/测试序列。
2. 用 `setup/train_model.py` 训练模型并保存 checkpoint。
3. 用 `decoding_analysis/run_decoders.ipynb` 重跑解码器。
4. 用 `paper_plots.ipynb`（或自定义脚本）统一作图。

建议顺序：

1. 先跑“快速复现”确认图能出。
2. 再替换为你自己生成的数据。
3. 最后再重训练模型做全链路复现。

---

## 6. 当前仓库快照中的已知坑点（复现前先看）

以下是基于当前代码可见的风险点；若你本地有额外私有文件或已安装依赖，可能已被绕过。

1. `accuracy_analysis` 模块在仓库中未找到，但 `paper_plots.ipynb` 和 `Intervention_analysis/intervention_helpers.py` 都在导入它。
2. `setup/train_model.py` 中调用了 `set_seed(seed)`，但顶部未导入 `set_seed`。
3. `setup/data_processing.py` 里 `SeqMapDataset.__getitem__` 调用 `process_data(input_sequences, self.seq_config["model_type"])`，与 `process_data` 当前签名（只收一个参数）不一致。
4. `decoding_analysis/decoder_helpers.py` 把 `Parallel, delayed` 从 `sklearn.calibration` 导入，常见用法应来自 `joblib`。
5. `decoding_analysis/tuple_helpers.py` 中 `setup_tuple` 使用了 `math/product/LETTERS`，但文件内未见对应导入或定义。
6. `paper_plots.ipynb` 的 Label 解码绘图段里使用变量 `p`，该单元内未定义，可能导致运行时报错。
7. `run_decoders.ipynb` 默认结果输出目录是 `decoding_analysis/results`，但 `paper_plots.ipynb` 默认读取 `paper_data/results`；路径不统一时会“算完但画图读不到”。

如果你的目标是“先稳定复现论文结果”，建议先使用 `paper_data/` 的现成模型和结果文件。

---

## 7. 建议你实际操作时的三层策略

### Level 1（最快）：只复现图

- 用 `paper_data/` + `paper_plots.ipynb`。

### Level 2（中等）：重跑解码但不重训练

- 用现成模型 `final_epoch_79.pth` + `run_decoders.ipynb`。

### Level 3（最完整）：全链路重建

- 自己生成序列 + 自己训练 + 自己解码 + 自己作图。

---

## 8. 一句话总结

这个 workspace 已经包含论文复现所需的核心资产（模型、序列、解码结果、绘图 notebook）。
若以“复现论文图”为目标，优先跑 `paper_plots.ipynb`；若以“验证机制是否可重现”为目标，再逐步切到 `run_decoders.ipynb` 和 `train_model.py` 的全链路。
