# Generalist-Specialist Ensemble 与集成蒸馏 (CIFAR-10)

本分支在 `main` 的基础上扩展了「通才 + 专才」（Generalist + Specialist）集成及其蒸馏流程：先用一个通才模型 + 多个专才模型组成集成，再用集成作为教师、将知识蒸馏到单个学生模型。

`main` 分支已有的普通训练、单教师蒸馏、测试集评估、训练曲线绘制等功能在本分支保持不变；本文档重点描述与 `main` 的差异部分，即 **专才训练、集成推理、集成蒸馏**。

## 与 main 分支的差异

| 内容 | main | generalist-specialist |
| --- | --- | --- |
| 数据加载 | `exclude_classes` 剔除类别 | 改为 `focus_classes`，专才训练时做 1:1 平衡采样 |
| 训练入口 | `CIFAR10_train.py` | 额外新增 `specialist_train.py` |
| 蒸馏教师 | 单个教师模型 | 支持由通才 + 专才组成的集成教师 |
| 推理 | `CIFAR10_Inference.py` | 额外新增 `Ensemble_Inference.py` |
| 类别划分 | 手动指定 | 新增 `utils/specialist_assigner.py`（K-Means 自动划分混淆类） |

新增 / 修改的文件：

- `specialist_train.py`：训练专才模型
- `distill_from_ensemble.py`：从集成教师蒸馏到学生模型
- `Ensemble_Inference.py`：集成推理与评估
- `utils/specialist_assigner.py`：用 K-Means 聚类查找混淆类，划分专才负责的类别
- `dataloader/CIFAR10dataloader.py`：新增 `focus_classes` 参数与 1:1 采样逻辑
- `scripts/specialist_train.sh`、`scripts/distill_from_ensemble.sh`：命令示例

## 整体流程

```
1. 训练通才模型  (Generalist)         -> ResNet56, 用 CIFAR10_train.py
2. 划分专才类别  (Specialist 分配)    -> utils/specialist_assigner.py (K-Means)
3. 训练专才模型  (Specialists)        -> specialist_train.py
4. 集成推理评估  (Ensemble)           -> Ensemble_Inference.py
5. 集成蒸馏      (Ensemble KD)        -> distill_from_ensemble.py
```

## 核心概念

### 通才与专才

- **通才（Generalist）**：在全部 10 类上训练的标准模型（默认 ResNet56），负责整体分类，并在某些类别间存在混淆。
- **专才（Specialist）**：每个专才只专注于一组「易混淆」的类别（`focus_classes`）。当通才对某个样本的 Top-1 预测落入某个专才的关注类别时，该专才被「激活」，参与融合。

### 专才的 K+1 维输出空间

专才模型本身仍是 10 类输出，但在训练 / 融合时会转换为 `K+1` 维（`K = len(focus_classes)`）：

- 前 `K` 维：对应的 `focus_classes` 的 logits
- 第 `K+1` 维（Dustbin 类）：其余类别的 logits 用 `logsumexp` 聚合，并加先验修正

先验修正项为 `log(p_sample / p_real)`，其中 `p_sample = 0.5`（训练时 Dustbin 类被 1:1 采样到 50%），`p_real = K / 10`（关注类在真实数据中的占比）。实现见 `specialist_train.py` 的 `compute_specialist_logits`。

### 1:1 平衡采样

训练专才时，数据加载器把关注类样本与「其它类」样本按 1:1 比例采样（从其它类中随机抽取与关注类等量的样本），避免类别不均衡。实现见 `dataloader/CIFAR10dataloader.py` 的 `SpecialistDatasetWrapper`。

### 集成融合（单个 Active Specialist 的解析解）

当只有一个专才被激活时，融合概率有解析解（见 `Ensemble_Inference.py` 的 `compute_ensemble_single_specialist_exact`）。设通才 Softmax 概率为 `p_g`（10 维），激活的专才输出为 `p_m`（`K+1` 维，前 `K` 维为关注类、最后一维为 Dustbin），融合概率 `q` 为：

- 关注类 `i ∈ F`：`q_i = 0.5 * (p_g[i] + p_m[i])`
- 非关注类 `j ∉ F`：`q_j = gamma * p_g[j]`，其中
  `gamma = 0.5 * (1 + p_m[dustbin] / sum_{j∉F} p_g[j])`

`p_m[dustbin]` 为专才 Dustbin 类概率，分母为通才在所有非关注类上的概率和。

## 使用方法

### 1. 训练通才模型

与 `main` 分支一致，例如训练 ResNet56：

```bash
python CIFAR10_train.py --model ResNet56 --warm_up --weight_decay 0.0003 --amp
```

### 2. 划分专才类别（K-Means）

`utils/specialist_assigner.py` 先让通才模型在测试集上推理，计算各类别预测概率的协方差矩阵，再对协方差矩阵做 K-Means 聚类，把 10 个类别划分为若干组混淆类。专才数量由 `__main__` 中的 `num_specialists` 指定（当前为 4）：

```bash
python utils/specialist_assigner.py
```

注意：通才权重路径写在脚本的 `__main__` 块中，运行前需确认其指向正确的 checkpoint。

### 3. 训练专才模型

```bash
python specialist_train.py \
    --model ResNet56 \
    --focus_classes 3 5 \
    --generalist_path checkpoints/CIFAR10/ResNet56/epoch_180.pth \
    --amp
```

- 专才权重从通才 checkpoint 初始化（`--generalist_path`），再在关注类上微调。
- `--focus_classes` 必填，例如 `0 1 8 9`。

### 4. 集成推理评估

```bash
python Ensemble_Inference.py
```

脚本内部会加载通才模型 + 所有专才模型，按上述解析解融合概率后计算测试集准确率。模型结构与权重路径硬编码在 `main()` 中，运行前需与实际 checkpoint 对应。

### 5. 集成蒸馏

把「通才 + 专才」集成作为教师，蒸馏到单个学生模型：

```bash
python distill_from_ensemble.py \
    --model ResNet20 \
    --distill \
    --generalist_model ResNet56 \
    --generalist_path checkpoints/CIFAR10/ResNet56/epoch_180.pth \
    --amp
```

教师侧每个 batch 先计算集成的融合概率 `q`，再转成 logits（`log(q + 1e-8)`）作为软目标，用与 `main` 一致的 Hinton 蒸馏损失训练学生：

```
loss = alpha * T^2 * KL(log_softmax(student/T) || softmax(teacher/T)) + (1 - alpha) * CE
```

专才模型列表硬编码在 `distill_from_ensemble.py` 顶部的 `SPECIALISTS_CONFIG` 中，需与 `Ensemble_Inference.py` 及实际权重保持同步。

## 参数说明

### 专才训练（`specialist_train.py`）

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model` | `ResNet56` | 专才模型结构 |
| `--focus_classes` | 必填 | 专才关注的类别列表，如 `0 1 8 9` |
| `--generalist_path` | 必填 | 通才权重路径（用于初始化专才） |
| `--n_epochs` | `30` | 训练轮数 |
| `--lr` | `0.01` | 初始学习率 |
| `--save_epochs` | `5` | 保存断点的频率（轮） |
| `--val_epochs` | `1` | 验证频率（轮） |
| `--weight_decay` | `0.0001` | 权重衰减 |
| `--momentum` | `0.9` | 动量 |
| `--amp` | - | 启用混合精度训练 |
| `--continue_train` / `--which_epoch` | - | 断点续训 |

专才训练使用 `MultiStepLR`，里程碑为 `[15, 22]`。

### 集成蒸馏（`distill_from_ensemble.py`）

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model` | `PlainNet20` | 学生模型结构 |
| `--distill` | - | 启用集成蒸馏 |
| `--generalist_model` | `ResNet56` | 通才教师模型结构 |
| `--generalist_path` | `checkpoints/CIFAR10/ResNet56/best_model.pth` | 通才教师权重路径 |
| `-T` / `--temperature` | `4.0` | 蒸馏温度 |
| `--alpha` | `0.7` | 软标签损失权重 |
| `--n_epochs` | `182` | 训练轮数 |
| `--lr` | `0.1` | 初始学习率 |
| `--weight_decay` | `0.0001` | 权重衰减 |
| `--momentum` | `0.9` | 动量 |
| `--warm_up` | - | 对深度网络启用学习率 warm-up |
| `--amp` | - | 启用混合精度训练 |

其余训练超参数（`seed`、`batch_size`、`save_epochs`、`val_epochs` 等）与 `main` 分支的 `CIFAR10_train.py` 一致。

## 目录结构（新增部分）

```
.
├── specialist_train.py           # 专才训练入口
├── distill_from_ensemble.py      # 集成蒸馏入口
├── Ensemble_Inference.py         # 集成推理与评估
├── utils/
│   └── specialist_assigner.py    # K-Means 划分混淆类
├── dataloader/
│   └── CIFAR10dataloader.py      # focus_classes 与 1:1 采样
└── scripts/
    ├── specialist_train.sh
    └── distill_from_ensemble.sh
```

## 注意事项

- **专才配置硬编码**：`distill_from_ensemble.py` 的 `SPECIALISTS_CONFIG` 与 `Ensemble_Inference.py` 的 `specialists_info` 中，专才模型结构与权重路径均为硬编码，且需要与训练得到的 checkpoint 一一对应，修改专才后必须同步更新这两处。
- `main` 分支中的 `--exclude_classes` 在本分支的 `CIFAR10_train.py` 中仍存在（通才训练用），但 dataloader 的新增采样逻辑只对 `focus_classes` 生效。
