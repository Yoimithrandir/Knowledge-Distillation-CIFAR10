# Knowledge Distilling on CIFAR-10

基于 PyTorch 的 CIFAR-10 知识蒸馏实验框架。复现 ResNet / PlainNet 在 CIFAR-10 上的训练流程，并实现 Hinton 知识蒸馏（Knowledge Distillation），支持类别剔除（用于 specialist 实验）、TensorBoard 可视化、断点续训与测试集评估。

## 功能特性

- 实现 ResNet 与 PlainNet 两种网络结构（深度 20 / 32 / 44 / 56 / 110 / 1202）
- 实现 Hinton 知识蒸馏损失：软标签 KL 散度 + 硬标签交叉熵
- 支持加载教师模型、冻结教师参数、训练学生模型
- 支持从训练 / 验证集中剔除指定类别（`--exclude_classes`），用于 specialist 等实验
- 混合精度训练（AMP）、学习率 warm-up、权重衰减分组、断点续训
- TensorBoard 记录训练 / 验证的 loss、acc、error、学习率
- 测试集评估，支持对指定类别 logits 施加偏置（用于组合多模型输出）

## 目录结构

```
.
├── CIFAR10_train.py             # 训练 / 蒸馏入口
├── CIFAR10_Inference.py         # 测试集评估入口
├── CIFAR10_draw_curve.py        # 从 TensorBoard 日志绘制训练曲线
├── model/
│   └── CIFAR10model.py          # ResNet / PlainNet 模型定义
├── dataloader/
│   └── CIFAR10dataloader.py     # 数据加载与增强、类别剔除
├── scripts/                     # 训练 / 推理命令示例（部分为旧版占位，见注意事项）
├── checkpoints/                 # 模型权重（best / epoch 断点）
├── runs/                        # TensorBoard 日志
├── logs/                        # 训练过程的终端输出日志
└── data/                        # CIFAR-10 数据集
```

## 环境依赖

- Python 3.10+
- PyTorch（支持 CUDA 时可用 AMP）
- torchvision
- numpy
- tensorboard
- matplotlib（仅 `CIFAR10_draw_curve.py` 使用）

## 快速开始

### 1. 普通训练

训练一个 ResNet20：

```bash
python CIFAR10_train.py --model ResNet20 --amp
```

训练一个较深的 ResNet56（使用学习率 warm-up 与更大的权重衰减）：

```bash
python CIFAR10_train.py --model ResNet56 --warm_up --weight_decay 0.0003 --amp
```

### 2. 知识蒸馏

先训练好教师模型（例如 ResNet56），得到 checkpoint，再蒸馏到学生模型 ResNet20：

```bash
python CIFAR10_train.py \
    --model ResNet20 \
    --distill \
    --teacher_model ResNet56 \
    --teacher_path checkpoints/CIFAR10/ResNet56/epoch_180.pth \
    --temperature 4.0 \
    --alpha 0.7 \
    --amp
```

教师模型在加载后会被冻结（`requires_grad = False`），只参与前向计算提供软标签。

### 3. 剔除类别训练（specialist 实验）

剔除类别 3 后训练，用于模拟「某个类别缺失」的场景：

```bash
python CIFAR10_train.py --model ResNet20 --distill \
    --teacher_model ResNet56 \
    --teacher_path checkpoints/CIFAR10/ResNet56/epoch_180.pth \
    --exclude_classes 3 --amp
```

被剔除的类别会同时从训练集和验证集移除，测试集保持完整 10 类。

### 4. 测试集评估

```bash
python CIFAR10_Inference.py \
    --model ResNet20 \
    --model_path checkpoints/CIFAR10/ResNet20/best_model.pth
```

对指定类别 logits 加偏置（可用于组合多模型输出）：

```bash
python CIFAR10_Inference.py \
    --model ResNet20 \
    --model_path checkpoints/CIFAR10/ResNet20/best_model.pth \
    --target_classes 3 \
    --bias_value 2.0
```

### 5. 绘制训练曲线

先修改 `CIFAR10_draw_curve.py` 顶部的 `MODELS`、`PLOT_TYPE`（`error` 或 `loss`）、`X_UNIT` 等配置，再运行：

```bash
python CIFAR10_draw_curve.py
```

### 6. 查看 TensorBoard

```bash
tensorboard --logdir runs/CIFAR10
```

## 模型说明

网络结构参考 He 等人的《Deep Residual Learning for Image Recognition》中 CIFAR-10 版本：首层为 `3x3` 卷积（16 通道），随后三个 stage（通道数 16 / 32 / 64），最后接 `8x8` 平均池化与全连接层输出 10 类。

- **ResNet**：每个 block 使用残差连接，下采样时采用 option A（zero-padding shortcut）
- **PlainNet**：结构与 ResNet 相同，但去掉残差连接，用于对照实验

可用模型名：`ResNet20` / `ResNet32` / `ResNet44` / `ResNet56` / `ResNet110` / `ResNet1202`，以及对应的 `PlainNet20` / `PlainNet32` / `PlainNet44` / `PlainNet56`。

运行 `python model/CIFAR10model.py` 可打印各模型的逐层输出维度与参数量。

## 知识蒸馏

蒸馏损失采用 Hinton 等人的经典公式，其中 `T` 为温度，`alpha` 为软标签损失权重：

```
loss = alpha * T^2 * KL(log_softmax(student_logits / T) || softmax(teacher_logits / T))
     + (1 - alpha) * CrossEntropy(student_logits, labels)
```

对应实现见 `CIFAR10_train.py` 中的 `distillation_loss`。

## 主要参数

### 训练（`CIFAR10_train.py`）

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model` | `PlainNet20` | 学生模型结构 |
| `--distill` | - | 是否开启知识蒸馏 |
| `--teacher_model` | `None` | 教师模型结构 |
| `--teacher_path` | `None` | 教师模型权重路径 |
| `-T` / `--temperature` | `4.0` | 蒸馏温度 |
| `--alpha` | `0.7` | 软标签损失权重 |
| `--exclude_classes` | `None` | 剔除的类别列表，如 `0 1` |
| `--seed` | `127` | 随机种子 |
| `--batch_size` | `128` | 批大小 |
| `--num_workers` | `1` | 数据加载线程数 |
| `--amp` | - | 启用混合精度训练 |
| `--warm_up` | - | 对深度网络启用学习率 warm-up |
| `--n_epochs` | `182` | 训练轮数 |
| `--save_epochs` | `10` | 保存断点的频率（轮） |
| `--val_epochs` | `2` | 验证频率（轮） |
| `--continue_train` | - | 从断点续训 |
| `--which_epoch` | `None` | 续训时加载的第几个 epoch 权重 |
| `--lr` | `0.1` | 初始学习率 |
| `--weight_decay` | `0.0001` | 权重衰减 |
| `--momentum` | `0.9` | 动量 |

### 推理（`CIFAR10_Inference.py`）

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model_path` | 必填 | 待加载的 `.pth` 权重路径 |
| `--model` | `PlainNet20` | 模型结构（需与权重匹配） |
| `--target_classes` | `None` | 要加偏置的类别列表 |
| `--bias_value` | `0.0` | 施加到指定类别 logits 的偏置 |

## 数据说明

- 训练集 50000 张，划分为 45000 张训练 + 5000 张验证
- 测试集 10000 张
- 训练增强：`RandomCrop(32, padding=4, reflect)` + `RandomHorizontalFlip`
- 归一化使用 CIFAR-10 的均值与标准差

## 实验结果（参考）

以下结果来自 `logs/` 中记录的训练日志，验证集为 5000 张，作为参考：

| 实验 | 验证准确率 |
| --- | --- |
| ResNet20 | 91.30% |
| ResNet56 | 94.32% |
| ResNet20 蒸馏自 ResNet56（T=4.0, alpha=0.7） | 93.12% |

## 注意事项

- `scripts/` 下的 shell 脚本为命令示例，部分参数与当前代码已不一致（例如旧版使用 `--deep_Network`，当前代码为 `--warm_up`；旧版使用 `--target_class`，当前为 `--target_classes`）。以本文档与 `--help` 输出为准。
- 蒸馏训练时必须同时提供 `--teacher_model` 与 `--teacher_path`，否则会报错。
- `checkpoints/`、`runs/` 中存在 `Specialist_*`、`Ensemble_*` 等历史实验产物，其对应源码（如 `utils/specialist_assigner.py`）当前未随仓库保留，仅作记录参考。
- 断点权重通过 `--continue_train` + `--which_epoch` 加载，权重文件命名形如 `epoch_<n>.pth`。
