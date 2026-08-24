import argparse
import numpy as np
import os
import random

# 导入 CIFAR10 模型与数据加载器
from model.CIFAR10model import (
    ResNet20, ResNet32, ResNet44, ResNet56, ResNet110, ResNet1202,
    PlainNet20, PlainNet32, PlainNet44, PlainNet56
)
from dataloader.CIFAR10dataloader import CIFAR10_get_dataloader

import torch

CIFAR10_root = "./data"

MODEL_DICT = {
    # ResNet 系列
    "ResNet20": ResNet20, 
    "ResNet32": ResNet32, 
    "ResNet44": ResNet44,
    "ResNet56": ResNet56, 
    "ResNet110": ResNet110, 
    "ResNet1202": ResNet1202,
    # PlainNet 系列
    "PlainNet20": PlainNet20, 
    "PlainNet32": PlainNet32, 
    "PlainNet44": PlainNet44,
    "PlainNet56": PlainNet56
}

def create_model(model_name):
    if model_name not in MODEL_DICT:
        raise ValueError(f"Unknown model: {model_name}. Available models: {list(MODEL_DICT.keys())}")
    return MODEL_DICT[model_name]()

def validate(val_loader, model, device, target_classes=None, bias_value=0.0):
    model.eval()
    correct_top1 = 0
    total_samples = 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            output = model(imgs)

            # 给指定的所有类别的 Logits 加上同一个偏置
            if target_classes and bias_value != 0.0:
                output[:, target_classes] += bias_value

            # 计算 Top-1 匹配数
            _, pred = torch.max(output, dim=1)
            correct_top1 += (pred == labels).sum().item()
            total_samples += labels.size(0)

    acc_top1 = correct_top1 / total_samples
    error_top1 = 1.0 - acc_top1
    return acc_top1, error_top1

def load_checkpoint(path, model, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")

    # 加载权重
    checkpoint = torch.load(path, map_location=device)
    print(checkpoint['args'])

    model.load_state_dict(checkpoint["model_state_dict"])
    epoch = checkpoint.get("epoch", "未知")
    iteration = checkpoint.get("iteration", "未知")
    print(f"成功加载 Checkpoint, (训练记录于: Epoch {epoch}, Iter {iteration})")


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

def main(args):
    seed_everything(seed=args.seed)
    device = 'cuda' if torch.cuda.is_available() else "cpu"

    model_name = args.model
    model = create_model(model_name)
    model.to(device)

    # 获取测试集数据加载器
    _, _, test_loader = CIFAR10_get_dataloader(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # 加载指定的模型权重
    load_checkpoint(args.model_path, model, device)
    print(f"已加载权重路径: {args.model_path}")

    #开始测试
    print('=' * 60)
    print(f'Start evaluating [{model_name}] on CIFAR-10 Test Set...')
    if args.target_classes:
        print(f'Applying Bias: {args.bias_value:+g} to Classes {args.target_classes}')
    
    # 传入多类列表 target_classes
    acc_top1, error_top1 = validate(test_loader, model, device, target_classes=args.target_classes, bias_value=args.bias_value)
    
    print('=' * 60)
    print(f'Model          : {model_name}')
    if args.target_classes:
        print(f'Target Classes : {args.target_classes} (Bias: {args.bias_value:+g})')
    print(f'Test Accuracy (Top-1) : {acc_top1 * 100:.2f}%')
    print(f'Test Error    (Top-1) : {error_top1 * 100:.2f}%')
    print('=' * 60)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CIFAR-10 Model Evaluation")
    
    # 模型设置
    parser.add_argument("--model_path", type=str, required=True, help="手动指定加载的 .pth 权重文件路径")
    parser.add_argument("--model", type=str, choices=list(MODEL_DICT.keys()), default="PlainNet20", help="显式指定模型架构")
    
    # target_classes 支持传入多个类别
    parser.add_argument("--target_classes", type=int, nargs='+', default=None, help="指定要加 bias 的类别列表 (例如: 0 1 2)")
    parser.add_argument("--bias_value", type=float, default=0.0, help="给指定类别 Logits 增加的偏置数值，支持负数 (例如: -2.5 或 3.0)")

    # 测试参数
    parser.add_argument("--seed", type=int, default=127)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=1)

    args = parser.parse_args()
    main(args)