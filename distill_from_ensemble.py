import argparse
import numpy as np
import time
import os
import random

from model.CIFAR10model import (
    ResNet20, ResNet32, ResNet44, ResNet56, ResNet110, ResNet1202,
    PlainNet20, PlainNet32, PlainNet44, PlainNet56
)
from dataloader.CIFAR10dataloader import CIFAR10_get_dataloader

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler

from Ensemble_Inference import compute_ensemble_single_specialist_exact
from specialist_train import compute_specialist_logits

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

# 专才配置字典
SPECIALISTS_CONFIG  = [
    {
        "model": ResNet56(),  
        "focus_classes": [0, 1, 8, 9],
        "weights_path": "checkpoints/CIFAR10/Specialist_ResNet56_focus_0_1_8_9/epoch_30.pth"
    },
    {
        "model": ResNet56(),
        "focus_classes": [2, 6],
        "weights_path": "checkpoints/CIFAR10/Specialist_ResNet56_focus_2_6/epoch_30.pth"
    },
            {
        "model": ResNet56(),  
        "focus_classes": [3,5],
        "weights_path": "checkpoints/CIFAR10/Specialist_ResNet56_focus_3_5/epoch_30.pth"
    },
    {
        "model": ResNet56(),
        "focus_classes": [4,7],
        "weights_path": "checkpoints/CIFAR10/Specialist_ResNet56_focus_4_7/epoch_30.pth"
    }
]

def create_model(model_name):
    if model_name not in MODEL_DICT:
        raise ValueError(f"Unknown model: {model_name}. Available models: {list(MODEL_DICT.keys())}")
    model_fn = MODEL_DICT[model_name]
    return model_fn()

def get_parameter_groups(model, weight_decay):
    decay = []
    no_decay = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
            
    return [
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0}
    ]

def deep_Network_scheduler(optimizer, warmup_epochs=1, milestones=[80, 120]):
    def lr_lambda(current_epoch):
        if current_epoch <= warmup_epochs:
            return 0.1
        if current_epoch < milestones[0]:
            return 1.0
        elif current_epoch < milestones[1]:
            return 0.1
        else:
            return 0.01

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

def get_ensemble_teacher_logits(imgs, generalist_model, specialists_info, device, num_classes=10):
    """
    输入图像 Batch,利用通才和专才集群并行计算出 Ensemble 融合概率，
    并将其转换回 Logits 表达供蒸馏使用。
    """
    with torch.no_grad():
        logits_g = generalist_model(imgs)
        top_1_preds = torch.argmax(logits_g, dim=-1)
        
        # 默认使用通才 Softmax 概率
        q_batch = F.softmax(logits_g, dim=-1)
        
        # 按专才并行替换被激活样本的概率
        for spec in specialists_info:
            focus_classes = spec["focus_classes"]
            focus_tensor = torch.tensor(focus_classes, device=device)
            mask = torch.isin(top_1_preds, focus_tensor)
            
            if not mask.any():
                continue
            
            sub_imgs = imgs[mask]
            sub_logits_g = logits_g[mask]
            
            spec_out = spec["model"](sub_imgs)
            spec_logits = compute_specialist_logits(spec_out, focus_classes, device=device)
            
            q_sub = compute_ensemble_single_specialist_exact(
                logits_g=sub_logits_g,
                focus_classes=focus_classes,
                spec_logits=spec_logits,
                num_classes=num_classes
            )
            q_batch[mask] = q_sub
        
        # 将集成概率概率 q 转成逻辑值 Logits: teacher_logits = log(q + eps)
        teacher_logits = torch.log(q_batch + 1e-8)
        
    return teacher_logits

def distillation_loss(student_logits, teacher_logits, labels, T, alpha):
    """Hinton 蒸馏损失函数"""
    soft_targets = F.softmax(teacher_logits / T, dim=1)
    soft_prob = F.log_softmax(student_logits / T, dim=1)
    
    kl_loss = F.kl_div(soft_prob, soft_targets, reduction='batchmean') * (T ** 2)
    ce_loss = F.cross_entropy(student_logits, labels)
    
    return alpha * kl_loss + (1.0 - alpha) * ce_loss

def validate(val_loader, criterion, model, device, args):
    model.eval()
    acc = 0
    total_loss = 0
    dataset_size = len(val_loader.dataset)
    
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            if args.amp:
                with autocast("cuda"):
                    output = model(imgs)
                    loss = criterion(output, labels)
            else:
                output = model(imgs)
                loss = criterion(output, labels)

            total_loss += loss.item() * imgs.shape[0]
            _, pred = torch.max(output, dim=1)
            acc += (pred == labels).sum().item()

    acc /= dataset_size
    total_loss /= dataset_size
    return acc, total_loss

def save_checkpoint(path, model, optimizer, scheduler, scaler, args, epoch, iteration):
    checkpoint = {
        "epoch": epoch,
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "args": vars(args)
    }
    torch.save(checkpoint, path)

def load_checkpoint(path, model, optimizer, scheduler, scaler):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    
    start_epoch = checkpoint.get("epoch", 0)
    iteration = checkpoint.get("iteration", 0)
    return start_epoch, iteration

def init_weights(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

def train(args):
    seed_everything(seed=args.seed)
    device = 'cuda' if torch.cuda.is_available() else "cpu"
    
    # 初始化学生模型 (Student Model)
    model = create_model(args.model)
    model.apply(init_weights)
    model.to(device)
    
    # 如果开启蒸馏，加载 Ensemble 教师模型架构 (包含 1 个通才 + M 个专才)
    generalist_model = None
    specialists_info = []
    
    if args.distill:
        if args.generalist_model is None or args.generalist_path is None:
            raise ValueError("Ensemble distillation requires --generalist_model and --generalist_path!")
        
        print(f"--> Loading Generalist Teacher: {args.generalist_model} from {args.generalist_path}")
        generalist_model = create_model(args.generalist_model)
        gen_ckpt = torch.load(args.generalist_path, map_location=device)
        generalist_model.load_state_dict(gen_ckpt["model_state_dict"] if "model_state_dict" in gen_ckpt else gen_ckpt)
        generalist_model.to(device)
        generalist_model.eval()
        
        # 加载所有专才模型
        print("--> Loading Specialist Teachers...")
        for spec_cfg in SPECIALISTS_CONFIG:

            spec_model = spec_cfg["model"].to(device)
            spec_ckpt = torch.load(spec_cfg["weights_path"], map_location=device)
            state_dict = spec_ckpt["model_state_dict"] if isinstance(spec_ckpt, dict) and "model_state_dict" in spec_ckpt else spec_ckpt
            spec_model.load_state_dict(state_dict)
            

            spec_model.eval()

            # 存入 list 供蒸馏计算使用
            specialists_info.append({
                "focus_classes": spec_cfg["focus_classes"],
                "model": spec_model
            })

    # 准备数据
    train_loader, val_loader, _ = CIFAR10_get_dataloader(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        get_parameter_groups(model, args.weight_decay),
        lr=args.lr,
        momentum=args.momentum
    )

    if args.warm_up:
        scheduler = deep_Network_scheduler(optimizer, warmup_epochs=1, milestones=[82, 123])
    else:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[80, 120],
            gamma=0.1
        )

    scaler = GradScaler("cuda") if args.amp else None
    
    # 日志与 Checkpoint 存储配置
    exp_name = f"{args.model}_distill_from_Ensemble_{args.generalist_model}" if args.distill else args.model
    save_dir = os.path.join("checkpoints", "CIFAR10", exp_name)
    os.makedirs(save_dir, exist_ok=True)
    log_dir = os.path.join('runs', "CIFAR10", exp_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    start_epoch = 0
    iteration = 0
    best_acc = 0.0

    if args.continue_train:
        checkpoint_path = os.path.join(save_dir, f'epoch_{args.which_epoch}.pth')
        if os.path.exists(checkpoint_path):
            start_epoch, iteration = load_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler)
            print(f"Resumed training from Epoch {start_epoch} (Iter {iteration})")
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    start_time = time.time()

    """
    主训练循环
    """
    for epoch in range(start_epoch + 1, args.n_epochs + 1):
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            if args.amp:
                with autocast('cuda'):
                    student_logits = model(imgs)
                    if args.distill:
                        # 从 Ensemble 计算出融合 Logits 作为 Teacher
                        teacher_logits = get_ensemble_teacher_logits(
                            imgs, generalist_model, specialists_info, device
                        )
                        loss = distillation_loss(student_logits, teacher_logits, labels, args.temperature, args.alpha)
                    else:
                        loss = criterion(student_logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                student_logits = model(imgs)
                if args.distill:
                    teacher_logits = get_ensemble_teacher_logits(
                        imgs, generalist_model, specialists_info, device
                    )
                    loss = distillation_loss(student_logits, teacher_logits, labels, args.temperature, args.alpha)
                else:
                    loss = criterion(student_logits, labels)

                loss.backward()
                optimizer.step()
            
            iteration += 1

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            _, pred = torch.max(student_logits, dim=1)
            running_corrects += (pred == labels).sum().item()
            total_samples += batch_size

        scheduler.step()
        
        epoch_train_loss = running_loss / total_samples
        epoch_train_acc = running_corrects / total_samples
        current_lr = optimizer.param_groups[0]["lr"]

        writer.add_scalar(f"{args.model}/train_loss", epoch_train_loss, iteration)
        writer.add_scalar(f"{args.model}/train_acc", epoch_train_acc, iteration)
        writer.add_scalar(f"{args.model}/train_error", 1 - epoch_train_acc, iteration)
        writer.add_scalar(f"{args.model}/lr", current_lr, iteration)

        print(f"Epoch:[{epoch}/{args.n_epochs}]  Iter:{iteration}  Train_Loss:{epoch_train_loss:.4f}  Train_Acc:{epoch_train_acc:.4f}  LR:{current_lr:.6f}")

        # 验证学生模型性能
        if epoch % args.val_epochs == 0:
            print('=' * 60)
            print(f'Start validating Student Model at Epoch {epoch} (Iter {iteration})...')
            val_acc, val_loss = validate(val_loader, criterion, model, device, args)
            
            writer.add_scalar(f'{args.model}/val_loss', val_loss, iteration)
            writer.add_scalar(f'{args.model}/val_acc', val_acc, iteration)
            writer.add_scalar(f'{args.model}/val_error', 1 - val_acc, iteration)

            print(f'Epoch:{epoch}  Iter:{iteration}  Val_Loss:{val_loss:.4f}  Val_Acc:{val_acc:.4f}')
            print("=" * 60)

            if val_acc > best_acc:
                best_acc = val_acc
                best_path = os.path.join(save_dir, 'best_model.pth')
                save_checkpoint(best_path, model, optimizer, scheduler, scaler, args, epoch, iteration)
                print(f'New best student model saved with Acc: {best_acc:.4f}!')
            print()

        if epoch % args.save_epochs == 0:
            save_path = os.path.join(save_dir, f'epoch_{epoch}.pth')
            save_checkpoint(save_path, model, optimizer, scheduler, scaler, args, epoch, iteration)
            print(f'Epoch {epoch} checkpoint saved to {save_path}!\n')

    total_time = time.time() - start_time
    print("=" * 50)
    print(f"Student Model: {args.model}")
    if args.distill:
        print(f"Distilled from Ensemble Teacher (Generalist: {args.generalist_model})")
    print(f"Best Student Accuracy: {best_acc:.4f}")
    print(f"Total Time Elapsed: {total_time:.3f}s")
    print("=" * 50)
    writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 学生模型选择
    parser.add_argument("--model", type=str, choices=list(MODEL_DICT.keys()), default='PlainNet20',
                        help='choose which student model to train')
    
    # 集成蒸馏相关参数
    parser.add_argument("--distill", action="store_true", help="enable ensemble knowledge distillation")
    parser.add_argument("--generalist_model", type=str, choices=list(MODEL_DICT.keys()), default='ResNet56',
                        help="generalist teacher model architecture")
    parser.add_argument("--generalist_path", type=str, default="checkpoints/CIFAR10/ResNet56/best_model.pth",
                        help="path to generalist teacher checkpoint")
    
    parser.add_argument("-T", "--temperature", type=float, default=4.0, help="distillation temperature T")
    parser.add_argument("--alpha", type=float, default=0.7, help="weight for soft target KL loss")

    # 基础训练超参数
    parser.add_argument("--seed", type=int, default=127)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--amp", action="store_true", help='use AMP in training')
    parser.add_argument("--warm_up", action="store_true", help='use learning rate warm up')

    # Epoch 与频次控制
    parser.add_argument("--n_epochs", type=int, default=182)
    parser.add_argument("--save_epochs", type=int, default=10)
    parser.add_argument("--val_epochs", type=int, default=2)
    
    # 断点恢复
    parser.add_argument("--continue_train", action="store_true")
    parser.add_argument("--which_epoch", type=int, default=None)

    # 优化器
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--momentum", type=float, default=0.9)

    args = parser.parse_args()
    train(args)