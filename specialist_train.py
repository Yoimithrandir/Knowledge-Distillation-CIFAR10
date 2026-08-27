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


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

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


def compute_specialist_logits(logits, focus_classes, device):
    """
    将专才输出的10维Logits转换为(len(focus_classes) + 1)维Logits
    前 K 维为 focus_classes,第 K 维为 Dustbin 类
    """
    num_classes = logits.shape[1]
    focus_set = set(focus_classes)
    other_classes = [c for c in range(num_classes) if c not in focus_set]
    
    # 提取 focus 类的 logits
    focus_logits = logits[:, focus_classes]
    
    # 提取 other 类的 logits 并用 logsumexp 聚合为 Dustbin Logit
    other_logits = logits[:, other_classes]
    dustbin_logit = torch.logsumexp(other_logits, dim=1, keepdim=True)
    # 论文中的先验修正
    p_sample=0.5
    p_real=len(focus_classes)/num_classes
    prior_correction = torch.log(torch.tensor(p_sample / p_real, device=logits.device))
    # 加上偏移量
    dustbin_logit = dustbin_logit + prior_correction

    # 拼接为新 Logits
    specialist_logits = torch.cat([focus_logits, dustbin_logit], dim=1)
    return specialist_logits

def map_targets_to_specialist(targets, focus_classes, device):
    """
    将0-9原始标签映射为专才空间的标签:
    focus_classes 中的类别按顺序映射为 0, 1, ..., K-1
    其余类别统一映射为 K (Dustbin 类)
    """
    dustbin_label = len(focus_classes)
    mapped_targets = torch.full_like(targets, fill_value=dustbin_label, device=device)
    
    for new_idx, orig_class in enumerate(focus_classes):
        mapped_targets[targets == orig_class] = new_idx
        
    return mapped_targets


# =========================================================================
# 专才验证过程 
# =========================================================================

def validate(val_loader, model, focus_classes, device, args):
    model.eval()
    acc = 0
    total_loss = 0
    dataset_size = len(val_loader.dataset)
    
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            mapped_targets = map_targets_to_specialist(labels, focus_classes, device)
            
            if args.amp:
                with autocast("cuda"):
                    outputs_10d = model(imgs)
                    spec_outputs = compute_specialist_logits(outputs_10d, focus_classes, device)
                    loss = F.cross_entropy(spec_outputs, mapped_targets)
            else:
                outputs_10d = model(imgs)
                spec_outputs = compute_specialist_logits(outputs_10d, focus_classes, device)
                loss = F.cross_entropy(spec_outputs, mapped_targets)

            total_loss += loss.item() * imgs.shape[0]

            # 在专才 K+1 维空间中判断准确率
            _, pred = torch.max(spec_outputs, dim=1)
            acc += (pred == mapped_targets).sum().item()

    acc /= dataset_size
    total_loss /= dataset_size
    return acc, total_loss


# =========================================================================
# 专才主训练流程
# =========================================================================

def train(args):
    seed_everything(seed=args.seed)
    device = 'cuda' if torch.cuda.is_available() else "cpu"
    
    if args.focus_classes is None or len(args.focus_classes) == 0:
        raise ValueError("Specialist training requires --focus_classes! e.g., --focus_classes 0 1 8 9")
        
    focus_classes = args.focus_classes
    print(f"--> Initializing Specialist for Focus Classes: {focus_classes}")

    # 加载并初始化学生模型 (继承通才权重)
    model = create_model(args.model)
    print(f"--> Initializing Specialist weights from Generalist: {args.generalist_path}")
    gen_ckpt = torch.load(args.generalist_path, map_location=device)
    model.load_state_dict(gen_ckpt["model_state_dict"])
    model.to(device)


    # 准备专才 1:1 采样的 DataLoaders
    train_loader, val_loader, _ = CIFAR10_get_dataloader(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        focus_classes=focus_classes
    )
    
    optimizer = torch.optim.SGD(
        get_parameter_groups(model, args.weight_decay),
        lr=args.lr,
        momentum=args.momentum
    )


    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[15, 22],
        gamma=0.1
    )
    criterion=nn.CrossEntropyLoss()
    scaler = GradScaler("cuda") if args.amp else None
    
    # 存储路径配置
    focus_str = "_".join(map(str, focus_classes))
    exp_name = f"Specialist_{args.model}_focus_{focus_str}"
    save_dir = os.path.join("checkpoints", "CIFAR10", exp_name)
    log_dir = os.path.join('runs', "CIFAR10", exp_name)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    start_epoch = 0
    iteration = 0
    best_acc = 0.0

    if args.continue_train:
        checkpoint_path = os.path.join(save_dir, f'epoch_{args.which_epoch}.pth')
        if os.path.exists(checkpoint_path):
            start_epoch, iteration = load_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler)
            print(f"Resumed Specialist training from Epoch {start_epoch} (Iter {iteration})")
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    start_time = time.time()

    # 主训练循环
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
                    logits = model(imgs)
                    spec_logits = compute_specialist_logits(logits, focus_classes, device)
                    mapped_labels = map_targets_to_specialist(labels, focus_classes, device)
                    loss=criterion(spec_logits,mapped_labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(imgs)
                spec_logits = compute_specialist_logits(logits, focus_classes, device)
                mapped_labels = map_targets_to_specialist(labels, focus_classes, device)
                loss=criterion(spec_logits,mapped_labels)
                    
                loss.backward()
                optimizer.step()
            
            iteration += 1

            # 统计训练数据 (转换为专才 Logits 计算 Acc)
            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            
            with torch.no_grad():
                _, pred = torch.max(spec_logits, dim=1)
                running_corrects += (pred == mapped_labels).sum().item()
                
            total_samples += batch_size

        scheduler.step()
        
        epoch_train_loss = running_loss / total_samples
        epoch_train_acc = running_corrects / total_samples
        current_lr = optimizer.param_groups[0]["lr"]

        #按iteration写入writer
        writer.add_scalar("Specialist/train_loss", epoch_train_loss, iteration)
        writer.add_scalar("Specialist/train_acc", epoch_train_acc, iteration)
        writer.add_scalar("Specialist/lr", current_lr, iteration)

        print(f"Epoch:[{epoch}/{args.n_epochs}]  Iter:{iteration}  Train_Loss:{epoch_train_loss:.4f}  Train_Acc:{epoch_train_acc:.4f}  LR:{current_lr:.6f}")

        # 验证流程
        if epoch % args.val_epochs == 0:
            print('='*60)
            print(f'Start validating Specialist at Epoch {epoch} (Iter {iteration})...')
            
            val_acc, val_loss = validate(val_loader, model, focus_classes, device, args)
            
            writer.add_scalar('Specialist/val_loss', val_loss, iteration)
            writer.add_scalar('Specialist/val_acc', val_acc, iteration)

            print(f'Epoch:{epoch}  Iter:{iteration}  Val_Loss:{val_loss:.4f}  Val_Acc:{val_acc:.4f}')
            print("="*60)

            if val_acc > best_acc:
                best_acc = val_acc
                best_path = os.path.join(save_dir, 'best_model.pth')
                save_checkpoint(best_path, model, optimizer, scheduler, scaler, args, epoch, iteration)
                print(f'New best Specialist model saved with Acc: {best_acc:.4f}!')
            print()

        if epoch % args.save_epochs == 0:
            save_path = os.path.join(save_dir, f'epoch_{epoch}.pth')
            save_checkpoint(save_path, model, optimizer, scheduler, scaler, args, epoch, iteration)

    total_time = time.time() - start_time
    print("="*50)
    print(f"Specialist Model: {args.model}")
    print(f"Focus Classes: {focus_classes}")

    print(f"Total Epochs: {args.n_epochs} | Time Elapsed: {total_time:.3f}s")
    print("="*50)
    writer.close()



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Specialist Model Training")
    
    # 专才核心参数
    parser.add_argument("--model", type=str, choices=list(MODEL_DICT.keys()), default='ResNet56',
                        help='Specialist model architecture')
    parser.add_argument("--focus_classes", type=int, nargs='+', required=True,
                        help="classes that Specialist focuses on, e.g. --focus_classes 0 1 8 9")
    
    # 权重继承配置
    parser.add_argument("--generalist_path", type=str, required=True, 
                        help="path to generalist checkpoint for initialization")


    # 基础训练参数
    parser.add_argument("--seed", type=int, default=127)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--amp", action="store_true")

    # Epoch 与频率控制
    parser.add_argument("--n_epochs", type=int, default=30)
    parser.add_argument("--save_epochs", type=int, default=5)
    parser.add_argument("--val_epochs", type=int, default=1)
    
    # 断点恢复
    parser.add_argument("--continue_train", action="store_true")
    parser.add_argument("--which_epoch", type=int, default=None)

    # 优化器参数
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--momentum", type=float, default=0.9)

    args = parser.parse_args()
    train(args)