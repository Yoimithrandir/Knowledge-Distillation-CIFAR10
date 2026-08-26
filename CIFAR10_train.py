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
    model_fn = MODEL_DICT[model_name]
    return model_fn()

def get_parameter_groups(model, weight_decay):
    decay = []
    no_decay = []
    
    for param in model.parameters():
        if not param.requires_grad:
            continue
        # 维度 >= 2 的参数是 Conv/FC 的权重，应用 weight decay
        if param.ndim >= 2:
            decay.append(param)
        # 维度 < 2 的参数（1D 的 Bias 和 BN 参数），不应用 weight decay
        else:
            no_decay.append(param)
            
    return [
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0}
    ]

# 对 DeepNetwork 采用warm up,使用不同的学习率调度器
def deep_Network_scheduler(optimizer, warmup_epochs=1, milestones=[80, 120]):
    def lr_lambda(current_epoch):
        # Epoch 从 1 开始计算
        if current_epoch <= warmup_epochs:
            return 0.1
        if current_epoch < milestones[0]:
            return 1.0        # 学习率为 lr * 1.0
        elif current_epoch < milestones[1]:
            return 0.1        # 学习率为 lr * 0.1
        else:
            return 0.01       # 学习率为 lr * 0.01

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

# Hinton 蒸馏损失函数
def distillation_loss(student_logits, teacher_logits, labels, T, alpha):

    soft_targets = F.softmax(teacher_logits / T, dim=1)
    soft_prob = F.log_softmax(student_logits / T, dim=1)
    # reduction='batchmean' 保证与数学上的 KL 散度一致
    kl_loss = F.kl_div(soft_prob, soft_targets, reduction='batchmean') * (T ** 2)
    
    # 硬标签损失 (Cross Entropy)
    ce_loss = F.cross_entropy(student_logits, labels)
    
    return alpha * kl_loss + (1.0 - alpha) * ce_loss

def validate(val_loader, criterion, model, device, args):
    model.eval()
    acc=0
    total_loss=0
    dataset_size=len(val_loader.dataset)
    
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            if args.amp:
                with autocast("cuda"):
                    output=model(imgs)
                    loss=criterion(output,labels)
            else:
                output=model(imgs)
                loss=criterion(output,labels)

            total_loss+=loss.item()*imgs.shape[0]

            #统计准确率
            _,pred=torch.max(output,dim=1)
            acc+=(pred==labels).sum().item()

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
    #选择模型
    seed_everything(seed=args.seed)
    device = 'cuda' if torch.cuda.is_available() else "cpu"
    
    #初始化学生模型
    model = create_model(args.model)
    model.apply(init_weights)
    model.to(device)
    
    #如果开启蒸馏，加载教师模型
    teacher_model = None
    if args.distill:
        if args.teacher_model is None or args.teacher_path is None:
            raise ValueError("Distillation is enabled, but --teacher_model or --teacher_path is missing!")
        
        print(f"--> Loading Teacher Model: {args.teacher_model} from {args.teacher_path}")
        teacher_model = create_model(args.teacher_model)
        
        # 加载教师模型权重
        teacher_ckpt = torch.load(args.teacher_path, map_location=device)
        if "model_state_dict" in teacher_ckpt:
            teacher_model.load_state_dict(teacher_ckpt["model_state_dict"])
        else:
            teacher_model.load_state_dict(teacher_ckpt)
            
        teacher_model.to(device)
        teacher_model.eval()
        
        # 冻结教师模型的所有参数梯度
        for param in teacher_model.parameters():
            param.requires_grad = False

    # 准备数据
    train_loader, val_loader, _ = CIFAR10_get_dataloader(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        exclude_classes=args.exclude_classes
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
            milestones=[80, 120],  # 对应原本的 32000 和 48000 iter
            gamma=0.1
        )

    scaler = GradScaler("cuda") if args.amp else None
    
    # 日志与 Checkpoint 存储配置
    exp_name = f"{args.model}_distill_from_{args.teacher_model}" if args.distill else args.model
    if args.exclude_classes:
        ex_str = "_".join(map(str, args.exclude_classes))
        exp_name += f"_ex_{ex_str}"

    save_dir = os.path.join("checkpoints", "CIFAR10", exp_name)
    os.makedirs(save_dir, exist_ok=True)
    log_dir = os.path.join('runs', "CIFAR10", exp_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    start_epoch = 0
    iteration = 0
    best_acc = 0.0

    # 加载断点权重
    if args.continue_train:
        checkpoint_path = os.path.join(save_dir, f'epoch_{args.which_epoch}.pth')
        if os.path.exists(checkpoint_path):
            start_epoch, iteration = load_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler)
            print(f"Resumed training from Epoch {start_epoch} (Iter {iteration})")
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    start_time = time.time()

    ###########################################################################
    # 主训练循环
    ###########################################################################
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
                        with torch.no_grad():
                            teacher_logits = teacher_model(imgs)
                        loss = distillation_loss(student_logits, teacher_logits, labels, args.temperature, args.alpha)
                    else:
                        loss = criterion(student_logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                student_logits = model(imgs)
                if args.distill:
                    with torch.no_grad():
                        teacher_logits = teacher_model(imgs)
                    loss = distillation_loss(student_logits, teacher_logits, labels, args.temperature, args.alpha)
                else:
                    loss = criterion(student_logits, labels)

                loss.backward()
                optimizer.step()
            
            iteration += 1

            # 统计整个 Epoch 的指标
            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            _, pred = torch.max(student_logits, dim=1)
            running_corrects += (pred == labels).sum().item()
            total_samples += batch_size

        #整轮Epoch完成，计算本Epoch的平均训练Loss和Acc
        scheduler.step()
        
        epoch_train_loss = running_loss / total_samples
        epoch_train_acc = running_corrects / total_samples
        current_lr = optimizer.param_groups[0]["lr"]

        # 写入TensorBoard，横轴统一使用累加的iteration
        writer.add_scalar(f"{args.model}/train_loss", epoch_train_loss, iteration)
        writer.add_scalar(f"{args.model}/train_acc", epoch_train_acc, iteration)
        writer.add_scalar(f"{args.model}/train_error", 1-epoch_train_acc, iteration)
        writer.add_scalar(f"{args.model}/lr", current_lr, iteration)

        print(f"Epoch:[{epoch}/{args.n_epochs}]  Iter:{iteration}  Train_Loss:{epoch_train_loss:.4f}  Train_Acc:{epoch_train_acc:.4f}  LR:{current_lr:.6f}")

        #验证
        if epoch % args.val_epochs == 0:
            print('='*60)
            print(f'Start validating at Epoch {epoch} (Iter {iteration})...')
            
            val_acc, val_loss = validate(val_loader, criterion, model, device, args)
            
            # 验证结果写入 TensorBoard
            writer.add_scalar(f'{args.model}/val_loss', val_loss, iteration)
            writer.add_scalar(f'{args.model}/val_acc', val_acc, iteration)
            writer.add_scalar(f'{args.model}/val_error', 1-val_acc, iteration)

            print(f'Epoch:{epoch}  Iter:{iteration}  Val_Loss:{val_loss:.4f}  Val_Acc:{val_acc:.4f}')
            print("="*60)

            # 保存 Best Model
            if val_acc > best_acc:
                best_acc = val_acc
                best_path = os.path.join(save_dir, 'best_model.pth')
                save_checkpoint(best_path, model, optimizer, scheduler, scaler, args, epoch, iteration)
                print(f'New best model saved with Acc: {best_acc:.4f}!')
            print()

        # 按照save_epochs频率保存常规权重
        if epoch % args.save_epochs == 0:
            save_path = os.path.join(save_dir, f'epoch_{epoch}.pth')
            save_checkpoint(save_path, model, optimizer, scheduler, scaler, args, epoch, iteration)
            print(f'Epoch {epoch} checkpoint saved to {save_path}!\n')


    """训练信息打印"""
    total_time=time.time()-start_time
    print("="*50)
    print(f"Model: {args.model}")
    if args.distill:
        print(f"Distillation from: {args.teacher_model} (T={args.temperature}, alpha={args.alpha})")
    if args.exclude_classes:
        print(f"Excluded Classes: {args.exclude_classes}")
    print(f"Total Epochs: {args.n_epochs}")
    print(f"Total Iters: {iteration}")
    print(f"Time Elapsed: {total_time:.3f}s")
    print(f"Throughput: {iteration * args.batch_size / total_time:.1f} img/s")
    print("="*50)
    writer.close()




if __name__=='__main__':
    parser=argparse.ArgumentParser()
    #模型选择
    parser.add_argument("--model",type=str,
                        choices=list(MODEL_DICT.keys()),
                        default='PlainNet20',
                        help='choose which model to train (Student)')
    
    # 蒸馏相关参数
    parser.add_argument("--distill", action="store_true", help="enable knowledge distillation")
    parser.add_argument("--teacher_model", type=str, choices=list(MODEL_DICT.keys()), default=None,
                        help="teacher model architecture")
    parser.add_argument("--teacher_path", type=str, default=None,
                        help="path to teacher checkpoint (.pth)")
    parser.add_argument("-T","--temperature", type=float, default=4.0, 
                        help="distillation temperature T")
    parser.add_argument("--alpha", type=float, default=0.7, 
                        help="weight for soft target (loss = alpha * KD + (1-alpha) * CE)")
    parser.add_argument("--exclude_classes", type=int, nargs='+', default=None,
                        help="classes to exclude from dataset, e.g. --exclude_classes 0 1")

    # 基础训练参数
    parser.add_argument("--seed", type=int, default=127)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--amp", action="store_true",help='use amp in training')
    parser.add_argument("--warm_up", action="store_true",help='use learning rate warm up for deep Network')

    # Epoch 与频次控制
    parser.add_argument("--n_epochs", type=int, default=182, help='total nums of epochs')
    parser.add_argument("--save_epochs", type=int, default=10, help='frequency of saving model (in epochs)')
    parser.add_argument("--val_epochs", type=int, default=2, help='frequency of validating model (in epochs)')
    
    # 断点恢复参数
    parser.add_argument("--continue_train", action="store_true", help="continue training from checkpoint")
    parser.add_argument("--which_epoch", type=int, default=None, help='which epoch checkpoint to load when continuing training')

    # 优化器超参数
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--momentum", type=float, default=0.9)

    args=parser.parse_args()
    train(args)