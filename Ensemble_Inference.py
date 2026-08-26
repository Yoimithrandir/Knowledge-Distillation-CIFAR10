import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import List, Dict, Tuple
from specialist_train import compute_specialist_logits
from model.CIFAR10model import ResNet56
from dataloader.CIFAR10dataloader import CIFAR10_get_dataloader

def compute_ensemble_single_specialist_exact(
    logits_g: torch.Tensor,
    focus_classes: List[int],
    spec_logits: torch.Tensor,
    num_classes: int = 10
) -> torch.Tensor:
    """
    对于单个Acitive Specialist的情况,最小化论文(5)的两个KL散度,有解析解
    
    logits_g: [B, num_classes]
    focus_classes: List[int], 例如 [0, 1, 8, 9]
    spec_logits: [B, K+1]
    """
    p_g = F.softmax(logits_g, dim=-1)     # [B, 10]
    p_m = F.softmax(spec_logits, dim=-1)   # [B, K+1]
    
    q = torch.zeros_like(p_g)
    
    # Focus 类的解析解：直接使用通才和专才的focus类的算术平均
    p_m_focus = p_m[:, :-1]  # 前 K 维
    q[:, focus_classes] = 0.5 * (p_g[:, focus_classes] + p_m_focus)
    
    # Non-focus 类的解析解
    non_focus_classes = [c for c in range(num_classes) if c not in focus_classes]
    
    P_g_D = p_g[:, non_focus_classes].sum(dim=1, keepdim=True)  # 通才所有Non-focus的概率和 [B, 1]
    p_m_d = p_m[:, -1:]  # Dustbin 概率 [B, 1]
    
    # 调节系数 gamma = 0.5 * (1 + p_m_d / P_g_D)
    gamma = 0.5 * (1.0 + p_m_d / (P_g_D + 1e-8))  # [B, 1] 1e-8防止inf
    
    q[:, non_focus_classes] = gamma * p_g[:, non_focus_classes]
    
    return q


def validate_ensemble_single_spec(
    generalist_model: nn.Module,
    specialists_info: List[Dict],
    test_loader: DataLoader,
    device: torch.device
) -> float:
    """
    仅考虑最多只有一个 Active Specialist情况下的 Ensemble 评估流程。

    参数:
        generalist_model: 已训练好的通才模型
        specialists_info: 专才信息列表，如 [{'model': model1, 'focus_classes': [0, 1, 8, 9]}, ...]
        test_loader: 测试集 DataLoader
        device: 计算设备

    返回:
        float: 测试集准确率 (test_acc)
    """
    generalist_model.eval()
    generalist_model.to(device)
    for spec in specialists_info:
        spec["model"].eval()
        spec["model"].to(device)

    correct_count = 0
    total_samples = 0
    num_classes = 10  

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            batch_size = imgs.size(0)

            # 通才模型前向传播
            logits_g = generalist_model(imgs)  # [B, num_classes]
            
            # 获取最可能的预测类别，形状 [B, 1]
            _, top_1_indices = torch.topk(logits_g, k=1, dim=-1)

            batch_q = []

            # 逐样本判断与融合
            for b in range(batch_size):
                sample_img = imgs[b:b+1]              # [1, C, H, W]
                sample_logits_g = logits_g[b:b+1]      # [1, num_classes]
                sample_top_1 = top_1_indices[b].item()

                # 寻找与 Top-N 有交集的活跃专才
                active_spec = None
                for spec in specialists_info:
                    focus_set = set(spec["focus_classes"])
                    if  sample_top_1 in focus_set:  # 存在交集
                        active_spec = spec
                        break  # 最多只激活一个专才，找到即跳出

                # 计算概率分布 q
                if active_spec is None:
                    # 没有专才被激活，直接用通才的 Softmax 概率
                    q_sample = F.softmax(sample_logits_g, dim=-1)
                else:
                    # 激活了一个专才，运行专才模型并调用 O(1) 解析解
                    spec_out = active_spec["model"](sample_img)
                    
                    # 将专才模型的输出转化为 [1, K+1] 维 (K个Focus类 + 1个Dustbin)
                    spec_logits = compute_specialist_logits(spec_out, active_spec["focus_classes"],device=device)
                    
                    # 直接调用单专才解析解函数
                    q_sample = compute_ensemble_single_specialist_exact(
                        logits_g=sample_logits_g,
                        focus_classes=active_spec["focus_classes"],
                        spec_logits=spec_logits,
                        num_classes=num_classes
                    )

                batch_q.append(q_sample)

            # 4. 拼接 Batch 并计算准确率
            q_batch = torch.cat(batch_q, dim=0)  # [B, num_classes]
            preds = torch.argmax(q_batch, dim=-1)
            
            correct_count += (preds == labels).sum().item()
            total_samples += batch_size

    test_acc = correct_count / total_samples
    return test_acc


def main():
    # 基础配置与设备选择
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")    

    # 实例化并加载通才模型 (Generalist Model)
    # TODO: 替换为你实际定义的通才模型结构
    generalist_model = ResNet56()


    """
    以下包含自定义参数，主要为模型权重路径
    """
    # 加载已训练好的通才权重
    gen_weights_path = "checkpoints/CIFAR10/ResNet56/epoch_180.pth"
    gen_checkpoint=torch.load(gen_weights_path, map_location=device)
    generalist_model.load_state_dict(gen_checkpoint['model_state_dict'])
    generalist_model.to(device)

    # 实例化并加载专才模型列表 (Specialists)
    # 每个专才模型需要与其配置的 focus_classes 对应
    specialists_info = [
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

    # 为所有专才模型加载权重并移至指定设备
    for spec in specialists_info:
        spec_model = spec["model"]
        spec_checkpoint=torch.load(spec["weights_path"], map_location=device)
        spec_model.load_state_dict(spec_checkpoint['model_state_dict'])
        spec_model.to(device)

    # 准备测试集 DataLoader
    _,_,test_loader=CIFAR10_get_dataloader(batch_size=128,num_workers=1)

    # 运行集成推理与评估
    print("Starting Ensemble Inference & Validation...")
    
    test_acc = validate_ensemble_single_spec(
        generalist_model=generalist_model,
        specialists_info=specialists_info,
        test_loader=test_loader,
        device=device
    )

    print(f"Ensemble Test Accuracy: {test_acc * 100:.2f}%")


if __name__ == "__main__":
    main()