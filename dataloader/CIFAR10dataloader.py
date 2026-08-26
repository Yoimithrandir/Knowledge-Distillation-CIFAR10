import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import random

# 训练集的数据增强
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4,padding_mode='reflect'),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])
#验证集与测试集的数据增强
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

#下载训练集，准备做45k/5k分割
full_train_dataset = torchvision.datasets.CIFAR10(
    root='./data/CIFAR10/train', 
    train=True, 
    download=True
)

#划分45,000张训练集和5,000张验证集
train_dataset, val_dataset = random_split(full_train_dataset, [45000, 5000])

# 10,000 张测试集
test_dataset = torchvision.datasets.CIFAR10(
    root='./data/CIFAR10/test', 
    train=False, 
    download=True, 
    transform=val_transform
)

# 专才训练专用的 Dataset 包装器
class SpecialistDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None, focus_classes=None):
        self.transform = transform
        self.base_dataset = subset.dataset
        
        subset_indices = subset.indices
        
        # 如果未设置关注类，直接使用完整数据集
        if focus_classes is None or len(focus_classes) == 0:
            self.indices = list(subset_indices)
        else:
            focus_set = set(focus_classes)
            focus_indices = []
            other_indices = []
            
            # 拆分关注类索引与其它类索引
            for idx in subset_indices:
                label = self.base_dataset.targets[idx]
                if label in focus_set:
                    focus_indices.append(idx)
                else:
                    other_indices.append(idx)
            

            n_focus = len(focus_indices)
            sampled_other_indices = random.sample(other_indices, k=n_focus)
            self.indices = focus_indices + sampled_other_indices

    def __getitem__(self, index):
        real_idx = self.indices[index]
        x, y = self.base_dataset[real_idx]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.indices)


# 普通 Validation / Test 用的 Dataset 包装器
class DatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.transform = transform
        self.base_dataset = subset.dataset
        self.indices = subset.indices

    def __getitem__(self, index):
        real_idx = self.indices[index]
        x, y = self.base_dataset[real_idx]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.indices)


def CIFAR10_get_dataloader(batch_size=128, num_workers=1, focus_classes=None):
    train_wrapped = SpecialistDatasetWrapper(train_dataset, transform=train_transform, focus_classes=focus_classes)
    val_wrapped   = DatasetWrapper(val_dataset, transform=val_transform)

    train_loader = DataLoader(
        train_wrapped,
        batch_size=batch_size, 
        shuffle=True,  
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True 
    )
    val_loader = DataLoader(
        val_wrapped, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
    )
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # 专才关注载具类 [0, 1, 8, 9] (45,000 样本中大约有 18,000 个关注类样本)
    focus_classes = [0, 1, 8, 9]
    train_loader, val_loader, test_loader = CIFAR10_get_dataloader(focus_classes=focus_classes)
    
    # 检验数量计算
    focus_set = set(focus_classes)
    focus_cnt = 0
    other_cnt = 0
    
    for _, targets in train_loader:
        for t in targets.tolist():
            if t in focus_set:
                focus_cnt += 1
            else:
                other_cnt += 1
                
    print(f"训练集实际关注类样本数: {focus_cnt}")
    print(f"训练集实际其它类样本数: {other_cnt}")
    print(f"训练集总样本数: {len(train_loader.dataset)} (即 {focus_cnt} + {other_cnt})")