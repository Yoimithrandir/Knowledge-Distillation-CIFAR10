import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split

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

# 为划分后的Dataset绑定不同的Transform，并支持按类别剔除
class DatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None, exclude_classes=None):
        self.transform = transform
        
        # 提取真实样本索引和对应的标签
        base_dataset = subset.dataset
        indices = subset.indices
        
        # 如果需要过滤类别,从indices里删除对应类别
        if exclude_classes is not None and len(exclude_classes) > 0:
            exclude_set = set(exclude_classes)
            self.indices = [idx for idx in indices if base_dataset.targets[idx] not in exclude_set]
        else:
            self.indices = indices
            
        self.base_dataset = base_dataset

    def __getitem__(self, index):
        real_idx = self.indices[index]
        x, y = self.base_dataset[real_idx]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.indices)

# 10,000张测试集
test_dataset = torchvision.datasets.CIFAR10(
    root='./data/CIFAR10/test', 
    train=False, 
    download=True, 
    transform=val_transform
)

def CIFAR10_get_dataloader(batch_size=128, num_workers=1, exclude_classes=None):
    # 动态实例化 Wrapper，方便传入 exclude_classes
    train_wrapped = DatasetWrapper(train_dataset, transform=train_transform, exclude_classes=exclude_classes)
    val_wrapped   = DatasetWrapper(val_dataset, transform=val_transform, exclude_classes=exclude_classes)

    train_loader = DataLoader(
        train_wrapped,
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
        )
    val_loader   = DataLoader(
        val_wrapped, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
        )
    test_loader  = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
        )
    return train_loader,val_loader,test_loader

if __name__ == '__main__':
    # 示例：移除类别 0 (Airplane)
    train_loader, val_loader, test_loader = CIFAR10_get_dataloader(exclude_classes=[0])
    print(f"训练集数量: {len(train_loader.dataset)}")  # 约 40500
    print(f"验证集数量: {len(val_loader.dataset)}")    # 约 4500
    print(f"测试集数量: {len(test_loader.dataset)}")   # 10000（测试集保持完整10类）