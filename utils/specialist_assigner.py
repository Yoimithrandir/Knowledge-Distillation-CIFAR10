import torch
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans
from dataloader.CIFAR10dataloader import CIFAR10_get_dataloader
from model.CIFAR10model import ResNet56

def get_specialist_assignment(model, test_loader, device, num_specialists=2, num_classes=10, random_state=127):
    """    
    参数:
        model: 已加载权重的通才模型
        test_loader: 测试集的DataLoader
        device: 'cuda' 或 'cpu'
        num_specialists: 需要划分的专才数量 (K-Means 簇数量)
        num_classes: 总类别数
        random_state: K-Means的随机种子
        
    返回:
        specialist_assignments: dict, 格式为 {专才ID: [类别ID列表]}
    """
    model.to(device)
    model.eval()
    all_probs = []

    print("获取通才模型在数据集上的预测概率")
    with torch.no_grad():
        for imgs, _ in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = F.softmax(outputs, dim=1)  # 获取概率分布
            all_probs.append(probs.cpu().numpy())

    # 拼接为矩阵: [N_samples, num_classes]
    all_probs = np.concatenate(all_probs, axis=0)

    print("计算各类预测概率之间的协方差矩阵")
    cov_matrix = np.cov(all_probs, rowvar=False)
    np.set_printoptions(precision=3, suppress=True)

    print("\nCovariance Matrix:")
    print(cov_matrix)

    np.fill_diagonal(cov_matrix, 0)

    print(f"使用K-Means将 {num_classes} 个类别聚类划分给 {num_specialists} 个专才")
    kmeans = KMeans(n_clusters=num_specialists, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(cov_matrix) #返回长度为n_int的一维数组，元素为分配的specialist_id

    # 4. 汇总专才分配结果
    specialist_assignments = {i: [] for i in range(num_specialists)}
    for class_id, specialist_id in enumerate(cluster_labels):
        specialist_assignments[specialist_id].append(class_id)

    print("\n================ 专才分配结果 ================")
    for specialist_id, classes in specialist_assignments.items():
        print(f"专才 {specialist_id} 负责的类别 (Classes): {classes}")
    print("===============================================\n")

    return specialist_assignments


if __name__ == '__main__':

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    generalist_model = ResNet56()
    checkpoint=torch.load(f="checkpoints/CIFAR10/ResNet56/epoch_180.pth")
    generalist_model.load_state_dict(checkpoint['model_state_dict'])
    _, _, test_loader = CIFAR10_get_dataloader()
    

    specialist_dict = get_specialist_assignment(
        model=generalist_model, 
        test_loader=test_loader, 
        device=device, 
        num_specialists=4, #选取要分的specialist
        num_classes=10
    )
    pass