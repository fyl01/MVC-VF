import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import copy
import argparse
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import MinMaxScaler

# 导入你原有的模块
from datasets import load_data
from model import Autoencoder
from ClusteringTest import acc as compute_acc

# --- 参数设置 ---
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='BDGP', help='Wiki, BDGP, etc.')
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--lr', type=float, default=0.0001)
parser.add_argument('--mse_epochs', type=int, default=200, help='预训练轮数')
parser.add_argument('--main_epochs', type=int, default=300, help='联邦训练轮数')
parser.add_argument('--lambda1', type=float, default=10.0, help='聚类损失权重')
parser.add_argument('--epsilon', type=float, default=100.0, help='隐私预算')
parser.add_argument('--feature_dim', type=int, default=10, help='降维后的维度')
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 辅助函数 ---

class DatasetSplit(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def __len__(self):
        return len(self.x)
    def __getitem__(self, item):
        return self.x[item], self.y[item]

def add_laplace_noise(tensor, epsilon):
    """ 为上传到服务器的特征添加拉普拉斯噪声 """
    # 灵敏度设为 1.0 (由于特征通常经过归一化)
    scale = 1.0 / epsilon 
    noise = np.random.laplace(0, scale, tensor.shape)
    return tensor + torch.from_numpy(noise).float().to(device)

def get_target_distribution(q):
    """ 计算 MvCAN 的目标分布 P """
    weight = q ** 2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()

# --- 联邦协议：服务器聚合 ---

def server_aggregate(local_models, loaders, class_num):
    """
    模拟服务器端操作：收集带噪特征，计算全局P和Match矩阵M
    """
    all_zs, all_qs = [], []
    
    for i in range(len(local_models)):
        zs_list, qs_list = [], []
        local_models[i].eval()
        with torch.no_grad():
            for xs, _ in loaders[i]:
                _, zs, qs = local_models[i](xs.to(device))
                # # 隐私处理：上传前加噪
                # noisy_zs = add_laplace_noise(zs, args.epsilon)
                noisy_qs = add_laplace_noise(qs, args.epsilon)
                # zs_list.append(noisy_zs)
                zs_list.append(zs)
                qs_list.append(noisy_qs)
        all_zs.append(torch.cat(zs_list, dim=0))
        all_qs.append(torch.cat(qs_list, dim=0))

    # 1. 视图加权拼接
    num_samples = all_zs[0].shape[0]
    weights = []
    # 初步聚类用于计算各视图 NMI 权重
    combined_zs = torch.cat(all_zs, dim=1).cpu().numpy()
    kmeans = KMeans(n_clusters=class_num, n_init=10)
    global_pseudo_labels = kmeans.fit_predict(combined_zs)

    for i in range(len(all_zs)):
        local_labels = all_qs[i].argmax(dim=1).cpu().numpy()
        nmi = normalized_mutual_info_score(global_pseudo_labels, local_labels)
        weights.append(np.exp(nmi))

    # 2. 最终加权特征拼接
    weighted_zs = []
    scaler = MinMaxScaler()
    for i in range(len(all_zs)):
        z_norm = scaler.fit_transform(all_zs[i].cpu().numpy())
        weighted_zs.append(z_norm * weights[i])
    
    final_fusion = np.hstack(weighted_zs)
    final_kmeans = KMeans(n_clusters=class_num, n_init=20).fit(final_fusion)
    global_labels = final_kmeans.labels_
    
    # 3. 计算全局 P
    # 使用软分配公式计算全局 Q，再转为 P
    dist = np.sum(np.square(np.expand_dims(final_fusion, axis=1) - final_kmeans.cluster_centers_), axis=2)
    q_global = 1.0 / (1.0 + dist)
    q_global = (q_global.T / np.sum(q_global, axis=1)).T
    P = get_target_distribution(torch.from_numpy(q_global))

    # 4. 计算 Match 矩阵 M (处理标签置换)
    match_matrices = []
    for i in range(len(all_qs)):
        local_labels = all_qs[i].argmax(dim=1).cpu().numpy()
        w_mat = np.zeros((class_num, class_num), dtype=np.int64)
        for j in range(num_samples):
            w_mat[global_labels[j], local_labels[j]] += 1
        row, col = linear_sum_assignment(w_mat.max() - w_mat)
        M = np.zeros((class_num, class_num), dtype=np.float32)
        M[row, col] = 1.0
        match_matrices.append(torch.from_numpy(M).to(device))

    return P.to(device), match_matrices, global_labels

# --- 主训练流程 ---

if __name__ == '__main__':
    # 1. 加载数据 (使用你提供的 datasets.py)
    # 这里的 config 模拟了 configure.py 的结构
    config = {'dataset': args.dataset}
    X_list, Y_list = load_data(config)
    class_num = len(np.unique(Y_list[0]))
    view_num = len(X_list)
    
    # 纵向联邦：对齐 DataLoader
    data_loaders = []
    for v in range(view_num):
        ds = DatasetSplit(X_list[v], Y_list[0])
        data_loaders.append(DataLoader(ds, batch_size=args.batch_size, shuffle=False))

    # 2. 初始化客户端模型
    local_models = []
    for v in range(view_num):
        in_dim = X_list[v].shape[1]
        # Autoencoder(encoder_dim, activation, batchnorm, n_clusters, FCN, channal)
        model = Autoencoder([in_dim, 500, 500, 2000, args.feature_dim], 
                             n_clusters=class_num).to(device)
        local_models.append(model)

    # 3. 阶段一：本地预训练 (MSE Only)
    print(">>> Stage 1: Local Pre-training...")
    for v in range(view_num):
        optimizer = torch.optim.Adam(local_models[v].parameters(), lr=args.lr)
        for epoch in range(args.mse_epochs):
            for xs, _ in data_loaders[v]:
                x_hat, _, _ = local_models[v](xs.to(device))
                loss = F.mse_loss(x_hat, xs.to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        # 预训练后初始化聚类中心
        local_models[v].eval()
        all_z = []
        for xs, _ in data_loaders[v]:
            _, z, _ = local_models[v](xs.to(device))
            all_z.append(z.detach().cpu().numpy())
        km = KMeans(n_clusters=class_num, n_init=10).fit(np.concatenate(all_z))
        local_models[v]._cluster_layer.data = torch.from_numpy(km.cluster_centers_).to(device)
        print(f"Client {v} pre-training done.")

    # 4. 阶段二：联邦训练 (MvCAN Protocol)
    print(">>> Stage 2: Vertical Federated Training...")
    optimizers = [torch.optim.Adam(m.parameters(), lr=args.lr) for m in local_models]
    
    for epoch in range(args.main_epochs):
        # 每轮/每隔几轮进行一次服务器聚合
        global_P, match_mats, global_labels = server_aggregate(local_models, data_loaders, class_num)
        
        # 本地更新
        for v in range(view_num):
            local_models[v].train()
            batch_idx = 0
            for xs, _ in data_loaders[v]:
                x_hat, _, q = local_models[v](xs.to(device))
                rec_loss = F.mse_loss(x_hat, xs.to(device))
                
                # 获取该 Batch 对应的 P，并应用 Match 矩阵 M
                start, end = batch_idx * args.batch_size, min((batch_idx+1)*args.batch_size, len(Y_list[0]))
                p_batch = global_P[start:end]
                # 对齐目标空间：q_target = P * M
                q_target = torch.mm(p_batch, match_mats[v])
                
                clu_loss = F.mse_loss(q, q_target)
                loss = rec_loss + args.lambda1 * clu_loss
                
                optimizers[v].zero_grad()
                loss.backward()
                optimizers[v].step()
                batch_idx += 1

        # 评估
        if epoch % 10 == 0:
            y_true = Y_list[0].reshape(-1)
            acc = compute_acc(y_true, global_labels)
            nmi = normalized_mutual_info_score(y_true, global_labels)
            ari = adjusted_rand_score(y_true, global_labels)
            print(f"Epoch {epoch} | Global ACC: {acc:.4f} | NMI: {nmi:.4f} | ARI: {ari:.4f}")

    print("Training finished.")