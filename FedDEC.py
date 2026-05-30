import torch
from my_network import AutoEncoder
from torch.utils.data import Dataset, DataLoader
import argparse
import random
import copy
from dataloader import load_data, DatasetSplit, setup_seed
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, accuracy_score
import matplotlib
matplotlib.use('Agg')  # 选择一个合适的后端，例如Agg
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
from scipy.spatial.distance import jensenshannon
import math
from viewquality import compute_conf, compute_compactness, intra_cluster_dist, entropy, js_divergence,evaluate_view_quality
from matplotlib.font_manager import FontProperties
plt.rcParams["font.family"] = "Times New Roman"

# 设置命令行参数
parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', default='MNIST-USPS')
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--weight_decay", default=0.)
parser.add_argument("--mse_epochs", type=int, default=500)
parser.add_argument("--main_epochs", type=int, default=5000)
parser.add_argument("--feature_dim", default=10)
parser.add_argument("--num_users", default=2)
parser.add_argument("--Dirichlet_alpha", default=99999)
parser.add_argument("--alpha", default=0.1)
parser.add_argument("--interval_epoch", type=int, default=500)
parser.add_argument("--batch_size", type=int, default=500)
parser.add_argument('--gpu', type=int, default=3, help="GPU ID, -1 for CPU")
parser.add_argument("--seed", type=int, default=None)
args = parser.parse_args()

# 设置设备
device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')


# 默认 seed
seed = 3407

if args.seed is not None:
    seed = args.seed
else:
    if args.dataset == "MNIST-USPS":
        seed = 10
    if args.dataset == "Youtube":
        seed = 10
    if args.dataset == "BDGP":
        seed = 43
    if args.dataset == "BDGP2V_N":
        seed = 10
    if args.dataset == "CCV":
        seed = 3
    if args.dataset == "Fashion":
        seed = 10
    if args.dataset == "Caltech-2V":
        seed = 10
    if args.dataset == "Caltech-3V":
        seed = 10
    if args.dataset == "Caltech-4V":
        seed = 10
    if args.dataset == "Caltech-5V":
        seed = 5
    if args.dataset == "Synthetic3d":
        seed = 5
    if args.dataset == "Cora":
        seed = 43

# 设置随机种子
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

# 添加拉普拉斯噪声
def add_laplace_noise(data, epsilon=100):
    noise = np.random.laplace(0, 1 / epsilon, data.shape)
    noisy_data = data + noise
    return noisy_data

# 服务器端进行特征拼接并执行 KMeans 聚类
def server_side_training(local_features):
    # 将各个客户端的特征数据进行横向拼接
    all_features = np.concatenate(local_features, axis=1)  # 这里是横向拼接
    # 使用 K-Means 聚类
    kmeans = KMeans(n_clusters=class_num, n_init=100)
    kmeans.fit(all_features)
    labels = kmeans.labels_
    return labels, kmeans.cluster_centers_


# 计算聚类准确度
def compute_acc(y_pred, y_true):
    assert y_pred.size == y_true.size
    D = class_num
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        if args.dataset == 'BDGP' or args.dataset == 'Caltech-5V':
            w[y_pred[i], y_true[i]] += 1
        else:
            w[y_pred[i] - 1, y_true[i] - 1] += 1
    ind = linear_sum_assignment(w.max() - w)
    return sum([w[i, j] for i, j in zip(ind[0], ind[1])]) * 1.0 / y_pred.size

# 计算 NMI 和 ARI
def compute_nmi_ari(y_pred, y_true):
    nmi = normalized_mutual_info_score(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    return nmi, ari

# 主训练过程
if __name__ == '__main__':
    # 准备数据集
    setup_seed(seed)
    dataset, dims, view, data_size, class_num = load_data(args.dataset)

    data_loader_list = []  # 各个客户端的迭代器
    args.num_users = view  # 设置多少个视图就是多少个客户端

    # 构造各个客户端的迭代器并加上噪声
    for i in range(view):
        view_data = dataset.views[i]  # 第 i 个视图
        noisy_view_data = add_laplace_noise(view_data, epsilon=100)  # 直接加噪
        data_loader = DataLoader(
            DatasetSplit(
                noisy_view_data,  # 使用带噪声的数据
                dataset.y,
                np.arange(dataset.num_samples),
                dims[i]  # 指定该视图维度
            ),
            batch_size=args.batch_size, shuffle=False  # 不能shuffle否则和标签y不对应
        )
        data_loader_list.append(copy.deepcopy(data_loader))

    # 初始化本地模型（目前不进行训练，直接处理数据）
    local_features = []  # 用于保存每个客户端提取的特征
    for nu in range(args.num_users):
        view_data = dataset.views[nu]
        noisy_data = add_laplace_noise(view_data, epsilon=100)  # 添加噪声
        local_features.append(noisy_data)  # 保存带噪声的数据

    # 服务器端聚合和KMeans聚类
    labels, cluster_centers = server_side_training(local_features)

    # 确保标签是1D数组
    y_true = dataset.y.squeeze()  # 转换为1D数组

    # 计算聚类的准确度
    acc = compute_acc(labels, y_true)
    print("Final Clustering Accuracy: ", acc)

    # 计算 NMI 和 ARI
    nmi, ari = compute_nmi_ari(labels, y_true)
    print("Normalized Mutual Information (NMI): ", nmi)
    print("Adjusted Rand Index (ARI): ", ari)