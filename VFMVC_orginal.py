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
from viewquality import compute_conf, compute_compactness, intra_cluster_dist, entropy, js_divergence, \
    evaluate_view_quality
from matplotlib.font_manager import FontProperties

plt.rcParams["font.family"] = "Times New Roman"

# yongle meiyong


parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', default='Cora')
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--weight_decay", default=0.)
parser.add_argument("--mse_epochs", type=int, default=500)
parser.add_argument("--main_epochs", type=int, default=10000)
parser.add_argument("--feature_dim", default=10)
parser.add_argument("--num_users", default=2)
parser.add_argument("--Dirichlet_alpha", default=99999)
parser.add_argument("--alpha", default=0.1)
parser.add_argument("--interval_epoch", type=int, default=500)
parser.add_argument("--batch_size", type=int, default=500)
parser.add_argument('--gpu', type=int, default=3, help="GPU ID, -1 for CPU")
parser.add_argument("--we", type=int, default=4)

args = parser.parse_args()
device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

seed = 3407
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
    seed = 5  # lr=0.0003, mse_epochs=500, interval_epoch=500, batch_size=500
if args.dataset == "Synthetic3d":
    seed = 5
if args.dataset == "Fashion":
    seed = 10
if args.dataset == "Cora":
    seed = 43


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def add_noise(model, epsilon=500):
    for param in model.parameters():
        noise = torch.tensor(np.random.laplace(0, 1 / epsilon, size=param.shape)).to(device)
        param.data += noise
        param.data = param.data
    return model


def local_train(nu, model, p=None, pretrain=True):
    model.train()
    local_epochs = args.mse_epochs if pretrain else 1
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    for pre_epoch in range(local_epochs):
        c = 0
        for batch_idx, (xs, ys) in enumerate(data_loader_list[nu]):
            # print(xs,ys)
            xs = xs.to(device)
            optimizer.zero_grad()
            zs, dec_enf, q = model(xs)
            mseloss = criterion(xs, dec_enf)

            if not pretrain:
                qs = q.shape[0]
                p_slice = p[c * qs: (c + 1) * qs, :].clone().detach()
                kl_loss = F.kl_div(F.log_softmax(q, dim=1), F.softmax(p_slice, dim=1),
                                   reduction='batchmean')  # F.kl_div(input, target)
                c += 1
            else:
                kl_loss = torch.tensor(0.)
            loss = mseloss + args.alpha * kl_loss
            loss.backward()
            optimizer.step()

    # 如果是预训练阶段，那么结束后需要kmeans初始化聚类层
    if pretrain:
        zs_list = []
        ys_list = []
        for batch_idx, (xs, ys) in enumerate(data_loader_list[nu]):
            xs = xs.to(device)
            zs, dec_enf, qs = model(xs)
            zs_list.append(zs)
            ys_list.append(ys)
        zs_list = torch.cat(zs_list, dim=0)
        ys_list = torch.cat(ys_list, dim=0)
        kmeans = KMeans(n_clusters=class_num, n_init=100)
        kmeans.fit(zs_list.detach().cpu().numpy())
        labels = kmeans.predict(zs_list.detach().cpu().numpy())
        view_acc = compute_acc(labels, ys_list.detach().cpu().numpy())
        print("Client", nu, "kmeans的acc", view_acc)
        accs.append(view_acc)
        cluster_centers = kmeans.cluster_centers_
        model.centroids.data = copy.deepcopy(torch.tensor(cluster_centers)).to(device)


# 全局拼接原始方案
def validorginal(valid_model_list, valid_dataset_list):
    local_zs, local_ys, local_qs = [], [], []
    for an in range(args.num_users):
        zs_list, ys_list, qs_list = [], [], []
        valid_model_list[an].eval()
        for batch_idx, (xs, ys) in enumerate(valid_dataset_list[an]):
            xs = xs.to(device)
            zs, xrs, qs = valid_model_list[an](xs)
            zs_list.append(zs)
            ys_list.append(ys)
            qs_list.append(qs)
        local_zs.append(torch.cat(zs_list, dim=0))
        local_ys.append(torch.cat(ys_list, dim=0))
        local_qs.append(torch.cat(qs_list, dim=0))

    # 对齐簇索引
    base_labels = local_qs[0].argmax(dim=1).cpu().numpy()
    for u in range(1, args.num_users):
        curr_labels = local_qs[u].argmax(dim=1).cpu().numpy()
        idx = match(base_labels, curr_labels)
        local_qs[u] = local_qs[u][:, idx]

    # 对比：原始拼接（无加权）
    # 先直接拼接得到初步的全局嵌入和伪标签p_global
    global_zs_concat = torch.cat(local_zs, dim=1)
    kmeans_concat = KMeans(n_clusters=class_num, n_init=100)
    kmeans_concat.fit(global_zs_concat.detach().cpu().numpy())
    labels_concat = kmeans_concat.labels_
    acc_concat = compute_acc(labels_concat, local_ys[0].cpu().numpy())
    print('全局（原始拼接）kmeans 的 acc:', acc_concat)
    cluster_centers = kmeans_concat.cluster_centers_
    # print(cluster_centers.shape)     # (bdgp2v_n:(5,30))
    p_original, _ = make_ps(global_zs_concat, torch.tensor(cluster_centers).to(device))

    return p_original



def compute_acc(y_pred, y_true):
    assert y_pred.size == y_true.size
    D = class_num
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):  # 5000
        if args.dataset == 'BDGP' or args.dataset == 'Caltech-5V':
            w[y_pred[i], y_true[i]] += 1
        else:
            w[y_pred[i] - 1, y_true[i] - 1] += 1
    ind = linear_sum_assignment(w.max() - w)
    return sum([w[i, j] for i, j in zip(ind[0], ind[1])]) * 1.0 / y_pred.size


def match(y_pred, y_true):
    assert y_pred.size == y_true.size
    D = class_num
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):  # 5000
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    return ind[1]


def purity(y_true, y_pred):
    y_voted_labels = np.zeros(y_true.shape)
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true == labels[k]] = ordered_labels[k]
    labels = np.unique(y_true)
    bins = np.concatenate((labels, [np.max(labels) + 1]), axis=0)
    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred == cluster], bins=bins)
        winner = np.argmax(hist)
        y_voted_labels[y_pred == cluster] = winner
    return accuracy_score(y_true, y_voted_labels)


def aggregate_models(model_list, weights=None):
    if weights is None:
        weights = [1.0 / len(model_list)] * len(model_list)
    # 初始化一个新模型
    agg_model = copy.deepcopy(model_list[0])
    # 获取新模型的参数字典并将参数设为零
    agg_state_dict = agg_model.state_dict()
    for key in agg_state_dict:
        agg_state_dict[key].zero_()
    # 遍历所有模型，累加加权参数值
    for model, weight in zip(model_list, weights):
        model_state_dict = model.state_dict()
        for key in agg_state_dict:
            agg_state_dict[key] += model_state_dict[key] * weight
    # 将加权后的参数设置到新模型中
    agg_model.load_state_dict(agg_state_dict)
    return agg_model


def make_ps(x, centroids):
    s = 1.0 / (1.0 + torch.sum(torch.pow(x.unsqueeze(1) - centroids, 2), 2))
    s = (s.t() / torch.sum(s, 1)).t()
    p = s ** 2 / s.sum(0)
    return (p.t() / p.sum(1)).t(), s


def target_distribution(q):
    weight = q ** 2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()


if __name__ == '__main__':
    # 准备数据集
    setup_seed(seed)
    dataset, dims, view, data_size, class_num = load_data(args.dataset)
    print(class_num)
    data_loader_list = []  # 各个客户端的迭代器
    args.num_users = view  # 设置多少个视图就是多少个客户端

    # 构造各个客户端的迭代器
    for i in range(view):
        view_data = dataset.views[i]  # 第 i 个视图
        data_loader = DataLoader(
            DatasetSplit(
                view_data,
                dataset.y,
                np.arange(dataset.num_samples),
                dims[i]  # 指定该视图维度
            ),
            batch_size=args.batch_size, shuffle=False  # 不能shuffle否则和标签y不对应
        )

        data_loader_list.append(copy.deepcopy(data_loader))

    T = 1  # 重复实验次数

    for i in range(T):
        accs = []
        nmis = []
        purs = []
        aris = []
        local_models = []  # 各个客户端的模型
        sil_list = []
        print('Start Training({})'.format(args.dataset))
        setup_seed(seed)

        # 直接加载预训练模型权重
        # for u in range(args.num_users):
        #     model = AutoEncoder(class_num, args.feature_dim, dims[u]).to(device)
        #     model.load_state_dict(torch.load('model_weights{}.pth'.format(u), map_location=device))
        #     local_models.append(model)
        # for nu in range(args.num_users):
        #     local_train(nu, local_models[nu], pretrain=True)

        # 构造各个客户端的初始模型
        for u in range(args.num_users):
            local_models.append(copy.deepcopy(AutoEncoder(class_num, args.feature_dim, dims[u]).to(device)))

        # 预训练
        for nu in range(args.num_users):
            local_train(nu, local_models[nu], pretrain=True)
            # local_models[nu] = copy.deepcopy(add_noise(local_models[nu]))

        # 多训练几次预训练
        warmup_epochs = args.we  # 可调

        print(f"Warm-up phase: training with only MSE loss for {warmup_epochs} epochs...")
        for epoch in range(warmup_epochs):
            for nu in range(args.num_users):
                # pretrain=True 表示只计算 MSE loss（kl_loss = 0）
                local_train(nu, local_models[nu], pretrain=True)

        # 正式训练
        for me in range(args.main_epochs):
            if me % args.interval_epoch == 0 or me == 0:
                p_f = validorginal(local_models, data_loader_list)  # shape (N, K)
            x_ind = 0
            # 理这儿的逻辑
            for nu in range(args.num_users):
                local_train(nu, local_models[nu], p=p_f, pretrain=False)

