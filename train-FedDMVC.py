from DEC import compute_acc
import torch
from my_network import Network, myNet, Net_linear
from torch.utils.data import Dataset, DataLoader
import numpy as np
import argparse
import random
import copy
from sklearn.manifold import TSNE
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, accuracy_score
from dataloader import load_data, DatasetSplit
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# MNIST-USPS
# BDGP
# CCV
# Fashion
# Caltech-2V
# Caltech-3V
# Caltech-4V
# Caltech-5V #
parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', default='Caltech-5V')
parser.add_argument("--learning_rate", default=0.001)
parser.add_argument("--weight_decay", default=0.)
parser.add_argument("--mse_epochs", default=500)
parser.add_argument("--main_epochs", default=10000)
parser.add_argument("--feature_dim", default=10)
parser.add_argument("--num_users", default=5)
parser.add_argument("--Dirichlet_alpha", default=99999)
parser.add_argument("--alpha", default=0.1)
parser.add_argument("--interval_epoch", default=500)
parser.add_argument("--batch_size", default=256)
from matplotlib.font_manager import FontProperties
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.set_device(0)
import time

# The code has been optimized.
# The seed was fixed for the performance reproduction, which was higher than the values shown in the paper.
seed=3407
if args.dataset == "MNIST-USPS":
    args.con_epochs = 50
    seed = 12
if args.dataset == "BDGP":
    args.con_epochs = 10
    seed = 10
if args.dataset == "CCV":
    args.con_epochs = 50
    seed = 3
if args.dataset == "Fashion":
    args.con_epochs = 100
    seed = 10
if args.dataset == "Caltech-2V":
    args.con_epochs = 50
    seed = 10
if args.dataset == "Caltech-3V":
    args.con_epochs = 50
    seed = 10
if args.dataset == "Caltech-4V":
    args.con_epochs = 50
    seed = 10
if args.dataset == "Caltech-5V":
    args.con_epochs = 50
    seed = 5
if args.dataset == "Wiki":
    args.con_epochs = 50
    seed = 43
if args.dataset == "Cora":
    args.con_epochs = 50
    seed = 43
def plot_embedding(data, label, title):
    x_min, x_max = np.min(data, 0), np.max(data, 0)
    data = (data - x_min) / (x_max - x_min)
    fig = plt.figure()
    ax = plt.subplot(111)
    # RGB
    color0 = (0.8941176470588236, 0.10196078431372549, 0.10980392156862745, 1.0)
    color1 = (0.21568627450980393, 0.49411764705882355, 0.7215686274509804, 1.0)
    color2 = (0.30196078431372547, 0.6862745098039216, 0.2901960784313726, 1.0)
    color3 = (0.596078431372549, 0.3058823529411765, 0.6392156862745098, 1.0)
    color4 = (1.0, 0.4980392156862745, 0.0, 1.0)
    color5 = (1.0, 1.0, 0.2, 1.0)
    color6 = (0.6509803921568628, 0.33725490196078434, 0.1568627450980392, 1.0)
    color7 = (0.9686274509803922, 0.5058823529411764, 0.7490196078431373, 1.0)
    color8 = (0.6, 0.6, 0.6, 1.0)
    color9 = (0.3, 0.5, 0.4, 0.7)
    colorcenters = (0.1, 0.1, 0.1, 1.0)
    c = [color0, color1, color2, color3, color4, color5, color6, color7, color8, color9]
    for i in range(label.shape[0]):
        if label[i] >= 10:
            color = c[label[i]-10]
            plt.text(data[i, 0], data[i, 1], 'O', color=color,  # plt.cm.Set123
                     fontdict={'weight': 'bold', 'size': 9})
        else:
            # print(label[i])
            color = c[label[i]]
            plt.text(data[i, 0], data[i, 1], str(label[i]), color=color,  # plt.cm.Set123
                     fontdict={'weight': 'bold', 'size': 9})
    # plt.legend()
    plt.xlim(-0.005, 1.02)
    plt.ylim(-0.005, 1.025)
    plt.xticks([])
    plt.yticks([])
    plt.title(title, fontsize=20, fontproperties = FontProperties())
    return fig


def TSNE_PLOT(Z, Y, name="xxx"):
    tsne = TSNE(n_components=2, init='pca', random_state=0)
    F = tsne.fit_transform(Z)  # TSNE features——>2D
    fig1 = plot_embedding(F, Y, name)
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    now_time = time.strftime('%Y%m%d%H%M%S', time.localtime(time.time()))
    # 子图之间增大空隙
    plt.subplots_adjust(wspace=0.25)
    plt.tight_layout()
    plt.savefig('./save/{}.png'.format(now_time), dpi=500)



def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

# 修改适用于MVC-VQ场景的local_train
def local_train(nu, model, p=None, pretrain=True):
    model.train()
    local_epochs = args.mse_epochs if pretrain else 1
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    
    for epoch in range(local_epochs):
        for batch_idx, (xs, ys) in enumerate(data_loader_list[nu]):
            xs = xs.to(device)
            optimizer.zero_grad()
            zs, xrs, q = model(xs)
            
            # 基础重构损失
            mseloss = criterion(xs, xrs)

            if not pretrain and p is not None:
                # 获取该 Batch 对应的全局目标分布 P 的切片
                start_idx = batch_idx * args.batch_size
                end_idx = start_idx + xs.size(0)
                p_batch = p[start_idx:end_idx].to(device)
                
                # KL 散度损失 (Q 向全局 P 看齐)
                kl_loss = F.kl_div(q.log(), p_batch, reduction='batchmean')
            else:
                kl_loss = torch.tensor(0.).to(device)

            loss = mseloss + args.alpha * kl_loss
            loss.backward()
            optimizer.step()

    # 预训练结束后，用本地 KMeans 初始化本地聚类层（Centroids）
    if pretrain:
        model.eval()
        zs_list = []
        for batch_idx, (xs, _) in enumerate(data_loader_list[nu]):
            zs, _, _ = model(xs.to(device))
            zs_list.append(zs.detach().cpu())
        all_zs = torch.cat(zs_list, dim=0).numpy()
        kmeans = KMeans(n_clusters=class_num, n_init=20).fit(all_zs)
        model.centroids.data = torch.tensor(kmeans.cluster_centers_).to(device)

# 原始local_train
# def local_train(nu, model, p=None, pretrain=True):
#     model.train()
#     local_epochs = args.mse_epochs if pretrain else 1
#     criterion = torch.nn.MSELoss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
#     for pre_epoch in range(local_epochs):
#         tot_loss = 0.
#         c = 0
#         for batch_idx, (xs, ys) in enumerate(data_loader_list[nu]):  # nu在遍历pretrain的循环中被定义，
#             xs = xs.to(device)
#             optimizer.zero_grad()
#             _, xrs, q = model(xs)
#             mseloss = criterion(xs, xrs)
#             if not pretrain:
#                 qs = q.shape[0]
#                 p_slice = p[c * qs: (c + 1) * qs, :].clone().detach()
#                 kl_loss = F.kl_div(F.log_softmax(q, dim=1), F.softmax(p_slice, dim=1), reduction='batchmean')
#                 c += 1
#             else:
#                 kl_loss = torch.tensor(0.)
#             loss = mseloss + args.alpha * kl_loss
#             loss.backward()
#             optimizer.step()
#             tot_loss += loss.item()

#     # 如果是预训练阶段，那么结束后需要kmeans初始化聚类层
#     if pretrain:
#         zs_list = []
#         ys_list = []
#         for batch_idx, (xs, ys) in enumerate(data_loader_list[nu]):
#             xs = xs.to(device)
#             zs, xrs, qs = model(xs)
#             zs_list.append(zs)
#             ys_list.append(ys)
#         zs_list = torch.cat(zs_list, dim=0)
#         ys_list = torch.cat(ys_list, dim=0)
#         kmeans = KMeans(n_clusters=class_num, n_init=100)
#         kmeans.fit(zs_list.detach().cpu().numpy())
#         labels = kmeans.predict(zs_list.detach().cpu().numpy())
#         print('客户端kmeans的acc', compute_acc(labels, ys_list.detach().cpu().numpy()))
#         cluster_centers = kmeans.cluster_centers_
#         model.centroids.data = copy.deepcopy(torch.tensor(cluster_centers)).cuda()

# 修改适用于MVC-VQ场景的valid
def valid(valid_model_list, valid_dataset_list):
    """
    模拟服务端逻辑：
    1. 收集各客户端(视图)的特征 Z 和 软分配 Q
    2. 拼接 Z 形成全局表示，并进行全局 KMeans 得到全局伪标签
    3. 计算全局目标分布 P，用于指导下一轮客户端训练
    """
    local_zs, local_ys, local_qs = [], [], []
    
    # 1. 收集所有客户端的嵌入特征和预测概率
    for i in range(args.num_users):
        zs_list, ys_list, qs_list = [], [], []
        valid_model_list[i].eval()
        with torch.no_grad():
            for batch_idx, (xs, ys) in enumerate(valid_dataset_list[i]):
                xs = xs.to(device)
                zs, xrs, qs = valid_model_list[i](xs)
                zs_list.append(zs)
                ys_list.append(ys)
                qs_list.append(qs)
        local_zs.append(torch.cat(zs_list, dim=0))
        local_ys.append(torch.cat(ys_list, dim=0))
        local_qs.append(torch.cat(qs_list, dim=0))

    # 2. 纵向联邦核心：拼接所有视图的特征 Z [N, feature_dim * num_views]
    global_zs = torch.cat(local_zs, dim=1) 
    global_ys = local_ys[0] # 纵向联邦中各客户端标签一致

    # 3. 计算全局预测 Q (各视图概率求均值或加和)
    # 根据 FedDMVC 论文，这里可以先对齐视图，由于是同一个样本集，直接加权平均
    avg_qs = torch.stack(local_qs).mean(dim=0)
    total_pred = avg_qs.argmax(dim=1).cpu().numpy()

    # 4. 全局 KMeans 初始化/校准
    kmeans = KMeans(n_clusters=class_num, n_init=20)
    labels_kmeans = kmeans.fit_predict(global_zs.detach().cpu().numpy())
    cluster_centers = kmeans.cluster_centers_

    # 5. 生成全局目标分布 P (Global Self-Supervision)
    # 使用全局拼接特征和聚类中心计算 P
    p_f, _ = make_ps(global_zs, torch.tensor(cluster_centers).to(device))

    # 计算评估指标时，确保 ground truth 是 1D 数组
    y_true = global_ys.cpu().numpy().reshape(-1) # 关键修改：将 (N, 1) 转为 (N,)
    y_pred = total_pred # total_pred 通常已经是 1D 的

    test_acc = compute_acc(y_true, y_pred)
    test_nmi = normalized_mutual_info_score(y_true, y_pred)
    test_ari = adjusted_rand_score(y_true, y_pred)

    print(f'==> Global Test - ACC: {test_acc:.4f}, NMI: {test_nmi:.4f}, ARI: {test_ari:.4f}')

    # 返回全局目标分布 P 给各个客户端
    return p_f

# 原始valid
# def valid(valid_model_list, valid_dataset_list):
#     local_zs, local_ys, local_qs = [], [], []
#     for an in range(args.num_users*view):
#         zs_list, ys_list, qs_list = [], [], []
#         valid_model_list[an].eval()
#         for batch_idx, (xs, ys) in enumerate(valid_dataset_list[an]):
#             xs = xs.to(device)
#             zs, xrs, qs = valid_model_list[an](xs)
#             zs_list.append(zs)
#             ys_list.append(ys)
#             qs_list.append(qs)
#         local_zs.append(torch.cat(zs_list, dim=0))
#         local_ys.append(torch.cat(ys_list, dim=0))
#         local_qs.append(torch.cat(qs_list, dim=0))

#     # match
#     for vi in range(1, view):
#         for i in range(args.num_users):
#             idx = match(((local_qs[i].argmax(dim=1).detach().cpu().numpy())),np.array((local_qs[vi * args.num_users + i]).argmax(dim=1).detach().cpu().numpy()))
#             local_qs[vi * args.num_users + i] = local_qs[vi * args.num_users + i][:, idx]

#     # 视图配对
#     for st in range(args.num_users):
#         for v1 in range(1, view):
#             local_zs[st] = torch.cat((local_zs[st],   local_zs[st + v1 * args.num_users]), dim=1)
#             local_qs[st] = (local_qs[st] + local_qs[st + v1 * args.num_users])

#     global_zs = torch.cat(local_zs[0:args.num_users], dim=0)
#     global_ys = torch.cat(local_ys[0:args.num_users], dim=0)
#     global_qs = torch.cat(local_qs[0:args.num_users], dim=0)

#     total_pred = np.argmax(np.array(global_qs.cpu().detach().numpy()), axis=1)
#     kmeans = KMeans(n_clusters=class_num, n_init=100)
#     kmeans.fit(global_zs.detach().cpu().numpy())
#     labels = kmeans.predict(global_zs.detach().cpu().numpy())
#     # print('服务器kmeans的acc', compute_acc(labels, global_ys.detach().cpu().numpy()))
#     cluster_centers = kmeans.cluster_centers_
#     p_f, _ = make_ps(global_zs, torch.tensor(cluster_centers).cuda())
#     TSNE_PLOT(global_zs.detach().cpu().numpy(), global_ys.detach().numpy(), 'Caltech-5V')
#     test_acc = compute_acc(global_ys.detach().numpy(), total_pred)
#     test_nmi = normalized_mutual_info_score(global_ys.detach().numpy(), total_pred)
#     test_ari = adjusted_rand_score(global_ys.detach().numpy(), total_pred)

#     accs.append(test_acc)
#     nmis.append(test_nmi)
#     aris.append(test_ari)

#     print('total test acc', test_acc)
#     print('total test nmi', test_nmi)
#     print('total test ari', test_ari)

#     print('*' * 50)
#     return p_f,cluster_centers


def match(y_pred, y_true):
    assert y_pred.size == y_true.size
    D = class_num
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):  # 5000
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    return ind[1]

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

# def compute_acc(y_pred, y_true):
#     assert y_pred.size == y_true.size
#     D = class_num
#     w = np.zeros((D, D), dtype=np.int64)
#     for i in range(y_pred.size):  # 5000
#         w[y_pred[i], y_true[i]] += 1
#     ind = linear_sum_assignment(w.max() - w)
#     # print([w[i, j] for i, j in zip(ind[0], ind[1])] )
#     return sum([w[i, j] for i, j in zip(ind[0], ind[1])]) * 1.0 / y_pred.size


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
    # 1. 初始化
    setup_seed(seed)
    dataset, dims, view, data_size, class_num = load_data(args.dataset)
    args.num_users = view  # 纵向联邦：客户端数 = 视图数
    
    data_loader_list = []
    for i in range(view):
        view_data = dataset.views[i]
        loader = DataLoader(
            DatasetSplit(view_data, dataset.y, np.arange(dataset.num_samples), dims[i]),
            batch_size=args.batch_size, shuffle=False # 必须 False 以对齐样本索引
        )
        data_loader_list.append(loader)

    # 2. 构造模型 (每个客户端一个模型，输入维度对应各视图维度)
    local_models = []
    for u in range(args.num_users):
        # 注意：这里请确认你的网络类名，Net_linear 或 AutoEncoder
        model = Net_linear(class_num, args.feature_dim, dims[u]).to(device)
        local_models.append(model)

    # 3. 阶段一：预训练 (仅 MSE)
    print("Step 1: Local Pre-training...")
    for nu in range(args.num_users):
        local_train(nu, local_models[nu], pretrain=True)

    # 4. 阶段二：正式训练 (MSE + Global Self-Supervision)
    print("Step 2: Federated Clustering Training...")
    for me in range(args.main_epochs):
        # 每隔一定间隔，在服务端聚合信息，计算全局目标分布 P
        if me % args.interval_epoch == 0:
            p_f = valid(local_models, data_loader_list)
        
        # 客户端使用全局 P 进行本地训练
        for nu in range(args.num_users):
            local_train(nu, local_models[nu], p=p_f, pretrain=False)

        if me % args.interval_epoch == 0:
            print(f'Epoch {me}/{args.main_epochs} completed.')

# if __name__ == '__main__':

#     # 准备数据集
#     dataset, dims, view, data_size, class_num = load_data(args.dataset, args.num_users, args.Dirichlet_alpha)

#     data_loader_list = []  # 各个客户端的迭代器



#     # 构造各个客户端的迭代器
#     for i in range(1, view + 1):
#         for j in range(args.num_users):
#             data_loader = DataLoader(DatasetSplit(getattr(dataset, 'V' + str(i)), dataset.Y, dataset.user_data[j], dims[i - 1]), batch_size=args.batch_size, shuffle=False)
#             data_loader_list.append(copy.deepcopy(data_loader))

#     T = 10  # 重复实验次数

#     for i in range(T):

#         accs = []
#         nmis = []
#         aris = []
#         local_models = []  # 各个客户端的模型

#         print('Start Training')
#         setup_seed(seed)

#         # 构造各个客户端的初始模型
#         for vi in range(view):
#             for _ in range(args.num_users):
#                 local_models.append(copy.deepcopy(Net_linear(class_num, args.feature_dim, dims[vi]).to(device)))

#         # 预训练
#         for nu in range(args.num_users*view):
#             local_train(nu, local_models[nu], pretrain=True)

#         # 正式训练
#         for me in range(args.main_epochs):
#             if me % args.interval_epoch == 0 or me == 0:
#                 p_f,cluster_centers = valid(local_models, data_loader_list)
#                 for jjj in range(1, view+1):
#                     for iii in range(args.num_users):
#                         local_models[iii].centroids.data = copy.deepcopy(torch.tensor(cluster_centers[:,(jjj-1) * args.feature_dim :jjj * args.feature_dim])).cuda()

#             x_ind = 0
#             for nu in range(args.num_users*view):
#                 y_ind = x_ind + len(dataset.user_data[nu % args.num_users])
#                 local_train(nu, local_models[nu], p=p_f[x_ind: y_ind], pretrain=False)
#                 x_ind = y_ind
#                 if (nu + 1) % args.num_users == 0:
#                     x_ind = 0


        # # 写入txt文件
        # acc_name = "save/4.txt"
        # with open(acc_name, "a+") as f:
        #     f.write('\r\n')
        #     f.write('\r\naccs：')
        #     f.write(str(accs))
        #     f.write('\r\nnmis：')
        #     f.write(str(nmis))
        #     f.write('\r\naris：')
        #     f.write(str(aris))
        #     f.write('\r\n********************************************************************************')
