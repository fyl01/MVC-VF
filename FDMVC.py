import torch
from my_network import Network, myNet, Net_linear
from torch.utils.data import Dataset, DataLoader
import numpy as np
import argparse
import random
import copy
from loss import Loss
from dataloader import load_data, DatasetSplit
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import cosine_similarity
import time
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, accuracy_score

parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', default='BDGP')
parser.add_argument("--learning_rate", default=0.001)
parser.add_argument("--weight_decay", default=0.)
parser.add_argument("--mse_epochs", default=500)  # 原500
parser.add_argument("--main_epochs", default=1000)  # 原10000
parser.add_argument("--feature_dim", default=10)
parser.add_argument("--num_users", default=10)
parser.add_argument("--Dirichlet_alpha", default=0.1)
parser.add_argument("--alpha", default=0.1)
parser.add_argument("--interval_epoch", default=500)
parser.add_argument("--batch_size", default=256)

args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# torch.cuda.set_device(0)

# The code has been optimized.
# The seed was fixed for the performance reproduction, which was higher than the values shown in the paper.
if args.dataset == "MNIST-USPS":
    seed = 10
if args.dataset == "Youtube":
    seed = 10
if args.dataset == "BDGP":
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
if args.dataset == "Fashion":
    seed = 10

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def add_noise(model, epsilon = 1000):
    for param in model.parameters():
        noise = torch.tensor(np.random.laplace(0, 1/epsilon, size=param.shape)).cuda()
        param.data += noise
        param.data =  param.data
    return model


def local_train(nu, model, p = None, pretrain = True):
    model.train()
    local_epochs = args.mse_epochs if pretrain else 1
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    for pre_epoch in range(local_epochs):
        tot_loss = 0.
        c = 0     # 计数器count
        for batch_idx, (xs, ys) in enumerate(data_loader_list[nu]):  # nu在遍历pretrain的循环中被定义
            xs = xs.to(device)
            optimizer.zero_grad()
            _, xrs, q = model(xs)
            mseloss = criterion(xs, xrs)
            if not pretrain:
                qs = q.shape[0]     # qs = batch_size
                p_slice = p[c * qs: (c + 1) * qs, :].clone().detach()
                kl_loss = F.kl_div(F.log_softmax(q, dim=1), F.softmax(p_slice, dim=1), reduction='batchmean')
                c += 1
            else:
                kl_loss = torch.tensor(0.)
            loss = mseloss + args.alpha * kl_loss
            loss.backward()
            optimizer.step()
            tot_loss += loss.item()
    # 如果是预训练阶段，那么结束后需要kmeans初始化聚类层
    if pretrain:
        zs_list = []
        ys_list = []
        for batch_idx, (xs, ys) in enumerate(data_loader_list[nu]):
            xs = xs.to(device)
            zs, xrs, qs = model(xs)
            zs_list.append(zs)
            ys_list.append(ys)
        zs_list = torch.cat(zs_list, dim=0)
        ys_list = torch.cat(ys_list, dim=0)
        kmeans = KMeans(n_clusters=class_num, n_init=100)
        kmeans.fit(zs_list.detach().cpu().numpy())
        labels = kmeans.predict(zs_list.detach().cpu().numpy())
        silhouette_avg = silhouette_score(zs_list.detach().cpu().numpy(), labels)    # 轮廓系数[-1,1] 越接近1则说明聚类效果越好
        print('客户端kmeans的acc', compute_acc(labels, ys_list.detach().cpu().numpy()))
        cluster_centers = kmeans.cluster_centers_
        model.centroids.data = copy.deepcopy(torch.tensor(cluster_centers)).cuda()
        return silhouette_avg

def valid(valid_model_list, valid_dataset_list):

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

        local_zs.append(torch.cat(zs_list, dim=0))   # 把所有客户端的样本都堆叠起来
        local_ys.append(torch.cat(ys_list, dim=0))
        local_qs.append(torch.cat(qs_list, dim=0))
    # print(len(local_zs), len(local_ys), len(local_qs))  # 客户端数

    # match
    for vi in range(1, view):
        for i in range(step):
            idx = match(((local_qs[i].argmax(dim=1).detach().cpu().numpy())),np.array((local_qs[vi * step + i]).argmax(dim=1).detach().cpu().numpy()))
            local_qs[vi * step + i] = local_qs[vi * step + i][:, idx]   # ?

    # 视图配对
    for st in range(step):
        for v1 in range(1, view):
            local_zs[st] = torch.cat(( local_zs[st],   local_zs[st + v1 * step]), dim=1)
            local_qs[st] = ( view_weight[0]*local_qs[st] + view_weight[1]*local_qs[st + v1 * step])

    global_zs = torch.cat(local_zs[0:step], dim=0)
    global_ys = torch.cat(local_ys[0:step], dim=0)
    global_qs = torch.cat(local_qs[0:step], dim=0)

    total_pred = np.argmax(np.array(global_qs.cpu().detach().numpy()), axis=1)
    kmeans = KMeans(n_clusters=class_num, n_init=100)
    kmeans.fit(global_zs.detach().cpu().numpy())
    # labels = kmeans.predict(global_zs.detach().cpu().numpy())
    # print('服务器kmeans的acc', compute_acc(labels, global_ys.detach().cpu().numpy()))
    cluster_centers = kmeans.cluster_centers_
    p_f, _ = make_ps(global_zs, torch.tensor(cluster_centers).cuda())   # soft labels
    test_acc = compute_acc(global_ys.detach().numpy(), total_pred)
    test_nmi = normalized_mutual_info_score(global_ys.detach().numpy(), total_pred)
    test_ari = adjusted_rand_score(global_ys.detach().numpy(), total_pred)
    test_pur = purity(global_ys.detach().numpy(), total_pred)
    accs.append(test_acc)
    nmis.append(test_nmi)
    aris.append(test_ari)
    purs.append(test_pur)
    print('total test acc', test_acc)
    print('total test nmi', test_nmi)
    print('total test ari', test_ari)
    print('total test pur', test_pur)
    print('*' * 50)
    return p_f

def compute_acc(y_pred, y_true):
    assert y_pred.size == y_true.size
    D = class_num
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):  # 5000
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    return sum([w[i, j] for i, j in zip(ind[0], ind[1])]) * 1.0 / y_pred.size

def match(y_pred, y_true):
    assert y_pred.size == y_true.size
    D = class_num
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):  # 5000
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    print(ind[0], ind[1])
    return ind[1]        # 返回最优的列索引数组，即表示预测标签到真实标签的匹配关系
# 1 0
def purity(y_true, y_pred):
    y_voted_labels = np.zeros(y_true.shape)
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true == labels[k]] = ordered_labels[k]
    labels = np.unique(y_true)
    bins = np.concatenate((labels, [np.max(labels)+1]), axis=0)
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


def make_ps(x, centroids):     # 计算数据点 x 与聚类中心 centroids 之间的概率分布
    s = 1.0 / (1.0 + torch.sum(torch.pow(x.unsqueeze(1) - centroids, 2), 2))
    s = (s.t() / torch.sum(s, 1)).t()
    p = s ** 2 / s.sum(0)
    return (p.t() / p.sum(1)).t(), s     # 数据格式为(N, K)，N是x样本数，K是聚类中心数


def target_distribution(q):
    weight = q ** 2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()


if __name__ == '__main__':
    # 准备数据集
    dataset, dims, view, data_size, class_num = load_data(args.dataset, args.num_users, args.Dirichlet_alpha)
    print(dataset.user_data)
    n = 0
    for i in range(5):
        n+=len(dataset.user_data[i])
        print(len(dataset.user_data[i]))
    print(n)

    data_loader_list = []  # 各个客户端的迭代器

    assert args.num_users % view == 0, "param error"

    step = args.num_users // view

    # 构造各个客户端的迭代器
    for i in range(1, view + 1):
        for j in range(step):
            data_loader = DataLoader(DatasetSplit(getattr(dataset, 'V' + str(i)), dataset.Y, dataset.user_data[j], dims[i - 1]),  batch_size=args.batch_size, shuffle=False)
            data_loader_list.append(copy.deepcopy(data_loader))


    T = 1  # 重复实验次数

    for i in range(T):

        accs = []
        nmis = []
        purs = []
        aris = []
        local_models = []  # 各个客户端的模型
        sil_list = []
        print('Start Training')
        setup_seed(seed)

        # 构造各个客户端的初始模型
        for vi in range(view):
            for _ in range(step):
                local_models.append(copy.deepcopy(Net_linear(class_num, args.feature_dim, dims[vi]).to(device)))

        # 预训练
        for nu in range(args.num_users):
            sil = local_train(nu, local_models[nu], pretrain=True)
            sil_list.append(sil)     # 未加噪的每个客户端的聚类轮廓系数
            local_models[(nu + 1) %  step + (nu // step) * step] = copy.deepcopy(add_noise(local_models[nu]))    # ?

        # 补充训练（在加了噪声后的模型是继续训练？）
        for vi in range(view):
            local_train(step * vi, local_models[step*vi], pretrain=True)

        # 0.2 0.4 0.6 0.8 1.0 1.2 1.4
        a = 1.0 / 0.2
        normalized_result = np.exp(a * np.array(sil_list)) / np.sum(np.exp(a * np.array(sil_list)))   # 将轮廓系数标准化softmax
        view_weight = []
        for vi in range(view):
            view_weight.append( sum(normalized_result[vi * step: (vi+1) * step])  )

        print('@', view_weight)

        # 正式训练
        for me in range(args.main_epochs):
            if me % args.interval_epoch == 0 or me == 0:
                p_f = valid(local_models, data_loader_list)
            x_ind = 0
            for nu in range(args.num_users):
                y_ind = x_ind + len(dataset.user_data[nu % step])
                local_train(nu, local_models[nu], p=p_f[x_ind: y_ind], pretrain=False)
                local_models[(nu + 1) %  step + (nu // step) * step] = copy.deepcopy((local_models[nu]))
                x_ind = y_ind
                if (nu + 1) % step == 0:
                    x_ind = 0

        # 写入txt文件
        acc_name = "save/1.txt"
        with open(acc_name, "a+") as f:
            f.write('\r\n')
            f.write('\r\naccs：')
            f.write(str(accs))
            f.write('\r\nnmis：')
            f.write(str(nmis))
            f.write('\r\npurs：')
            f.write(str(purs))
            f.write('\r\naris：')
            f.write(str(aris))
            f.write('\r\n********************************************************************************')

