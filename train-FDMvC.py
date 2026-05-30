import torch
from my_network import Network, myNet, Net_linear
from torch.utils.data import Dataset, DataLoader
import argparse
import random
import copy
from dataloader import load_data, DatasetSplit
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
import time
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, accuracy_score
import matplotlib
matplotlib.use('Agg')  # 选择一个合适的后端，例如Agg
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
from matplotlib.font_manager import FontProperties
plt.rcParams["font.family"] = "Times New Roman"

# yongle meiyong

# MNIST-USPS
# BDGP
# CCV
# Fashion
# Caltech-2V
# Caltech-3V
# Caltech-4V
# Caltech-5V
parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', default='BDGP')
parser.add_argument("--learning_rate", default=0.001)
parser.add_argument("--weight_decay", default=0.0001)
parser.add_argument("--mse_epochs", default=5)
parser.add_argument("--main_epochs", default=10000)
parser.add_argument("--feature_dim", default=10)
parser.add_argument("--num_users", default=2)
parser.add_argument("--Dirichlet_alpha", default=99999)
parser.add_argument("--alpha", default=0.1)
parser.add_argument("--interval_epoch", default=300)
parser.add_argument("--batch_size", default=2500)


args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.set_device(0)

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

def add_noise(model, epsilon = 500):
    for param in model.parameters():
        noise = torch.tensor(np.random.laplace(0, 1/epsilon, size=param.shape)).cuda()
        param.data += noise
        param.data = param.data
    return model


def local_train(nu, model, p = None, pretrain = True):
    model.train()
    local_epochs = args.mse_epochs if pretrain else 1
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    for pre_epoch in range(local_epochs):
        tot_loss = 0.
        c = 0
        for batch_idx, (xs, ys) in enumerate(data_loader_list[nu]):  # nu在遍历pretrain的循环中被定义，
            xs = xs.to(device)
            optimizer.zero_grad()
            _, xrs, q = model(xs)
            mseloss = criterion(xs, xrs)
            if not pretrain:
                qs = q.shape[0]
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
        cluster_centers = kmeans.cluster_centers_
        model.centroids.data = copy.deepcopy(torch.tensor(cluster_centers)).cuda()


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
        local_zs.append(torch.cat(zs_list, dim=0))
        local_ys.append(torch.cat(ys_list, dim=0))
        local_qs.append(torch.cat(qs_list, dim=0))

    # match
    for vi in range(1, view):
        for i in range(step):
            idx = match(((local_qs[i].argmax(dim=1).detach().cpu().numpy())),np.array((local_qs[vi * step + i]).argmax(dim=1).detach().cpu().numpy()))
            local_qs[vi * step + i] = local_qs[vi * step + i][:, idx]

    # 视图配对
    for st in range(step):
        for v1 in range(1, view):
            local_zs[st] = torch.cat(( local_zs[st],   local_zs[st + v1 * step]), dim=1)
            local_qs[st] = ( local_qs[st] + local_qs[st + v1 * step])

    global_zs = torch.cat(local_zs[0:step], dim=0)
    global_ys = torch.cat(local_ys[0:step], dim=0)
    global_qs = torch.cat(local_qs[0:step], dim=0)

    total_pred = np.argmax(np.array(global_qs.cpu().detach().numpy()), axis=1)
    kmeans = KMeans(n_clusters=class_num, n_init=100)
    kmeans.fit(global_zs.detach().cpu().numpy())
    labels = kmeans.predict(global_zs.detach().cpu().numpy())
    print('服务器kmeans的acc', compute_acc(labels, global_ys.detach().cpu().numpy()))
    cluster_centers = kmeans.cluster_centers_
    p_f, _ = make_ps(global_zs, torch.tensor(cluster_centers).cuda())
    print('@', p_f.shape)
    exit()
    # Non-IID ($β = 1.0$)
    # TSNE_PLOT(global_zs.detach().cpu().numpy(), global_ys.detach().numpy(), 'Caltech-2V, IID')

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
    return ind[1]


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
    dataset, dims, view, data_size, class_num = load_data(args.dataset, args.num_users, args.Dirichlet_alpha)

    data_loader_list = []  # 各个客户端的迭代器

    assert args.num_users % view == 0, "param error"

    step = args.num_users // view

    # 构造各个客户端的迭代器
    for i in range(1, view + 1):
        for j in range(step):
            data_loader = DataLoader(DatasetSplit(getattr(dataset, 'V' + str(i)), dataset.Y, dataset.user_data[j], dims[i - 1]),
                                     batch_size=args.batch_size, shuffle=False)
            data_loader_list.append(copy.deepcopy(data_loader))


    T = 10  # 重复实验次数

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
            local_train(nu, local_models[nu], pretrain=True)

        # 正式训练
        for me in range(args.main_epochs):
            if me % args.interval_epoch == 0 or me == 0:
                p_f = valid(local_models, data_loader_list)
            x_ind = 0
            for nu in range(args.num_users):
                y_ind = x_ind + len(dataset.user_data[nu % step])
                local_train(nu, local_models[nu], p=p_f[x_ind: y_ind], pretrain=False)
                if (nu + 1) % step == 0:
                    x_ind = 0

        # 写入txt文件
        # acc_name = "save/1.txt"
        # with open(acc_name, "a+") as f:
        #     f.write('\r\n')
        #     f.write('\r\naccs：')
        #     f.write(str(accs))
        #     f.write('\r\nnmis：')
        #     f.write(str(nmis))
        #     f.write('\r\npurs：')
        #     f.write(str(purs))
        #     f.write('\r\naris：')
        #     f.write(str(aris))
        #     f.write('\r\n********************************************************************************')

