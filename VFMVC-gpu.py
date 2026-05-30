import torch
from my_network import AutoEncoder
from torch.utils.data import DataLoader
import argparse
import random
import copy
from dataloader import load_data, DatasetSplit
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, accuracy_score
import numpy as np

# ================= 参数 =================
parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', default='Cora')
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--weight_decay", default=0.)
parser.add_argument("--mse_epochs", type=int, default=500)
parser.add_argument("--main_epochs", type=int, default=5000)
parser.add_argument("--feature_dim", default=10)
parser.add_argument("--interval_epoch", type=int, default=500)
parser.add_argument("--batch_size", type=int, default=500)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument("--we", type=int, default=0)
parser.add_argument("--p", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--alpha", type=float, default=0.1)
args = parser.parse_args()

device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
print("device:", device)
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

# ================= 工具函数 =================
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def kmeans_gpu(x, num_clusters, num_iters=20):
    """
    纯 PyTorch GPU KMeans
    x: [N, D] (GPU tensor)
    """
    N, D = x.shape

    # 随机初始化中心
    indices = torch.randperm(N)[:num_clusters]
    centers = x[indices]

    for _ in range(num_iters):
        # 计算距离
        distances = torch.cdist(x, centers)  # [N, K]

        # 分配类别
        labels = torch.argmin(distances, dim=1)

        # 更新中心
        new_centers = []
        for k in range(num_clusters):
            if (labels == k).sum() > 0:
                new_centers.append(x[labels == k].mean(dim=0))
            else:
                new_centers.append(centers[k])
        centers = torch.stack(new_centers)

    return labels.detach().cpu().numpy(), centers

def js_divergence(p, q):
    m = 0.5 * (p + q)
    return 0.5 * (
        F.kl_div(p.log(), m, reduction='none').sum(dim=1) +
        F.kl_div(q.log(), m, reduction='none').sum(dim=1)
    )

def compute_acc(y_pred, y_true):
    y_true = y_true.astype(np.int64)
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(len(y_pred)):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    return sum(w[i, j] for i, j in zip(*ind)) / len(y_pred)




# ================= 训练 =================
def local_train(nu, model, loader, p=None, pretrain=True):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    mse = torch.nn.MSELoss()

    for _ in range(args.mse_epochs if pretrain else 1):
        c = 0
        for xs, _ in loader:
            xs = xs.to(device)
            zs, xr, q = model(xs)

            loss = mse(xs, xr)

            if not pretrain:
                qs = q.shape[0]
                p_slice = p[c * qs:(c + 1) * qs]
                loss += args.alpha * F.kl_div(F.log_softmax(q, dim=1),
                                 F.softmax(p_slice, dim=1),
                                 reduction='batchmean')
                c += 1

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # ====== KMeans初始化 ======
    if pretrain:
        zs_all, ys_all = [], []
        for xs, ys in loader:
            xs = xs.to(device)
            zs, _, _ = model(xs)
            zs_all.append(zs)
            ys_all.append(ys)

        zs_all = torch.cat(zs_all)
        ys_all = torch.cat(ys_all)

        labels, centers = kmeans_gpu(zs_all, class_num)
        acc = compute_acc(labels, ys_all.cpu().numpy())
        print(f"Client {nu} ACC:", acc)

        model.centroids.data = centers

# ================= valid =================
def valid(models, loaders):
    local_zs, local_qs, local_ys = [], [], []

    for i in range(len(models)):
        zs_all, qs_all, ys_all = [], [], []
        for xs, ys in loaders[i]:
            xs = xs.to(device)
            zs, _, qs = models[i](xs)
            zs_all.append(zs)
            qs_all.append(qs)
            ys_all.append(ys)

        local_zs.append(torch.cat(zs_all))
        local_qs.append(torch.cat(qs_all))
        local_ys.append(torch.cat(ys_all))

    # ===== 原始拼接 =====
    global_z = torch.cat(local_zs, dim=1)
    labels, _ = kmeans_gpu(global_z, class_num)
    y_true = local_ys[0].view(-1).cpu().numpy()

    print("Concat ACC:", compute_acc(labels, y_true))

    # ===== 视图权重 =====
    stability, consistency = [], []

    for v in range(len(models)):
        q = local_qs[v]
        conf = q.max(dim=1)[0].mean()
        ent = -(q * torch.log(q + 1e-8)).sum(dim=1).mean()
        stability.append((conf / (1 + ent)).item())

    for v in range(len(models)):
        cons = 0
        for u in range(len(models)):
            if u != v:
                js = js_divergence(local_qs[v], local_qs[u])
                cons += (1 - js.mean().item())
        consistency.append(cons / (len(models) - 1))

    stability = torch.tensor(stability, device=device)
    consistency = torch.tensor(consistency, device=device)

    score = args.p * stability + (1 - args.p) * consistency
    weights = torch.softmax(score, dim=0)

    print("view weights:", weights.cpu().numpy())

    # ===== 加权拼接 =====
    weighted = [local_zs[i] * weights[i] * len(models) for i in range(len(models))]
    global_z = torch.cat(weighted, dim=1)

    labels, centers = kmeans_gpu(global_z, class_num)

    acc = compute_acc(labels, y_true)
    nmi = normalized_mutual_info_score(y_true, labels)
    ari = adjusted_rand_score(y_true, labels)

    print(f"Weighted ACC:{acc:.4f} NMI:{nmi:.4f} ARI:{ari:.4f}")

    centers = centers.to(device)
    s = 1.0 / (1.0 + torch.sum((global_z.unsqueeze(1) - centers) ** 2, dim=2))
    s = (s.t() / s.sum(1)).t()
    p = s ** 2 / s.sum(0)
    p = (p.t() / p.sum(1)).t()

    return p.detach().clone()

# ================= 主函数 =================
if __name__ == '__main__':
    # setup_seed(seed)

    dataset, dims, view, data_size, class_num = load_data(args.dataset)

    loaders = []
    for i in range(view):
        loaders.append(DataLoader(
            DatasetSplit(dataset.views[i], dataset.y,
                         np.arange(dataset.num_samples), dims[i]),
            batch_size=args.batch_size, shuffle=False
        ))

    models = [AutoEncoder(class_num, args.feature_dim, dims[i]).to(device)
              for i in range(view)]

    print("Start Training")

    # ===== 预训练 =====
    for i in range(view):
        local_train(i, models[i], loaders[i], pretrain=True)

    # ===== warmup =====
    for _ in range(args.we):
        for i in range(view):
            local_train(i, models[i], loaders[i], pretrain=True)

    # ===== 主训练 =====
    for epoch in range(args.main_epochs):
        if epoch % args.interval_epoch == 0:
            p = valid(models, loaders)

        for i in range(view):
            local_train(i, models[i], loaders[i], p=p, pretrain=False)