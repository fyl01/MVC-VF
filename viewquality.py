import torch
import torch.nn.functional as F
import numpy as np

# 按照全局分布计算类内紧密度
def compute_compactness(Z, y_global, class_num):
    """
    Z: (N, d) local embedding for one view (torch.Tensor)
    y_global: (N,) global labels after global clustering (numpy or Tensor)
    class_num: K
    return: scalar R_t (class compactness)
    """
    Z = Z.detach().cpu().numpy()

    R_list = []
    for k in range(class_num):
        idx = (y_global == k)
        if idx.sum() == 0:
            continue

        cluster_points = Z[idx]     # (Nc, d)
        centroid = cluster_points.mean(axis=0, keepdims=True)
        dist = np.linalg.norm(cluster_points - centroid, axis=1).mean()
        R_list.append(dist)

    return float(np.mean(R_list))


# 按照本地分布计算类内紧密度
def intra_cluster_dist(Z, labels, centroids):   # 类内紧密度
    """
    Z: (N, d) embedding
    labels: (N,) 聚类标签
    centroids: (K, d) 聚类中心
    返回: 平均类内距离 (R_t)
    """
    unique_labels = torch.unique(labels)   # 返回labels中所有唯一的元素并排序
    distances = []

    for c in unique_labels:
        idx = (labels == c)
        cluster_points = Z[idx]  # (Nc, d)
        centroid = cluster_points.mean(dim=0, keepdim=True)  # (1, d)
        dist = torch.norm(cluster_points - centroid, p=2, dim=1).mean()

        # dist = torch.norm(cluster_points - centroids[c], p=2, dim=1).mean()
        distances.append(dist.item())

    return float(np.mean(distances))


def compute_conf(q_u):
    # ========== 计算无监督视图权重 ==========
    if isinstance(q_u, torch.Tensor):
        q_u = q_u.detach().cpu().numpy()

    conf = float(np.mean(np.max(q_u, axis=1)))
    return conf


def local_global_dist(P_local, P_global):
    """
    P_local: (N, K) 本地分布
    P_global: (N, K) 全局分布
    返回: D_t  [0,+)
    """
    kl = F.kl_div(P_global.log(), P_local, reduction='batchmean')
    return kl

def js_divergence(P_local, P_global, eps=1e-12):
    P_local = P_local.clamp(min=eps)
    P_global = P_global.clamp(min=eps)
    M = 0.5 * (P_local + P_global)

    kl1 = (P_local * (P_local.log() - M.log())).sum(dim=1)
    kl2 = (P_global * (P_global.log() - M.log())).sum(dim=1)

    return 0.5 * (kl1 + kl2).mean().item()

def compute_view_weight(R_t, D_t, gamma=0.5, epsilon=1e-6):
    return 1.0 / (R_t**gamma * D_t**(1 - gamma) + epsilon)

def entropy(P, eps=1e-12):
    """
    平均熵 H(P_local)
    P: (N, K)
    """
    H = - (P * (P + eps).log()).sum(dim=1)  # 每个样本的熵
    return H.mean().item()  # 平均熵


def view_quality(P_local, P_global):
    """
    返回 D_t（越大质量越差）
    """
    JS = js_divergence(P_local, P_global)
    H = entropy(P_local)

    D_t = JS * H

    return JS, H, D_t
def evaluate_view_quality(Z, labels, centroids, P_local, P_global, gamma=0.5):
    R_t = intra_cluster_dist(Z, labels, centroids)
    # D_t = local_global_dist(P_local, P_global)
    JS, H, D_t = view_quality(P_local, P_global)
    W_t = compute_view_weight(R_t, D_t, gamma)

    return JS.item(), H.item(), R_t.item(), D_t.item(), W_t.item()