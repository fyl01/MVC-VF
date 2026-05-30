import numpy as np
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

nmi = normalized_mutual_info_score
ari = adjusted_rand_score


from scipy.optimize import linear_sum_assignment as linear_assignment
import numpy as np

def acc(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    
    # 使用 scipy 的函数代替
    row_ind, col_ind = linear_assignment(w.max() - w)
    
    # 这里的求和逻辑也需要对应调整
    return sum([w[row_ind[i], col_ind[i]] for i in range(len(row_ind))]) * 1.0 / y_pred.size


def test(y_true, y_pred):
    acc_ = acc(y_true, y_pred)
    nmi_ = nmi(y_true, y_pred)
    ari_ = ari(y_true, y_pred)
    print("ACC:%.4f, NMI:%.4f, ARI:%.4f" % (acc_, nmi_, ari_))
    return acc_, nmi_, ari_
