import numpy as np
import scipy.io as sio
from sklearn import preprocessing
min_max_scaler = preprocessing.MinMaxScaler()
from ClusteringTest import test
from sklearn.preprocessing import MinMaxScaler


# def load_data(config):
#     """
#        Load multi-view data, different datasets may need different data pre-processing methods,
#        e.g., normalization, regularization, cleaning labels to [0, 1, 2 ... K-1], etc.
#     """
#     data_name = config['dataset']
#     X_list = []
#     Y_list = []

#     if data_name in ['DIGIT']:
#         mat = sio.loadmat("../data/DIGIT2V_N.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y)
#     elif data_name in ['NoisyDIGIT']:
#         mat = sio.loadmat("../data/DIGIT2V_N.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         X_list.append(mat['X3'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y)
#     elif data_name in ['Amazon']:
#         mat = sio.loadmat("../data/Amazon3V_N.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         X_list.append(mat['X3'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y)
#     elif data_name in ['NoisyAmazon']:
#         mat = sio.loadmat("../data/Amazon3V_N.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         X_list.append(mat['X3'].astype('float32'))
#         X_list.append(mat['X4'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y)
#     elif data_name in ['COIL']:
#         mat = sio.loadmat("../data/COIL3V_N.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         X_list.append(mat['X3'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y)
#     elif data_name in ['NoisyCOIL']:
#         mat = sio.loadmat("../data/COIL3V_N.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         X_list.append(mat['X3'].astype('float32'))
#         X_list.append(mat['X4'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y)
#     elif data_name in ['BDGP']:
#         mat = sio.loadmat("../data/BDGP.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y)
#     elif data_name in ['NoisyBDGP']:
#         mat = sio.loadmat("../data/BDGP2V_N.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         X_list.append(mat['X3'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y)
#     elif data_name in ['DHA']:
#         mat = sio.loadmat("../data/DHA.mat")
#         X_list.append(min_max_scaler.fit_transform(mat['X1'].astype('float32')))
#         X_list.append(min_max_scaler.fit_transform(mat['X2'].astype('float32')))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y)
#     elif data_name in ['Caltech-6V']:
#         mat = sio.loadmat("../data/Caltech.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         X_list.append(min_max_scaler.fit_transform(mat['X3'].astype('float32')))
#         X_list.append(mat['X4'].astype('float32'))
#         X_list.append(mat['X5'].astype('float32'))
#         X_list.append(mat['X6'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         # print(y[0:100])       # 7 class labels are [6  2  3  3  4  1  4  95  6  2  4  2  4  1  4  6  0 ...]
#         for i in range(len(y)):
#             if y[i] == 95:
#                 y[i] = 5        # cleaning labels to [0, 1, 2 ... K-1] for visualization
#         Y_list.append(y)
#         # print(y[0:100])
#     elif data_name in ['RGB-D']:
#         mat = sio.loadmat("../data/RGB-D.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y)
#     elif data_name in ['YoutubeVideo']:
#         mat = sio.loadmat("../data/Video-3V.mat")
#         X_list.append(mat['X1'].astype('float32'))
#         X_list.append(mat['X2'].astype('float32'))
#         X_list.append(mat['X3'].astype('float32'))
#         y = np.squeeze(mat['Y']).astype('int')
#         Y_list.append(y - 1)    # cleaning labels to [0, 1, 2 ... K-1] for visualization

#     return X_list, Y_list


def load_data(config):
    """
       Load multi-view data. Optimized for vFL (aligned samples).
    """
    data_name = config['dataset']
    X_list = []
    Y_list = []
    prefix = "../data/" 
    scaler = MinMaxScaler()

    # --- 原有数据集 ---
    if data_name in ['DIGIT']:
        mat = sio.loadmat(prefix + "DIGIT2V_N.mat")
        X_list.extend([mat['X1'].astype('float32'), mat['X2'].astype('float32')])
        Y_list.append(np.squeeze(mat['Y']).astype('int'))
    
    elif data_name in ['BDGP']:
        mat = sio.loadmat(prefix + "BDGP.mat")
        X_list.extend([mat['X1'].astype('float32'), mat['X2'].astype('float32')])
        Y_list.append(np.squeeze(mat['Y']).astype('int'))

    elif data_name in ['NoisyBDGP']:
        mat = sio.loadmat("../data/BDGP2V_N.mat")
        X_list.append(mat['X1'].astype('float32'))
        X_list.append(mat['X2'].astype('float32'))
        X_list.append(mat['X3'].astype('float32'))
        y = np.squeeze(mat['Y']).astype('int')
        Y_list.append(y)

    # --- 新增数据集：Cora ---
    elif data_name in ['Cora']:
        mat = sio.loadmat(prefix + "Cora.mat")
        X_list.append(mat['coracites'].astype('float32'))
        X_list.append(mat['coracontent'].astype('float32'))
        X_list.append(mat['corainbound'].astype('float32'))
        X_list.append(mat['coraoutbound'].astype('float32').transpose())
        Y_list.append(np.squeeze(mat['y']).astype('int'))

    # --- 新增数据集：cifar10 ---
    elif data_name in ['Cifar10']:
        mat = sio.loadmat(prefix + "cifar10.mat") # 假设文件名为 cifar10.mat
        data = mat['data']
        # 按照你提供的逻辑：T转置并归一化
        x1 = scaler.fit_transform(data[0][0].astype(np.float32).T)
        x2 = scaler.fit_transform(data[1][0].astype(np.float32).T)
        x3 = scaler.fit_transform(data[2][0].astype(np.float32).T)
        X_list.extend([x1, x2, x3])
        # 标签处理：从1-10变为0-9
        y = mat['truelabel'][0][0].transpose().astype(np.int32).reshape(-1) - 1
        Y_list.append(y)

    # --- 新增数据集：Wiki ---
    elif data_name in ['Wiki']:
        mat = sio.loadmat(prefix + "Wiki_fea.mat")
        X = mat['X']
        X_list.append(X[0,0].astype(np.float32))
        X_list.append(X[1,0].astype(np.float32))
        Y_list.append(np.squeeze(mat['Y']).astype('int'))

    # --- 新增数据集：NoisyWiki ---
    elif data_name in ['Noisywiki']:
        mat = sio.loadmat(prefix + "NoisyWiki.mat") # 假设噪声版也从这个读或对应文件
        X = mat['X']
        X_list.append(X[0,0].astype(np.float32))
        X_list.append(X[1,0].astype(np.float32))
        X_list.append(X[2,0].astype(np.float32)) # 增加噪声视图
        Y_list.append(np.squeeze(mat['Y']).astype('int'))

    # --- 新增数据集：Caltech-5V ---
    elif data_name in ['Caltech-5V']:
        mat = sio.loadmat(prefix + "Caltech-5V.mat")
        # 按照 Caltech_5 类中的映射顺序加载
        X_list.append(scaler.fit_transform(mat['X1'].astype(np.float32)))
        X_list.append(scaler.fit_transform(mat['X2'].astype(np.float32)))
        X_list.append(scaler.fit_transform(mat['X5'].astype(np.float32)))
        X_list.append(scaler.fit_transform(mat['X4'].astype(np.float32)))
        X_list.append(scaler.fit_transform(mat['X3'].astype(np.float32)))
        y = mat['Y'].transpose().astype(np.int32).reshape(-1)
        Y_list.append(y)

    # --- 新增数据集：NoisyCaltech ---
    elif data_name in ['Noisycaltech']:
        mat = sio.loadmat(prefix + "NoisyCaltech.mat") # 假设内含 noise_view
        X_list.append(scaler.fit_transform(mat['X1'].astype(np.float32)))
        X_list.append(scaler.fit_transform(mat['X2'].astype(np.float32)))
        X_list.append(scaler.fit_transform(mat['X3'].astype(np.float32)))
        X_list.append(scaler.fit_transform(mat['X4'].astype(np.float32)))
        X_list.append(scaler.fit_transform(mat['X5'].astype(np.float32)))
        X_list.append(scaler.fit_transform(mat['noise_view'].astype(np.float32)))
        y = mat['Y'].transpose().astype(np.int32).reshape(-1)
        Y_list.append(y)

    # --- 兼容原本的其他数据集 ---
    elif data_name in ['DHA']:
        mat = sio.loadmat(prefix + "DHA.mat")
        X_list.append(min_max_scaler.fit_transform(mat['X1'].astype('float32')))
        X_list.append(min_max_scaler.fit_transform(mat['X2'].astype('float32')))
        Y_list.append(np.squeeze(mat['Y']).astype('int'))

    return X_list, Y_list