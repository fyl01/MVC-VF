import os
import random
import sys
import numpy as np
import scipy.io as sio
import torch
from scipy import sparse
import math
from utils.util import *
from sklearn import preprocessing
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.utils import shuffle

import os
import sys
import numpy as np
import scipy.io as sio
import torch
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler

def load_data(config, train_dir=True):
    data_name = config['dataset']
    X_list = []
    Y_list = []
    
    # 获取数据存放的绝对路径
    main_dir = sys.path[0]
    if train_dir:
        # 假设数据在项目根目录的 data 文件夹下
        data_path = os.path.join(main_dir, 'data') 
    else:
        data_path = os.path.join(main_dir, 'data')

    scaler = MinMaxScaler()
    prefix = "../data/" 
    # --- 1. 原有数据集 ---
    if data_name in ['BDGP']:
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


    # --- 6. 100Leaves (原代码保留) ---
    elif data_name == '100Leaves':
        mat = sio.loadmat(os.path.join(data_path, '100leaves.mat'))
        for X in mat['X'][0]:
            X_list.append(scaler.fit_transform(X.astype('float32')))
        Y_list.append(mat['Y'].squeeze().astype('int'))

    if len(X_list) == 0:
        raise ValueError(f"Dataset {data_name} not found or load failed.")

    return X_list, Y_list


def next_batch(h1,h2,batch_size):
    """generate next batch of data without the label"""
    tot=h1.shape[0]
    total=math.ceil(tot/batch_size)-1
    if tot%batch_size==0:
        total+=1

    for i in range(int(total)):
        start_idx=i*batch_size
        end_idx=min((i+1)*batch_size,tot)
        batch_h1=h1[start_idx:end_idx,...]
        batch_h2=h2[start_idx:end_idx,...]
        yield batch_h1,batch_h2,(i+1)




