import torch
import numpy as np
import os
import argparse 
import collections
from utils.datasets import load_data
from config import get_config
from models.FIMCFG import FIMCFG
from utils.util import get_logger, setup_seed, get_device
from utils.std_utils import cal_std
from utils.evaluation import evaluation

# 解决 threadpoolctl 报错
os.environ["THREADPOOLCTL_SKIP_INCOMPATIBLE_LIBS"] = "True"

def main():
    # 1. 设置命令行参数解析
    parser = argparse.ArgumentParser(description='Federated Multi-view Clustering')
    parser.add_argument('--flag', type=int, default=0, help='Dataset index (0:100Leaves, 1:Cifar10, 2:Cora, etc.)')
    parser.add_argument('--gpu', type=str, default='0', help='GPU id to use')
    args = parser.parse_args()

    # 2. 设置环境与设备
    # 注意：在调用 get_device 之前设置 CUDA_VISIBLE_DEVICES
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = get_device()
    
    # 3. 获取配置并强制设为纵向联邦场景（缺失率为0）
    config = get_config(args.flag)
    config['missing_rate'] = 0 
    
    # 4. 初始化 Logger (此时调用的是你修改后只负责打印的 get_logger)
    logger, _ = get_logger(config)
    logger.info(f'Starting Vertical FL Task on {config["dataset"]} (Flag: {args.flag})')

    # 5. 加载数据
    X_list, Y_list = load_data(config, train_dir=True)
    
    N = X_list[0].shape[0]
    V = len(X_list)
    config['view_num'] = V # 自动修正视图数量
    
    # 6. 准备纵向场景的 Tensor
    # 纵向场景下 mask 是全 1 的，表示每个样本在每个视图都存在
    mask = np.ones((N, V))
    X_list_tensor = [torch.from_numpy(x).float().to(device) for x in X_list]
    mask_tensor = torch.from_numpy(mask).long().to(device)

    # 存储多次实验的指标用于计算均值和标准差
    fold_acc, fold_nmi, fold_ari = [], [], []
    accumulated_metrics = collections.defaultdict(list)

    # 7. 运行多次实验（如 42-46 共 5 次）
    for data_seed in range(8,9):
        setup_seed(data_seed)
        logger.info(f'--- Running Seed {data_seed} ---')
        
        # 初始化模型
        model = FIMCFG(config)
        model.to(device)
        
        # 执行训练
        # run_train 内部会调用 evaluation 并打印每轮结果
        acc, nmi, ari = model.run_train(
            X_train_list=X_list_tensor, 
            Y_list=Y_list, 
            mask=mask_tensor, 
            logger=logger,
            accumulated_metrics=accumulated_metrics, 
            device=device
        )

        fold_acc.append(acc)
        fold_nmi.append(nmi)
        fold_ari.append(ari)

    # 8. 打印最终的平均值和标准差
    logger.info('------------------- Final Results -------------------')
    cal_std(logger, fold_acc, fold_nmi, fold_ari)

if __name__ == '__main__':
    main()