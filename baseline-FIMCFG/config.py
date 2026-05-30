# config.py
data_dict = {
    0: 'BDGP',
    1: 'Cifar10',
    2: 'Cora',
    3: 'Wiki',
    4: 'Caltech-5V',
    5: 'NoisyBDGP',  # 对应你信息中的 BDGP2V_N
    6: 'Noisywiki',
    7: 'Noisycaltech'
}

def get_config(flag=0):
    data_name = data_dict[flag]
    
    # 1. 基础公共参数 (所有数据集共有)
    conf = dict(
        dataset=data_name,
        topk=10,
        missing_rate=0, 
        method='heat',
        o_dim=32,
        training=dict(lr=1e-4, epoch=200, communication=3, batch_size=128, 
                      lamb_re=1.0, lamb_re_f=0.1, lamb_kl=1.0)
    )

    # 2. 根据数据集信息填充特定参数
    if data_name == 'BDGP':
        # 维度 dims = [1750, 79], class = 5
        conf.update(n_clustering=5, view_num=2)
        dims_list = [[1750, 512, 32], [79, 64, 32]]
        conf['Autoencoder'] = dict(gatEncoder1=dims_list, gatEncoder2=dims_list)

    elif data_name == 'Cifar10':
        # 维度 dims = [512, 2048, 1024], class = 10
        conf.update(n_clustering=10, view_num=3, o_dim=64)
        dims_list = [[512, 256, 64], [2048, 512, 64], [1024, 256, 64]]
        conf['Autoencoder'] = dict(gatEncoder1=dims_list, gatEncoder2=dims_list)

    elif data_name == 'Cora':
        # 维度 dims = [2708, 1433, 2706, 2706], class = 7
        conf.update(n_clustering=7, view_num=4)
        dims_list = [[2708, 512, 32], [1433, 512, 32], [2706, 512, 32], [2706, 512, 32]]
        conf['Autoencoder'] = dict(gatEncoder1=dims_list, gatEncoder2=dims_list)

    elif data_name == 'Wiki':
        # 维度 dims = [128, 10], class = 10
        conf.update(n_clustering=10, view_num=2)
        dims_list = [[128, 64, 32], [10, 64, 32]]
        conf['Autoencoder'] = dict(gatEncoder1=dims_list, gatEncoder2=dims_list)

    elif data_name == 'Caltech-5V':
        # 维度 dims = [40, 254, 928, 512, 1984], class = 7
        conf.update(n_clustering=7, view_num=5)
        dims_list = [[40, 32, 32], [254, 128, 32], [928, 256, 32], [512, 128, 32], [1984, 512, 32]]
        conf['Autoencoder'] = dict(gatEncoder1=dims_list, gatEncoder2=dims_list)

    elif data_name == 'NoisyBDGP':
        # 维度 dims = [1750, 79, 10], class = 5
        conf.update(n_clustering=5, view_num=3)
        dims_list = [[1750, 512, 32], [79, 64, 32], [10, 32, 32]]
        conf['Autoencoder'] = dict(gatEncoder1=dims_list, gatEncoder2=dims_list)

    elif data_name == 'Noisywiki':
        # 维度 dims = [128, 10, 10], class = 10
        conf.update(n_clustering=10, view_num=3)
        dims_list = [[128, 64, 32], [10, 32, 32], [10, 32, 32]]
        conf['Autoencoder'] = dict(gatEncoder1=dims_list, gatEncoder2=dims_list)

    elif data_name == 'Noisycaltech':
        # 维度 dims = [40, 254, 928, 512, 1984, 50], class = 7
        conf.update(n_clustering=7, view_num=6)
        dims_list = [[40, 32, 32], [254, 128, 32], [928, 256, 32], [512, 128, 32], [1984, 512, 32], [50, 32, 32]]
        conf['Autoencoder'] = dict(gatEncoder1=dims_list, gatEncoder2=dims_list)
    
    else:
        raise ValueError(f"Dataset {data_name} not configured in get_config!")

    return conf