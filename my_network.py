import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.functional import normalize

class Encoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Encoder, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, 2000),
            nn.ReLU(),
            nn.Linear(2000, output_dim),
        )

    def forward(self, x):
        return self.layers(x)

class Decoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Decoder, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 2000),
            nn.ReLU(),
            nn.Linear(2000, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, output_dim)
        )

    def forward(self, x):
        return self.layers(x)

class AutoEncoder(nn.Module):
    def __init__(self, class_num, feature_dim, dim):
        super(AutoEncoder, self).__init__()
        self.encoder = Encoder(dim, feature_dim)
        self.decoder = Decoder(feature_dim, dim)
        self.centroids = Parameter(torch.Tensor(class_num, feature_dim))     # 聚类中心:大小为 (class_num, feature_dim) 的张量
        init.xavier_normal_(self.centroids)

        self.concat_centr = torch.Tensor(class_num, feature_dim)
        init.xavier_normal_(self.concat_centr)

    def forward(self, x):
        zs = self.encoder(x)
        dec_enf = self.decoder(zs)
        distances = torch.sum(torch.pow(zs.unsqueeze(1) - self.centroids, 2), 2)
        q = 1.0 / (1.0 + distances)
        q = (q.t() / torch.sum(q, 1)).t()   # 数据点属于每个聚类中心的概率分布 (batch_size, class_num)
        return zs, dec_enf, q


class ClusteringLayer(nn.Module):

    def __init__(self, n_clusters, n_z):
        super(ClusteringLayer, self).__init__()
        self.centroids = Parameter(torch.Tensor(n_clusters, n_z)) #大小为10*10

    def forward(self, x):
        '''
                假如x的维度是[2500, 99]，代表着2500个样本(一个batchsize)，映射后的维度是99
                而self.centroids = Parameter(torch.Tensor(n_clusters, n_z))，维度是[10, 99]
                可以看作10行，每行代表一个聚类中心，每行有99个列
                [2500, 99] - [10, 99] 报错，则x.unsqueeze(1)把它变成 [2500, 1, 99]
                注意这里x.unsqueeze(1)的参数是1，不能是0，否则报错
                随后，torch.pow(x.unsqueeze(1) - self.centroids, 2)，即 [128, 1, 99] - [10,99]
                由于维度不匹配，自动广播，使得二者维度相等
                即self.centroids变成[2500, 10, 99]；从原来的1行变成了2500行。多出来的2499行完全复制的第一行的数据
                x变成[2500, 10, 99]；即从原来的 [2500, 1, 99]变成 [2500, 10, 99]
                torch.pow(x.unsqueeze(0) - self.centroids, 2) 中的参数2表示平方运算；这一步的中间运算结果的维度是 [2500, 10, 99]
                随后，torch.sum(torch.pow(x.unsqueeze(1) - self.centroids, 2), 2)，表示求和，sum函数的参数2表示按照
                第三维度进行求和，即对于 [2500, 10, 99]的矩阵，逐行，将99所属的维度累加，结果得到[2500, 10]。这里注意参数一定是2
                后续q = 1.0 / (1.0 + torch.sum(torch.pow(x.unsqueeze(1) - self.centroids, 2), 2))就是简单的加减乘除
                到这一步，q的维度还是[2500, 10],即2500个样本(batchsize)，每个样本对应10个数据，即10类的概率
                随后进行归一化，q = (q.t() / torch.sum(q, 1)).t()
                torch.sum(q, 1) 因为需要对逐个样本归一化，因此要torch.sum(q, 1), 求和结果的维度是[2500]
                而q的维度是[2500, 10]，无法除以[2500],转置为[10, 2500]就可以除以[2500]
                这一步的目的是归一化：q变成[10, 2500]，每一列代表一个样本属于各类别的概率；而[2500]代表着2500个样本的累计概率
                由于被广播为[10, 2500]，因此复制了2490行。二者除法，对应元素相除即可
                得到的维度是[10, 2500]，最后转置成为[128, 10]
        '''
        q = 1.0 / (1.0 + torch.sum(torch.pow(x.unsqueeze(1) - self.centroids, 2), 2))
        q = (q.t() / torch.sum(q, 1)).t()
        return q



class Network(nn.Module):
    '''
    与原版相比，这里删去了关于对比学习的代码，只保留了encoder和decoder；
    forward方法中因此也只返回xrs和zs
    '''
    def __init__(self, view, input_size, feature_dim, class_num, device):
        # 我们的划分方式中，每个客户端的view = 1
        super(Network, self).__init__()
        self.encoders = []
        self.decoders = []
        self.cluster_layer = []
        for v in range(view):
            self.encoders.append(Encoder(input_size[v], feature_dim).to(device))
            self.decoders.append(Decoder(input_size[v], feature_dim).to(device))
            self.cluster_layer.append(ClusteringLayer(class_num, feature_dim).to(device))

        self.encoders = nn.ModuleList(self.encoders)
        self.decoders = nn.ModuleList(self.decoders)
        self.cluster_layer = nn.ModuleList(self.cluster_layer)

        self.view = view

    def forward(self, xs):

        xrs = []
        zs = []
        qs = []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            xr = self.decoders[v](z)
            q = self.cluster_layer[v](z)

            zs.append(z)
            xrs.append(xr)
            qs.append(q)
        return  xrs, zs, qs

    def forward_plot(self, xs):
        zs = []
        hs = []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            zs.append(z)
            h = self.feature_contrastive_module(z)
            hs.append(h)
        return zs, hs

    def forward_cluster(self, xs):
        qs = []
        preds = []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            q = self.label_contrastive_module(z)
            pred = torch.argmax(q, dim=1)
            qs.append(q)
            preds.append(pred)
        return qs, preds


class myNet(nn.Module):
    def __init__(self, class_num, feature_dim):
        super(myNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, feature_dim)


        self.reverse_fc1 = nn.Linear(feature_dim, 50)
        self.reverse_fc2 = nn.Linear(50, 320)
        self.deconv2 = nn.ConvTranspose2d(20, 10, kernel_size=6, stride=6)  # Inverse of conv1
        self.deconv1 = nn.ConvTranspose2d(10, 1, kernel_size=5, stride=5, padding=2)

        self.centroids = Parameter(torch.Tensor(class_num, feature_dim))  # 大小为10*10

    def forward(self, x):
        # Original CNNMnist forward pass
        x1 = F.relu(F.max_pool2d(self.conv1(x), 2)) # torch.Size([128, 10, 12, 12])
        x1 = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x1)), 2))# torch.Size([128, 20, 4, 4])
        x1 = x1.view(-1, x1.shape[1] * x1.shape[2] * x1.shape[3]) # torch.Size([128, 320])
        x1 = F.relu(self.fc1(x1)) # torch.Size([128, 50])
        x1 = F.dropout(x1, training=self.training) # torch.Size([128, 50])
        x1 = self.fc2(x1) # torch.Size([128, 10])
        zs = x1

        # Reverse CNN forward pass
        x2 = self.reverse_fc1(x1) # torch.Size([128, 50])
        x2 = F.dropout(x2, training=self.training)
        x2 = F.relu(self.reverse_fc2(x2)) # 320
        x2 = x2.view(-1, 20, 4, 4)
        x2 = F.relu(F.max_pool2d(self.conv2_drop(self.deconv2(x2)), 2)) # torch.Size([128, 10, 12, 12])
        x2 = F.relu(F.max_pool2d(self.deconv1(x2), 2))  #  torch.Size([128, 1, 28, 28])
        xrs = x2


        init.uniform_(self.centroids) # 初始化
        q = 1.0 / (1.0 + torch.sum(torch.pow(zs.unsqueeze(1) - self.centroids, 2), 2))
        q = (q.t() / torch.sum(q, 1)).t()
        return zs, xrs, q




class Net_linear(nn.Module):
    def __init__(self, class_num, feature_dim, dim):
        super(Net_linear, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, 2000),
            nn.ReLU(),
            nn.Linear(2000, feature_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 2000),
            nn.ReLU(),
            nn.Linear(2000, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, dim)
        )
        self.centroids = Parameter(torch.Tensor(class_num, feature_dim))

        # 初始化
        init.xavier_normal_(self.centroids)

    def forward(self, x):
        zs = self.encoder(x)
        xrs = self.decoder(zs)
        q = 1.0 / (1.0 + torch.sum(torch.pow(zs.unsqueeze(1) - self.centroids, 2), 2))
        q = (q.t() / torch.sum(q, 1)).t()
        return zs, xrs, q



class test_linear(nn.Module):
    def __init__(self,view , feature_dim, high_feature_dim, input_dim, batch_size, temperature_f):
        super(test_linear, self).__init__()
        self.batch_size = batch_size
        self.temperature_f = temperature_f
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, 2000),
            nn.ReLU(),
            nn.Linear(2000, feature_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 2000),
            nn.ReLU(),
            nn.Linear(2000, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, input_dim)
        )

        self.feature_contrastive_module = nn.Sequential(
            nn.Linear(feature_dim, high_feature_dim),
        )

        self.feature_compress_z = nn.Sequential(
            nn.Linear(feature_dim * view, 500),
            nn.ReLU(),
            nn.Linear(500, high_feature_dim)
        )

    def forward(self, x):
        zs = self.encoder(x)
        xrs = self.decoder(zs)
        hs = normalize(self.feature_contrastive_module(zs), dim=1)
        return zs, xrs, hs

    def forward_compress_z(self, z):
        return normalize(self.feature_compress_z(z), dim=1)

    def mask_correlated_samples(self, N):
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(N//2):
            mask[i, N//2 + i] = 0
            mask[N//2 + i, i] = 0
        mask = mask.bool()
        return mask

    def forward_feature(self, h_i, h_j):
        N = 2 * len(h_i)
        h = torch.cat((h_i, h_j), dim=0)
        sim = torch.matmul(h, h.T) / self.temperature_f
        sim_i_j = torch.diag(sim, len(h_i)) # 对角线元素偏移self.batch_size
        sim_j_i = torch.diag(sim, -len(h_i))
        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        mask = self.mask_correlated_samples(N)
        negative_samples = sim[mask].reshape(N, -1)
        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N
        return loss