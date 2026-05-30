import scipy.io

# 指定.mat文件的路径
mat_file_path = './data/handwritten.mat'  # 将 'your_file.mat' 替换为实际的文件路径

# 使用scipy.io.loadmat()函数加载.mat文件
mat_data = scipy.io.loadmat(mat_file_path)
import matplotlib.pyplot as plt
# 现在，mat_data包含了.mat文件中的数据
Y = mat_data['X']

# 可视化样本，下面是输出了训练集中前4个样本
fig, ax = plt.subplots(nrows=2, ncols=2, sharex='all', sharey='all')
ax = ax.flatten()
for i in range(4):
    img = Y[i].reshape(28, 28)
    # ax[i].imshow(img,cmap='Greys')
    ax[i].imshow(img)
ax[0].set_xticks([])
ax[0].set_yticks([])
plt.tight_layout()
plt.show()
exit()