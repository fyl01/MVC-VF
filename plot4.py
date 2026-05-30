import matplotlib.pyplot as plt
import numpy as np
import time
import matplotlib.ticker as ticker
plt.rcParams["font.family"] = "Times New Roman"

if __name__ == "__main__":


    fig, ax = plt.subplots(figsize=(8, 5))

    x_labels = [2, 4, 6, 8, 10, 20, 50, 100]
    x_values = np.linspace(0, 100, num=8)

    # # 第一个数据序列
    # # 0.3
    # y_values1 = np.array([94.86,93.8,89.84 , 89.26, 87.06, 83.87, 79.24, 82.96])
    # y_error_values1 = np.array([1.62,2.13 , 2.72, 2.0 ,1.39,1.63, 3.84  , 1.65])
    #
    # # 第二个数据序列
    # # 1.0
    # y_values2 = np.array([86.97, 85.6, 76.37, 75.04,  69.43, 65.34,  59.21, 63.64])
    # y_error_values2 = np.array([2.78,2.82, 5.06, 3.85, 2.06, 2.08, 6.59 ,3.46])
    #
    # # 第三个数据序列
    # y_values3 = np.array([87.72,85.4,  76.68,  75.45, 71.28, 64.11, 55.48, 62.79])
    # y_error_values3 = np.array([3.60,4.65, 5.84,  4.35, 2.31,2.81, 7.23, 2.82])


    # 第一个数据序列
    # 0.3
    y_values1 = np.array([94.86,95.26,94.37 , 94.85, 94.03, 91.66, 84.62, 86.94])
    y_error_values1 = np.array([1.62,0.52 , 0.28, 0.74,0.73,0.72, 0.34  , 1.8])

    # 第二个数据序列
    # 1.0
    y_values2 = np.array([86.97, 88.36,  85.24, 85.54,  83.73, 79.97,  69.15, 71.91])
    y_error_values2 = np.array([2.78,1.06, 0.62, 1.43, 1.42, 1.29,1.02,2.55])

    # 第三个数据序列
    y_values3 = np.array([87.72,88.7,  86.48,  87.67, 85.71,  80.77, 66.37, 70.69])
    y_error_values3 = np.array([3.60,1.21, 0.64,  1.64, 1.71,1.63, 0.72, 3.15])



    # 绘制第一个数据序列的散点图和误差线
    ax.errorbar(x_values, y_values1, yerr=y_error_values1, fmt='s',capsize=5,  markersize=5, capthick=1.5,elinewidth=2, label='$β$ = 0.3', color='#63cdda')

    # 绘制第二个数据序列的散点图和误差线
    ax.errorbar(x_values, y_values2, yerr=y_error_values2, fmt='s', capsize=5,  markersize=5,capthick=1.5,elinewidth=2, label='$β$ = 1.0', color='#ea8685')

    # 绘制第二个数据序列的散点图和误差线
    ax.errorbar(x_values, y_values3, yerr=y_error_values3, fmt='s', capsize=5,  markersize=5,capthick=1.5,elinewidth=2, label='$β$ =  $\infty$', color='#f7d794')



    # 设置标题和坐标轴标签
    # ax.set_title('Comparison of Data with Error Bars', fontsize=25)
    ax.set_xlabel('The number of clients (β = 10)', fontsize=20)
    ax.set_ylabel('Clustering performance (%)', fontsize=20)


    # 设置x轴的刻度和标签
    ax.set_xticks(x_values,fontsize=15)
    ax.set_xticklabels(x_labels, fontsize=15)  # 设置x轴标签的字体大小
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    ax.tick_params(axis='y', labelsize=15)

    # 连接散点图点的虚线
    plt.plot(x_values, y_values1, linestyle='dotted', color='#63cdda', linewidth=2)
    plt.plot(x_values, y_values2, linestyle='dotted', color='#ea8685', linewidth=2)
    plt.plot(x_values, y_values3, linestyle='dotted',  color='#f7d794', linewidth=2)

    plt.ylim((0, 100))

    # 设置图例，只包含散点，不包含虚线
    ax.legend(loc='lower center', handles=[plt.Line2D([0], [0], marker='s', color='#63cdda', label='ACC'),
                                           plt.Line2D([0], [0], marker='s', color='#ea8685', label='NMI'),
                                           plt.Line2D([0], [0], marker='s', color='#f7d794', label='ARI')],
              prop={'size': 16.5}, ncol=3, bbox_to_anchor=(0.53, 0.25), bbox_transform=plt.gcf().transFigure)

    # 显示网格线
    plt.grid(axis='y')

    plt.tight_layout()
    now_time = time.strftime('%Y%m%d%H%M%S', time.localtime(time.time()))
    plt.savefig('./save/{}.png'.format(now_time), dpi=500)