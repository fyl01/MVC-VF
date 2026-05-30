import numpy as np


data1 = [

    0.8704
    ,
    0.854

    ,
    0.8848
    ,

    0.8448
    ,
    0.8928
]


data2 = [
    0.7284285221359563
    ,
    0.7102138475850086

    ,
    0.7212615721363578
    ,
    0.678583989823905
    ,
    0.7570461385333188
]

data3 = [

    0.7146287932734077
    ,
    0.6814274216456515
    ,
    0.735198571451926
    ,
    0.6605377532170353
    ,
    0.7428638530609049
]


# 计算均值
mean1 = np.mean(data1)
# 计算标准差
std_dev1 = np.std(data1)

# print("均值:", round(100*mean1, 2))
# print("标准差:", round(100*std_dev1, 2))


# 计算均值
mean2 = np.mean(data2)
# 计算标准差
std_dev2 = np.std(data2)

# print("均值:", round(100*mean2, 2))
# print("标准差:", round(100*std_dev2, 2))


# 计算均值
mean3 = np.mean(data3)
# 计算标准差
std_dev3 = np.std(data3)

# print("均值:", round(100*mean3, 2))
# print("标准差:", round(100*std_dev3, 2))

print('{}±{}'.format(round(100*mean1, 2),round(100*std_dev1, 2) ),'   {}±{}'.format(round(100*mean2, 2), round(100*std_dev2, 2) ), '   {}±{}'.format(round(100*mean3, 2),round(100*std_dev3, 2) ))

a =0.8792

b =    0.504
print( (a + b) / 2.0) # 2.64   0.82  2.31    1.66      37.22 51.11 50.58 99999 10 1 0.5

# total test acc 0.8412
# total test nmi 0.6452001407698295
# total test ari 0.6478358897657315
# total test pur 0.8412
#
# total test acc 0.7108
# total test nmi 0.4858022529363083
# total test ari 0.43362636670282745
# total test pur 0.7108
