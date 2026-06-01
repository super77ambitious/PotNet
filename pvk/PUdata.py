import json
import numpy as np
from random import shuffle
import csv

nmodels = 100
valratio = 0.1
testratio = 0.1

# Load data
file_path = './id_prop.csv'
with open(file_path) as f:
    reader = csv.reader(f)
    data = sorted([row for row in reader], key=lambda x: int(x[0]))

Ys = np.array([int(d[1]) for d in data])
positive = np.where(Ys == 1)[0]  # 合成晶体
negative = np.where(Ys == 0)[0]  # 虚拟晶体

# 确定测试集和验证集的大小
ntest = int(np.round(len(positive) * testratio))  # 合成晶体测试集大小
nval = int(np.round(len(positive) * valratio))    # 合成晶体验证集大小

# 抽取测试集
shuffle(positive)
P_test = positive[:ntest].tolist()
remaining_positive = positive[ntest:]

# 创建Splits
Splits = []
for _ in range(nmodels):
    shuffle(remaining_positive)

    # 从剩余合成晶体中选择验证集
    P_val = remaining_positive[:nval].tolist()
    P_train = remaining_positive[nval:].tolist()
    
    # 随机选择相同数量的虚拟晶体作为负样本
    shuffle(negative)
    N_train = negative[:len(P_train)].tolist()  # 虚拟晶体训练集
    N_val = negative[len(P_train):len(P_train) + nval].tolist()  # 虚拟晶体验证集
    N_test = negative[:len(P_test)].tolist()  # 随机选择与测试集相同数量的虚拟晶体作为负样本

    split = {
        'PTest': P_test,
        'PVal': P_val,
        'PTrain': P_train,
        'NTest': N_test,  # 测试集使用负样本
        'NVal': N_val,
        'NTrain': N_train,
    }
    
    Splits.append(split)

# 保存分割到JSON文件
output_file_path = 'splits_Perov_All2.json'
with open(output_file_path, 'w') as outfile:
    json.dump(Splits, outfile)

print(f'Splits saved to {output_file_path}')
