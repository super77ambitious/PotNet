import json
import numpy as np
from random import shuffle
import csv

# 这个数据处理的方式不对

nmodels = 100
valratio = 0.1
testratio = 0.1

# Load data
file_path = './id_prop.csv'
with open(file_path) as f:
    reader = csv.reader(f)
    data = sorted([row for row in reader], key=lambda x: int(x[0]))

Ys = np.array([int(d[1]) for d in data])
positive = np.where(Ys == 1)[0]  # 前942个正样本
negative = np.where(Ys == 0)[0]  # 后面的负样本

# Create splits
ntest = int(np.round(len(positive) * testratio))
nval = int(np.round(len(positive) * valratio))
Splits = []

for _ in range(nmodels):
    shuffle(positive)
    shuffle(negative)
    selected_negative = negative[:len(positive)]

    split = {}
    split['PTest'] = positive[:ntest].tolist()
    split['PVal'] = positive[ntest:ntest + nval].tolist()
    split['PTrain'] = positive[ntest + nval:].tolist()
    split['NTest'] = selected_negative[:ntest].tolist()
    split['NVal'] = selected_negative[ntest:ntest + nval].tolist()
    split['NTrain'] = selected_negative[ntest + nval:].tolist()

    Splits.append(split)

# Save splits to a JSON file
output_file_path = 'splits_Perov_All.json'
with open(output_file_path, 'w') as outfile:
    json.dump(Splits, outfile)

print(f'Splits saved to {output_file_path}')
