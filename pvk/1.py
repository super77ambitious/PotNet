import json

data = {
    "benchmark_file": "Prediction of binary classification of perovskite",
    "dataset": "pvk",
    "output_path": "/root/autodl-tmp/PotNet/data",
    "prop": "1",
    "methods": "AI",
    "id_tag": "jid",
    "n_train": 775,
    "n_val": 94,
    "n_test": 94
}

# 指定输出文件路径
output_path = "/root/autodl-tmp/PotNet/pvk/data/dataset_info.json"

# 将数据写入 JSON 文件
with open(output_path, "w") as json_file:
    json.dump(data, json_file, indent=2)

print(f"dataset_info.json 文件已生成在 {output_path}")
