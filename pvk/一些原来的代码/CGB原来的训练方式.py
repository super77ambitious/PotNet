import os
import pickle
import torch
from torch.utils.data import DataLoader, TensorDataset
import tqdm
import pandas as pd
import json
from sklearn import metrics
import numpy as np
import torch.optim as optim
import matplotlib.pyplot as plt
# from utils import PerovskiteGBConfig
from concurrent.futures import ProcessPoolExecutor
from CGB4 import MethodGraphBertConstruct, PerovskiteGBConfig

import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import json
from sklearn import metrics
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score
import seaborn as sns

# 创建目录的辅助函数
def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# 目录路径
auc_curves3 = 'auc_curves3'
loss_curves = 'loss_curves'
acc_curves = 'acc_curves'
conf_matrix_dir = 'conf_matrix'
pr_curve_dir = 'pr_curve'
log_dir = 'logs'

# 创建目录
create_dir(auc_curves3)
create_dir(loss_curves)
create_dir(acc_curves)
create_dir(conf_matrix_dir)
create_dir(pr_curve_dir)
create_dir(log_dir)


# 定义绘制混淆矩阵和Precision-Recall曲线的函数
def plot_confusion_matrix(y_true, y_pred, classes, title='Confusion Matrix'):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.show()

def plot_precision_recall_curve(y_true, y_scores, title='Precision-Recall Curve'):
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    plt.figure(figsize=(10, 7))
    plt.plot(recall, precision, marker='.')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.show()



# 这是不加预训练正常的训练方式

def load_feature_file(file_path):
    try:
        with open(file_path, "rb") as f_data:
            features = pickle.load(f_data)
        return features
    except FileNotFoundError:
        print(f"Warning: File {file_path} not found.")
        return None

def load_feature_data(data_path, indices):
    feature_data = []
    file_paths = [os.path.join(data_path, str(idx)) for idx in indices]
    with ProcessPoolExecutor() as executor:
        results = list(tqdm.tqdm(executor.map(load_feature_file, file_paths), total=len(file_paths)))
    feature_data = [res for res in results if res is not None]
    return feature_data

def load_label_data(file_path, indices):
    label_data = pd.read_csv(file_path, header=None)
    selected_labels = label_data.iloc[indices, 1]
    return selected_labels

# 1. 修改 create_feature_label_tensors 函数以包含晶格参数
def create_feature_label_tensors(atom_features, distance_features, abx_features, disrank_features, labels):
    combined_features = [torch.stack((
        torch.tensor(atom, dtype=torch.long), 
        torch.tensor(distance, dtype=torch.float32),
        torch.tensor(abx, dtype=torch.long),
        torch.tensor(disrank, dtype=torch.long)), dim=0) 
        for atom, distance, abx, disrank in zip(atom_features, distance_features, abx_features, disrank_features)]
    
    features_tensor = torch.stack(combined_features)
    labels_tensor = torch.tensor(labels.to_numpy(), dtype=torch.long)
    return features_tensor, labels_tensor


def load_splits(split_path):
    with open(split_path, 'r') as f:
        splits = json.load(f)
    return splits



def use_model(data_loader, model, criterion, optimizer, epoch, mode, name=None):
    model.train() if mode == 'train' else model.eval()
    outputs_list = []
    targets_list = []
    losses = []
    for inputs, lattice_features, targets in data_loader:
        optimizer.zero_grad()
        with torch.set_grad_enabled(mode == 'train'):
            raw_features = inputs[:, 0].to(device)
            distance_features = inputs[:, 1].to(device)
            abx_features = inputs[:, 2].to(device)
            disrank_features = inputs[:, 3].to(device)
            lattice_features = lattice_features.to(device)
            targets = targets.to(device)

            outputs = model(raw_features, abx_features, distance_features, disrank_features, lattice_features, device)
            loss = criterion(outputs, targets.float())
            if mode == 'train':
                loss.backward()
                optimizer.step()
        outputs_list.append(outputs.detach())
        targets_list.append(targets.detach())
        losses.append(loss.item())
    return torch.cat(outputs_list).cpu().numpy(), torch.cat(targets_list).cpu().numpy(), np.mean(losses)



# Set file paths
root_dir = "/root/autodl-tmp"
result_dir = os.path.join(root_dir, "result")
atom_padded_dir = os.path.join(result_dir, "atom_padded")
distance_padded_dir = os.path.join(result_dir, "distance_padded")
abx_padded2_dir = os.path.join(result_dir, "abx_padded2")
disrank_padded_dir = os.path.join(result_dir, "disrank_padded")
lattice_dir = os.path.join(result_dir, "lattice")


label_file_path = os.path.join(root_dir, "id_prop.csv")
split_path = os.path.join(root_dir, "splits_Perov_All.json")

# 确定设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# parameters
np.random.seed(1)
torch.manual_seed(1)

nclass = 2
nfeature = 1000
ngraph = 12906

lr = 0.001
k = 30
epochs = 50

#train
x_size = nfeature
hidden_size = intermediate_size = 128
num_attention_heads = 4
num_hidden_layers = 6
y_size = nclass
graph_size = ngraph
residual_type = 'graph_raw'


# 更新配置以反映二分类任务的输出维度
bert_config = PerovskiteGBConfig(
    residual_type=residual_type,
    k=80, 
    x_size=1000, 
    y_size=2,
    hidden_size=hidden_size,
    intermediate_size=intermediate_size,
    num_attention_heads=num_attention_heads,
    num_hidden_layers=num_hidden_layers,
    lattice_dim=6  # 添加 lattice_dim 参数
)

# 初始化模型对象
model = MethodGraphBertConstruct(bert_config, device)

# 定义损失函数和优化器
criterion = torch.nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr, weight_decay=model.weight_decay)

# 确保保存权重的目录存在
os.makedirs('weights3', exist_ok=True)
os.makedirs('tests3', exist_ok=True)
# auc_curves = 'auc_curves'
# os.makedirs('auc_curves', exist_ok=True)
best_val_auc = 0.0
# 定义目录路径
# auc_curves = 'auc_curves'

# Load splits and process each split
splits = load_splits(split_path)
# for split_idx in range(100):
for split_idx in range(5, 100):

    split_info = splits[split_idx]
    # Load training and validation features
    train_atom_features = load_feature_data(atom_padded_dir, split_info['PTrain'] + split_info['NTrain'])
    train_abx_features = load_feature_data(abx_padded2_dir, split_info['PTrain'] + split_info['NTrain'])
    train_distance_features = load_feature_data(distance_padded_dir, split_info['PTrain'] + split_info['NTrain'])
    train_disrank_features = load_feature_data(disrank_padded_dir, split_info['PTrain'] + split_info['NTrain'])
    train_labels = load_label_data(label_file_path, split_info['PTrain'] + split_info['NTrain'])

    val_atom_features = load_feature_data(atom_padded_dir, split_info['PVal'] + split_info['NVal'])
    val_abx_features = load_feature_data(abx_padded2_dir, split_info['PVal'] + split_info['NVal'])
    val_distance_features = load_feature_data(distance_padded_dir, split_info['PVal'] + split_info['NVal'])
    val_disrank_features = load_feature_data(disrank_padded_dir, split_info['PVal'] + split_info['NVal'])
    val_labels = load_label_data(label_file_path, split_info['PVal'] + split_info['NVal'])

    Ptest_atom_features = load_feature_data(atom_padded_dir, split_info['PTest'])
    Ntest_atom_features = load_feature_data(atom_padded_dir, split_info['NTest'])
    test_atom_features = load_feature_data(atom_padded_dir, split_info['PTest'] + split_info['NTest'])
    
    Ptest_abx_features = load_feature_data(abx_padded2_dir, split_info['PTest'])
    Ntest_abx_features = load_feature_data(abx_padded2_dir, split_info['NTest'])
    test_abx_features = load_feature_data(abx_padded2_dir, split_info['PTest'] + split_info['NTest'])
    
    Ptest_distance_features = load_feature_data(distance_padded_dir, split_info['PTest'])
    Ntest_distance_features = load_feature_data(distance_padded_dir, split_info['NTest'])
    test_distance_features = load_feature_data(distance_padded_dir, split_info['PTest'] + split_info['NTest'])
    
    Ptest_disrank_features = load_feature_data(disrank_padded_dir, split_info['PTest'])
    Ntest_disrank_features = load_feature_data(disrank_padded_dir, split_info['NTest'])
    test_disrank_features = load_feature_data(disrank_padded_dir, split_info['PTest'] + split_info['NTest'])
    
    train_lattice_features = load_feature_data(lattice_dir, split_info['PTrain'] + split_info['NTrain'])
    val_lattice_features = load_feature_data(lattice_dir, split_info['PVal'] + split_info['NVal'])
    test_lattice_features = load_feature_data(lattice_dir, split_info['PTest'] + split_info['NTest'])
    Ptest_lattice_features = load_feature_data(lattice_dir, split_info['PTest'])
    Ntest_lattice_features = load_feature_data(lattice_dir, split_info['NTest'])

    
    Ptest_labels = load_label_data(label_file_path, split_info['PTest'])
    Ntest_labels = load_label_data(label_file_path, split_info['NTest'])
    test_labels = load_label_data(label_file_path, split_info['PTest'] + split_info['NTest'])

    # Create datasets
   

    
    train_x, train_y = create_feature_label_tensors(train_atom_features, train_distance_features, train_abx_features, train_disrank_features, train_labels)
    train_lattice_tensor = torch.tensor(train_lattice_features, dtype=torch.float32)
    train_dataset = TensorDataset(train_x, train_lattice_tensor, train_y)

    val_x, val_y = create_feature_label_tensors(val_atom_features, val_distance_features, val_abx_features, val_disrank_features, val_labels)
    val_lattice_tensor = torch.tensor(val_lattice_features, dtype=torch.float32)
    val_dataset = TensorDataset(val_x, val_lattice_tensor, val_y)

    
   
    Ptest_x, Ptest_y = create_feature_label_tensors(Ptest_atom_features, Ptest_distance_features, Ptest_abx_features, Ptest_disrank_features, Ptest_labels)
    Ptest_lattice_tensor = torch.tensor(Ptest_lattice_features, dtype=torch.float32) 
    Ptest_dataset = TensorDataset(Ptest_x, Ptest_lattice_tensor, Ptest_y)

    Ntest_x, Ntest_y = create_feature_label_tensors(Ntest_atom_features, Ntest_distance_features, Ntest_abx_features, Ntest_disrank_features, Ntest_labels)
    Ntest_lattice_tensor = torch.tensor(Ntest_lattice_features, dtype=torch.float32) 
    Ntest_dataset = TensorDataset(Ntest_x, Ntest_lattice_tensor, Ntest_y)

    test_x, test_y = create_feature_label_tensors(test_atom_features, test_distance_features, test_abx_features, test_disrank_features, test_labels)
    test_lattice_tensor = torch.tensor(test_lattice_features, dtype=torch.float32) 
    test_dataset = TensorDataset(test_x, test_lattice_tensor, test_y)
    
    
    Ptest_atom_features = load_feature_data(atom_padded_dir, split_info['PTest'])
    Ntest_atom_features = load_feature_data(atom_padded_dir, split_info['NTest'])
    Ptest_abx_features = load_feature_data(abx_padded2_dir, split_info['PTest'])
    Ntest_abx_features = load_feature_data(abx_padded2_dir, split_info['NTest'])
    Ptest_distance_features = load_feature_data(distance_padded_dir, split_info['PTest'])
    Ntest_distance_features = load_feature_data(distance_padded_dir, split_info['NTest'])
    Ptest_disrank_features = load_feature_data(disrank_padded_dir, split_info['PTest'])
    Ntest_disrank_features = load_feature_data(disrank_padded_dir, split_info['NTest'])
    Ptest_labels = load_label_data(label_file_path, split_info['PTest'])
    Ntest_labels = load_label_data(label_file_path, split_info['NTest'])

    Ptest_x, Ptest_y = create_feature_label_tensors(Ptest_atom_features, Ptest_distance_features, Ptest_abx_features, Ptest_disrank_features, Ptest_labels)
    Ptest_lattice_tensor = torch.tensor(Ptest_lattice_features, dtype=torch.float32) 
    Ptest_dataset = TensorDataset(Ptest_x, Ptest_lattice_tensor, Ptest_y)

    Ntest_x, Ntest_y = create_feature_label_tensors(Ntest_atom_features, Ntest_distance_features, Ntest_abx_features, Ntest_disrank_features, Ntest_labels)
    Ntest_lattice_tensor = torch.tensor(Ntest_lattice_features, dtype=torch.float32) 
    Ntest_dataset = TensorDataset(Ntest_x, Ntest_lattice_tensor, Ntest_y)

    test_x, test_y = create_feature_label_tensors(test_atom_features, test_distance_features, test_abx_features, test_disrank_features, test_labels)
    test_lattice_tensor = torch.tensor(test_lattice_features, dtype=torch.float32) 
    test_dataset = TensorDataset(test_x, test_lattice_tensor, test_y)
    
    # Create DataLoaders
    batch_size = 32
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    Ptest_loader = DataLoader(dataset=Ptest_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    Ntest_loader = DataLoader(dataset=Ntest_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # 训练和评估模型
    best_val_auc = 0.0
    train_aucs = []
    val_aucs = []
    best_val_auc = 0.0
    train_aucs, val_aucs = [], []
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    for epoch in range(epochs):
        # 训练阶段
        train_output, train_target, train_loss = use_model(train_loader, model, criterion, optimizer, epoch, 'train')
        train_auc = metrics.roc_auc_score(train_target, train_output)
        train_acc = metrics.accuracy_score(train_target, (train_output > 0.5).astype(int))
        train_aucs.append(train_auc)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # 验证阶段
        val_output, val_target, val_loss = use_model(val_loader, model, criterion, optimizer, epoch, 'eval')
        val_auc = metrics.roc_auc_score(val_target, val_output)
        val_acc = metrics.accuracy_score(val_target, (val_output > 0.5).astype(int))
        val_aucs.append(val_auc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            name = 'Perov_All'
            torch.save(model.state_dict(), 'weights3/W_%s_%03d.pth.tar' % (name, split_idx))

    # 加载最佳模型并在测试集上评估
    model.load_state_dict(torch.load('weights3/W_%s_%03d.pth.tar' % (name, split_idx)))
    model.eval()
    output1, target1, _ = use_model(Ptest_loader, model, criterion, optimizer, epoch, 'predict', 'Positive')
    output2, target2, _ = use_model(Ntest_loader, model, criterion, optimizer, epoch, 'predict', 'Negative')
    output3, target3, _ = use_model(test_loader, model, criterion, optimizer, epoch, 'predict', 'Test')
    test_auc = metrics.roc_auc_score(target3, output3)
    print('Final Test AUC score:', test_auc)
    test_output = np.array(output1).tolist()
    json.dump(test_output, open('tests3/Y_%s_%03d.json' % (name, split_idx), 'w'))

    # 混淆矩阵
    test_pred = (output3 > 0.5).astype(int)
    plot_confusion_matrix(target3, test_pred, classes=['Negative', 'Positive'], title=f'Split {split_idx} - Confusion Matrix')
    plt.savefig(os.path.join(conf_matrix_dir, f'conf_matrix_split_{split_idx}.png'))
    plt.close()

    # Precision-Recall曲线
    plot_precision_recall_curve(target3, output3, title=f'Split {split_idx} - Precision-Recall Curve')
    plt.savefig(os.path.join(pr_curve_dir, f'pr_curve_split_{split_idx}.png'))
    plt.close()

    # 记录日志
    with open(os.path.join(log_dir, f'log_split_{split_idx}.txt'), 'w') as log_file:
        for epoch in range(epochs):
            log_file.write(f"Epoch {epoch + 1}:\n")
            log_file.write(f"Train Loss: {train_losses[epoch]}, Train AUC: {train_aucs[epoch]}, Train Accuracy: {train_accs[epoch]}\n")
            log_file.write(f"Val Loss: {val_losses[epoch]}, Val AUC: {val_aucs[epoch]}, Val Accuracy: {val_accs[epoch]}\n")

    # 保存正样本测试集的输出
    test_output = np.array(output1).tolist()
    json.dump(test_output, open(os.path.join(test_results_dir, f'Y_{name}_{split_idx:03d}.json'), 'w'))

    # 绘制曲线
    plt.figure()
    plt.plot(range(epochs), train_losses, label='Train Loss')
    plt.plot(range(epochs), val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Split {split_idx} - Loss vs. Epoch')
    plt.legend()
    plt.savefig(os.path.join(loss_curves, f'loss_curve_split_{split_idx}.png'))
    plt.close()
    
    plt.figure()
    plt.plot(range(epochs), train_accs, label='Train Accuracy')
    plt.plot(range(epochs), val_accs, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'Split {split_idx} - Accuracy vs. Epoch')
    plt.legend()
    plt.savefig(os.path.join(acc_curves, f'acc_curve_split_{split_idx}.png'))
    plt.close()

    plt.figure()
    plt.plot(range(epochs), train_aucs, label='Train AUC')
    plt.plot(range(epochs), val_aucs, label='Validation AUC')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.title(f'Split {split_idx} - AUC vs. Epoch')
    plt.legend()
    plt.savefig(os.path.join(auc_curves3, f'auc_curve_split_{split_idx}.png'))
    plt.close()

    print(f'Completed split {split_idx}')
print('Training complete.')