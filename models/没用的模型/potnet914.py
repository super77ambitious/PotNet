import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pydantic.typing import Literal
from torch_geometric.nn import Linear, MessagePassing, global_mean_pool
from torch_geometric.nn.models.schnet import ShiftedSoftplus

from models.base import BaseSettings
from models.transformer import TransformerConv

from models.utils import RBFExpansion
from models.features import angle_emb_mp


# 这个版本是用来测试输出的
# 

class PotNetConfig(BaseSettings):
    name: Literal["potnet"]
    conv_layers: int = 3
    atom_input_features: int = 92
    inf_edge_features: int = 64
    fc_features: int = 256
    output_dim: int = 256
    output_features: int = 1
    rbf_min = -4.0
    rbf_max = 4.0
    potentials = []
    euclidean = False
    charge_map = False
    transformer = False

    class Config:
        """Configure model settings behavior."""
        env_prefix = "jv_model"

class MatformerLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MatformerLayer, self).__init__()
        
        self.output_dim = output_dim

        # Linear layers for calculating Q, K, V, and edge embedding
        self.LNQ = nn.Linear(input_dim, output_dim)
        self.LNK = nn.Linear(input_dim, output_dim)
        self.LNV = nn.Linear(input_dim, output_dim)
        self.LNE = nn.Linear(input_dim, output_dim)
        # self.LNE = nn.Linear(edge_feature_dim, output_dim)  # 修改这里

        # Linear layers for message and feature updates
        self.LNupdate = nn.Linear(3 * output_dim, output_dim)
        self.LNmsg = nn.Linear(output_dim, output_dim)
        self.LNfea = nn.Linear(output_dim, output_dim)

        # Layer normalization and batch normalization
        self.layer_norm = nn.LayerNorm(3 * output_dim)
        self.batch_norm = nn.BatchNorm1d(output_dim)
        
        self.LNreduce = nn.Linear(3 * output_dim, output_dim)


    def forward(self, node_features, edge_index, edge_features):
        # Step 1: Calculate Q, K, V, and attention coefficients αh_ij
        Q = self.LNQ(node_features)  # (N, output_dim)
        K_i = self.LNK(node_features)  # (N, output_dim)
        K_j = self.LNK(node_features[edge_index[1]])  # (E, output_dim)
        e_h_ij = self.LNE(edge_features)  # (E, output_dim)

        # Debug prints to verify dimensions
        print(f"Q shape: {Q.shape}")
        print(f"K_i shape: {K_i.shape}")
        print(f"K_j shape: {K_j.shape}")
        print(f"e_h_ij shape: {e_h_ij.shape}")

        # Calculate q_h_ij and k_h_ij
        q_h_ij = torch.cat([Q[edge_index[0]], Q[edge_index[0]], Q[edge_index[0]]], dim=-1)  # (E, 3 * output_dim)
        k_h_ij = torch.cat([K_i[edge_index[0]], K_j, e_h_ij], dim=-1)  # (E, 3 * output_dim)

        # Debug prints to verify dimensions after concatenation
        print(f"q_h_ij shape: {q_h_ij.shape}")
        print(f"k_h_ij shape: {k_h_ij.shape}")

        # Compute αh_ij without using softmax (as per your description)
        alpha_h_ij = q_h_ij * k_h_ij  # Hadamard Product, (E, 3 * output_dim)
        print(f"alpha_h_ij shape before scaling: {alpha_h_ij.shape}")

        # alpha_h_ij = alpha_h_ij / math.sqrt(output_dim)  # Scale by sqrt(dk)
        alpha_h_ij = alpha_h_ij / math.sqrt(self.output_dim)
        alpha_h_ij = self.layer_norm(alpha_h_ij)  # Layer normalization

        # Debug print to verify the shape after normalization
        print(f"alpha_h_ij shape after normalization: {alpha_h_ij.shape}")
        
        # After computing alpha_h_ij:
        print(f"alpha_h_ij shape before projection: {alpha_h_ij.shape}")

        # Project alpha_h_ij to match the output dimension
        alpha_h_ij = self.LNreduce(alpha_h_ij)  # Reduce to (E, output_dim)
        print(f"alpha_h_ij shape after projection: {alpha_h_ij.shape}")

        # Step 2: Compute edge message mh_ij
        V_i = self.LNV(node_features)  # (N, output_dim)
        V_j = self.LNV(node_features[edge_index[1]])  # (E, output_dim)
        e_h_ij = self.LNE(edge_features)  # Ensure this has the same (E, output_dim)

        # Debug prints for value vectors
        print(f"V_i shape: {V_i.shape}")
        print(f"V_j shape: {V_j.shape}")
        print(f"e_h_ij shape: {e_h_ij.shape}")

        msg_input = torch.cat([V_i[edge_index[0]], V_j, e_h_ij], dim=-1)  # (E, 3 * output_dim)
        # Ensure all tensors have the same size before concatenation
       
        print(f"msg_input shape: {msg_input.shape}")

        msg_h_ij = torch.sigmoid(alpha_h_ij) * self.LNupdate(msg_input)  # (E, output_dim)
       
        # Debug print to verify the shape of the message
        print(f"msg_h_ij shape: {msg_h_ij.shape}")

        # Step 3: Aggregate messages and update node features
        msg_i = torch.zeros_like(node_features)
        msg_i = msg_i.index_add_(0, edge_index[0], self.LNmsg(msg_h_ij))  # Aggregating messages from all edges
        print(f"msg_i shape after aggregation: {msg_i.shape}")

        # Update node features
        node_features = self.LNfea(node_features) + F.relu(self.batch_norm(msg_i))  # (N, output_dim)
        print(f"node_features shape after update: {node_features.shape}")

        return node_features


# 2. anglePBC 类
class anglePBC(nn.Module):
    def __init__(self, num_spherical=3, num_radial=40, cutoff=8.0):
        super(anglePBC, self).__init__()
        self.sbf = angle_emb_mp(num_spherical=num_spherical, num_radial=num_radial, cutoff=cutoff)

    def calculate_crystal_distances(self, R, edge_i, edge_j, shift_edges, L_edges):
        Ri = R[edge_i]  # [num_edges, 3]
        Rj_initial = R[edge_j]  # [num_edges, 3]
        Rj_shift = torch.einsum('ni,nij->nj', shift_edges, L_edges)  # [num_edges, 3]
        Rj = Rj_initial + Rj_shift
        delta = Rj - Ri
        Dij = torch.norm(delta, dim=-1)  # [num_edges]
        return Dij

    def calculate_crystal_angles(self, R, idx_i, idx_j, idx_k, shift_j, shift_k, L_triplets):
        Ri = R[idx_i]  # [num_triplets, 3]
        Rj_initial = R[idx_j]  # [num_triplets, 3]
        Rk_initial = R[idx_k]  # [num_triplets, 3]
        Rj_shift = torch.einsum('ni,nij->nj', shift_j, L_triplets)  # [num_triplets, 3]
        Rk_shift = torch.einsum('ni,nij->nj', shift_k, L_triplets)  # [num_triplets, 3]
        Rj = Rj_initial + Rj_shift
        Rk = Rk_initial + Rk_shift
        R1 = Rj - Ri
        R2 = Rk - Ri
        cos_angle = torch.sum(R1 * R2, dim=-1) / (torch.norm(R1, dim=-1) * torch.norm(R2, dim=-1) + 1e-8)
        cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
        angle = torch.acos(cos_angle)  # [num_triplets]
        return angle


    def forward(self, inputs):
        """
        前向传播过程：计算距离、角度，并生成嵌入。
        """
        R = inputs['R']  # 原子坐标，形状：[num_nodes, 3]
        edge_i = inputs['edge_i']  # 边的起始节点索引，形状：[num_edges]
        edge_j = inputs['edge_j']  # 边的终止节点索引，形状：[num_edges]
        shift_edges = inputs['shift_edges']  # 边的偏移量，形状：[num_edges, 3]
        L_edges = inputs['L_edges']  # 边对应的晶胞矩阵，形状：[num_edges, 3, 3]
        idx_i = inputs['idx_i']  # 三元组的中心原子索引，形状：[num_triplets]
        idx_j = inputs['idx_j']  # 三元组的第一个邻居原子索引
        idx_k = inputs['idx_k']  # 三元组的第二个邻居原子索引
        shift_j = inputs['shift_j']  # 三元组中邻居 j 的偏移量，形状：[num_triplets, 3]
        shift_k = inputs['shift_k']  # 三元组中邻居 k 的偏移量，形状：[num_triplets, 3]
        L_triplets = inputs['L_triplets']  # 三元组对应的晶胞矩阵，形状：[num_triplets, 3, 3]

        # print(f"R shape: {R.shape}")
        # # print(f"L shape: {L.shape}")
        # print(f"edge_i shape: {edge_i.shape}, edge_j shape: {edge_j.shape}, shift_edges shape: {shift_edges.shape}")
        # print(f"L_edges shape: {L_edges.shape}")
        # print(f"idx_i shape: {idx_i.shape}, idx_j shape: {idx_j.shape}, idx_k shape: {idx_k.shape}")
        # print(f"shift_j shape: {shift_j.shape}, shift_k shape: {shift_k.shape}")
        # print(f"L_triplets shape: {L_triplets.shape}")

        # 1. 计算距离
        Dij = self.calculate_crystal_distances(R, edge_i, edge_j, shift_edges, L_edges)  # 形状：[num_edges]
        
        # 2. 计算角度
        angles = self.calculate_crystal_angles(R, idx_i, idx_j, idx_k, shift_j, shift_k, L_triplets)  # 形状：[num_triplets]
        
        # 3. 使用球面 Bessel 函数嵌入
        sbf_output = self.sbf(Dij, angles, idx_k)

        return sbf_output

    

class PotNetConv(MessagePassing):

    def __init__(self, fc_features):
        super(PotNetConv, self).__init__(node_dim=0)
        self.bn = nn.BatchNorm1d(fc_features)
        self.bn_interaction = nn.BatchNorm1d(fc_features)
        self.nonlinear_full = nn.Sequential(
            nn.Linear(3 * fc_features, fc_features),
            nn.SiLU(),
            nn.Linear(fc_features, fc_features)
        )
        self.nonlinear = nn.Sequential(
            nn.Linear(3 * fc_features, fc_features),
            nn.SiLU(),
            nn.Linear(fc_features, fc_features),
        )

    def forward(self, x, edge_index, edge_attr):
        out = self.propagate(
            edge_index, x=x, edge_attr=edge_attr, size=(x.size(0), x.size(0))
        )

        return F.relu(x + self.bn(out))

    def message(self, x_i, x_j, edge_attr, index):
        score = torch.sigmoid(self.bn_interaction(self.nonlinear_full(torch.cat((x_i, x_j, edge_attr), dim=1))))
        return score * self.nonlinear(torch.cat((x_i, x_j, edge_attr), dim=1))

class PotNet(nn.Module):

    def __init__(self, config: PotNetConfig = PotNetConfig(name="potnet")):
        super().__init__()
        self.config = config
        if not config.charge_map:
            self.atom_embedding = nn.Linear(
                config.atom_input_features, config.fc_features
            )
        else:
            self.atom_embedding = nn.Linear(
                config.atom_input_features + 10, config.fc_features
            )

        self.edge_embedding = nn.Sequential(
            RBFExpansion(
                vmin=config.rbf_min,
                vmax=config.rbf_max,
                bins=config.fc_features,
            ),
            nn.Linear(config.fc_features, config.fc_features),
            nn.SiLU(),
        )

        if not self.config.euclidean:
            self.inf_edge_embedding = RBFExpansion(
                vmin=config.rbf_min,
                vmax=config.rbf_max,
                bins=config.inf_edge_features,
                type='multiquadric'
            )

            self.infinite_linear = nn.Linear(config.inf_edge_features, config.fc_features)

            self.infinite_bn = nn.BatchNorm1d(config.fc_features)

        self.conv_layers = nn.ModuleList(
            [
                PotNetConv(config.fc_features)
                for _ in range(config.conv_layers)
            ]
        )

        if not config.euclidean and config.transformer:
            self.transformer_conv_layers = nn.ModuleList(
                [
                    TransformerConv(config.fc_features, config.fc_features)
                    for _ in range(config.conv_layers)
                ]
            )
            
        # 定义三层 Matformer 层
        self.matformer_layers = nn.ModuleList(
            [MatformerLayer(input_dim=config.output_dim, output_dim=config.output_dim) for _ in range(3)]
        )
        
        # 初始化 anglePBC 层
        self.angle_layer = anglePBC(num_spherical=3, num_radial=40, cutoff=8.0)

        # 新增：定义一个线性层，将增强后的边特征映射回原始维度
        angle_feat_dim = 120  # 角度特征的维度
        self.angle_linear = nn.Linear(config.fc_features + angle_feat_dim, config.fc_features)

        self.fc = nn.Sequential(
            nn.Linear(config.fc_features, config.fc_features), ShiftedSoftplus()
        )

        self.fc_out = nn.Linear(config.output_dim, config.output_features)
        
    def forward(self, data, print_data=False):
        # 提取必要的数据
        R = data.Rz
        idx_i = data.idx_i
        idx_j = data.idx_j
        idx_k = data.idx_k
        shift_j = data.shift_j
        shift_k = data.shift_k
        edge_i = data.edge_i
        edge_j = data.edge_j
        shift_edges = data.shift_edges
        batch = data.batch

        # 处理 L_list_tensor
        if data.L.dim() == 2 and data.L.size(0) % 3 == 0:
            batch_size = data.L.size(0) // 3
            L_list_tensor = data.L.view(batch_size, 3, 3)
        elif data.L.dim() == 3:
            L_list_tensor = data.L
        else:
            raise ValueError(f"Unexpected shape of data.L: {data.L.shape}")

        # 获取每个节点所属的样本索引
        node_batch = batch

        # 获取每条边和每个三元组所属的样本索引
        edge_batch = node_batch[edge_i]
        triplet_batch = node_batch[idx_i]

        # 构建 L_edges 和 L_triplets
        L_edges = L_list_tensor[edge_batch]
        L_triplets = L_list_tensor[triplet_batch]

        # 构建 anglePBC 的输入
        angle_inputs = {
            'R': R,
            'edge_i': edge_i,
            'edge_j': edge_j,
            'shift_edges': shift_edges,
            'L_edges': L_edges,
            'idx_i': idx_i,
            'idx_j': idx_j,
            'idx_k': idx_k,
            'shift_j': shift_j,
            'shift_k': shift_k,
            'L_triplets': L_triplets
        }

        # 计算角度特征
        angle_output = self.angle_layer(angle_inputs)
        angle_feat_dim = angle_output.size(1)  # 应该等于 120

        # 原始 edge_index 和 edge_features
        edge_index = data.edge_index  # shape: [2, num_edges]
        edge_features = self.edge_embedding(-0.75 / data.edge_attr)  # shape: [num_edges, 256]

        # 新增：将角度特征映射到边上
        # 创建一个字典，键为 (i, j)，值为边的索引
        edge_dict = { (edge_index[0, idx].item(), edge_index[1, idx].item()): idx for idx in range(edge_index.size(1)) }

        # 创建一个字典，键为边的索引，值为对应的角度特征列表
        edge_angle_features = { idx: [] for idx in range(edge_index.size(1)) }

        # 遍历所有的三元组，将角度特征分配到对应的边上
        for triplet_idx in range(idx_i.size(0)):
            i = idx_i[triplet_idx].item()
            j = idx_j[triplet_idx].item()
            k = idx_k[triplet_idx].item()
            angle_feat = angle_output[triplet_idx]  # shape: [120]

            # 边 (i, j)
            edge_ij = (i, j)
            if edge_ij in edge_dict:
                edge_idx = edge_dict[edge_ij]
                edge_angle_features[edge_idx].append(angle_feat)

            # 边 (i, k)
            edge_ik = (i, k)
            if edge_ik in edge_dict:
                edge_idx = edge_dict[edge_ik]
                edge_angle_features[edge_idx].append(angle_feat)

            # 如果边索引是无向的，考虑 (j, i) 和 (k, i)
            edge_ji = (j, i)
            if edge_ji in edge_dict:
                edge_idx = edge_dict[edge_ji]
                edge_angle_features[edge_idx].append(angle_feat)

            edge_ki = (k, i)
            if edge_ki in edge_dict:
                edge_idx = edge_dict[edge_ki]
                edge_angle_features[edge_idx].append(angle_feat)

        # 创建一个列表，用于存储增强后的边特征
        enhanced_edge_features = []

        for idx in range(edge_index.size(1)):
            original_feat = edge_features[idx]  # shape: [256]
            angle_feats = edge_angle_features[idx]
            if angle_feats:
                # 对所有相关的角度特征进行聚合，例如求平均
                angle_feats_tensor = torch.stack(angle_feats)  # shape: [num_angles, 120]
                aggregated_angle_feat = angle_feats_tensor.mean(dim=0)  # shape: [120]
                # 将原始边特征与聚合的角度特征拼接
                concatenated_feat = torch.cat([original_feat, aggregated_angle_feat], dim=0)  # shape: [256 + 120 = 376]
                # 通过线性层映射回原始维度
                enhanced_feat = self.angle_linear(concatenated_feat)  # shape: [256]
            else:
                # 如果没有对应的角度特征，只使用原始边特征
                enhanced_feat = original_feat  # shape: [256]
            enhanced_edge_features.append(enhanced_feat)

        # 将增强后的边特征转换为张量
        edge_features = torch.stack(enhanced_edge_features)  # shape: [num_edges, 256]

        # 处理无限边特征
        if not self.config.euclidean:
            inf_edge_index = data.inf_edge_index
            inf_feat = sum([data.inf_edge_attr[:, i] * pot for i, pot in enumerate(self.config.potentials)])
            inf_edge_features = self.inf_edge_embedding(inf_feat)
            inf_edge_features = self.infinite_bn(F.softplus(self.infinite_linear(inf_edge_features)))

        # 初始节点特征
        if self.config.charge_map:
            node_features = self.atom_embedding(torch.cat([data.x, data.g_feats], -1))
        else:
            node_features = self.atom_embedding(data.x)

        # 拼接边索引和边特征
        if not self.config.euclidean and not self.config.transformer:
            edge_index = torch.cat([data.edge_index, inf_edge_index], 1)
            edge_features = torch.cat([edge_features, inf_edge_features], 0)
                
        # 依次通过每层 Matformer 层
        for matformer_layer in self.matformer_layers:
            node_features = matformer_layer(node_features, edge_index, edge_features)

        # 通过卷积层
        for i in range(self.config.conv_layers):
            if not self.config.euclidean and self.config.transformer:
                local_node_features = self.conv_layers[i](node_features, edge_index, edge_features)
                inf_node_features = self.transformer_conv_layers[i](node_features, inf_edge_index, inf_edge_features)
                node_features = local_node_features + inf_node_features
            else:
                node_features = self.conv_layers[i](node_features, edge_index, edge_features)
        
        # 全局池化和输出层
        features = global_mean_pool(node_features, data.batch)
        features = self.fc(features)
        return torch.squeeze(self.fc_out(features))
