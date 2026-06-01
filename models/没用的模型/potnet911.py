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
from torch_scatter import scatter_mean

# 尝试用球谐函数加入键角
# 使用方法一

# 7599it [05:20, 23.70it/s]
# Test time(s): 324.1790521144867
# Test MAE: 0.06904031661326103
import warnings

# 忽略所有警告
warnings.filterwarnings("ignore")

# 或者，只忽略特定的 UserWarning
warnings.filterwarnings("ignore", category=UserWarning)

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
        # print(f"Q shape: {Q.shape}")
        # print(f"K_i shape: {K_i.shape}")
        # print(f"K_j shape: {K_j.shape}")
        # print(f"e_h_ij shape: {e_h_ij.shape}")

        # Calculate q_h_ij and k_h_ij
        q_h_ij = torch.cat([Q[edge_index[0]], Q[edge_index[0]], Q[edge_index[0]]], dim=-1)  # (E, 3 * output_dim)
        k_h_ij = torch.cat([K_i[edge_index[0]], K_j, e_h_ij], dim=-1)  # (E, 3 * output_dim)

        # Debug prints to verify dimensions after concatenation
        # print(f"q_h_ij shape: {q_h_ij.shape}")
        # print(f"k_h_ij shape: {k_h_ij.shape}")

        # Compute αh_ij without using softmax (as per your description)
        alpha_h_ij = q_h_ij * k_h_ij  # Hadamard Product, (E, 3 * output_dim)
        # print(f"alpha_h_ij shape before scaling: {alpha_h_ij.shape}")

        # alpha_h_ij = alpha_h_ij / math.sqrt(output_dim)  # Scale by sqrt(dk)
        alpha_h_ij = alpha_h_ij / math.sqrt(self.output_dim)
        alpha_h_ij = self.layer_norm(alpha_h_ij)  # Layer normalization

        # Debug print to verify the shape after normalization
        # print(f"alpha_h_ij shape after normalization: {alpha_h_ij.shape}")
        
        # After computing alpha_h_ij:
        # print(f"alpha_h_ij shape before projection: {alpha_h_ij.shape}")

        # Project alpha_h_ij to match the output dimension
        alpha_h_ij = self.LNreduce(alpha_h_ij)  # Reduce to (E, output_dim)
        # print(f"alpha_h_ij shape after projection: {alpha_h_ij.shape}")

        # Step 2: Compute edge message mh_ij
        V_i = self.LNV(node_features)  # (N, output_dim)
        V_j = self.LNV(node_features[edge_index[1]])  # (E, output_dim)
        e_h_ij = self.LNE(edge_features)  # Ensure this has the same (E, output_dim)

        # Debug prints for value vectors
        # print(f"V_i shape: {V_i.shape}")
        # print(f"V_j shape: {V_j.shape}")
        # print(f"e_h_ij shape: {e_h_ij.shape}")

        msg_input = torch.cat([V_i[edge_index[0]], V_j, e_h_ij], dim=-1)  # (E, 3 * output_dim)
        # Ensure all tensors have the same size before concatenation
       
        # print(f"msg_input shape: {msg_input.shape}")

        msg_h_ij = torch.sigmoid(alpha_h_ij) * self.LNupdate(msg_input)  # (E, output_dim)
       
        # Debug print to verify the shape of the message
        # print(f"msg_h_ij shape: {msg_h_ij.shape}")

        # Step 3: Aggregate messages and update node features
        msg_i = torch.zeros_like(node_features)
        msg_i = msg_i.index_add_(0, edge_index[0], self.LNmsg(msg_h_ij))  # Aggregating messages from all edges
        # print(f"msg_i shape after aggregation: {msg_i.shape}")

        # Update node features
        node_features = self.LNfea(node_features) + F.relu(self.batch_norm(msg_i))  # (N, output_dim)
        # print(f"node_features shape after update: {node_features.shape}")

        return node_features

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_sparse import SparseTensor
from torch_scatter import scatter_mean


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing

class PotNetConv(MessagePassing):
    def __init__(self, fc_features, angle_feature_dim, reduced_dim):
        super(PotNetConv, self).__init__(node_dim=0)
        self.bn = nn.BatchNorm1d(fc_features)
        self.bn_interaction = nn.BatchNorm1d(fc_features)

        # 总的边特征维度
        total_edge_feature_dim = fc_features + angle_feature_dim  # 256 + 256 = 512

        # 使用线性层将边特征降维
        self.edge_mlp = nn.Sequential(
            nn.Linear(total_edge_feature_dim, reduced_dim),
            nn.SiLU(),
            nn.Linear(reduced_dim, fc_features)
        )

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
            edge_index, x=x, edge_attr=edge_attr
        )
        return F.relu(x + self.bn(out))

    def message(self, x_i, x_j, edge_attr):
        # edge_attr 已经是拼接后的边特征，形状为 [num_edges, 512]
        # edge_attr_transformed = self.edge_mlp(edge_attr)  # [num_edges, 256]
        concatenated = torch.cat((x_i, x_j, edge_attr), dim=1)  # [num_edges, 3 * 256]

        score = torch.sigmoid(self.bn_interaction(self.nonlinear_full(concatenated)))
        return score * self.nonlinear(concatenated)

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


class PotNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # 节点嵌入
        if not config.charge_map:
            self.atom_embedding = nn.Linear(
                config.atom_input_features, config.fc_features
            )
        else:
            self.atom_embedding = nn.Linear(
                config.atom_input_features + 10, config.fc_features
            )

        # 局部边嵌入
        self.edge_embedding = nn.Sequential(
            RBFExpansion(
                vmin=config.rbf_min,
                vmax=config.rbf_max,
                bins=config.fc_features,
            ),
            nn.Linear(config.fc_features, config.fc_features),
            nn.SiLU(),
        )

        # 无限势能边嵌入
        if not self.config.euclidean:
            self.inf_edge_embedding = RBFExpansion(
                vmin=config.rbf_min,
                vmax=config.rbf_max,
                bins=config.inf_edge_features,
                type='multiquadric'
            )

            self.infinite_linear = nn.Linear(config.inf_edge_features, config.fc_features)
            self.infinite_bn = nn.BatchNorm1d(config.fc_features)

        # 卷积层
        self.conv_layers = nn.ModuleList([
            PotNetConv(fc_features=256, angle_feature_dim=256, reduced_dim=64)
            for _ in range(self.config.conv_layers)
        ])

        # 可选的 Transformer 卷积层
        if not self.config.euclidean and self.config.transformer:
            self.transformer_conv_layers = nn.ModuleList([
                TransformerConv(config.fc_features, config.fc_features)
                for _ in range(self.config.conv_layers)
            ])

        # Matformer 层
        
        # Matformer 层
        # Define the Matformer layer after the convolution layers (using config.output_dim)
        self.matformer_layer = MatformerLayer(input_dim=config.output_dim, output_dim=config.output_dim)
        # self.matformer_layers = nn.ModuleList(
        #     [MatformerLayer(input_dim=config.output_dim, output_dim=config.output_dim) for _ in range(3)]
        # )

        # 线性层用于转换角度嵌入维度
        self.angle_linear = nn.Linear(120, 256)

        # 投影层，将拼接后的边特征从 512 映射回 256
        self.edge_projection = nn.Linear(512, 256)

        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(config.fc_features, config.fc_features), ShiftedSoftplus()
        )
        self.fc_out = nn.Linear(config.output_dim, config.output_features)

        # 初始化 anglePBC 层
        self.angle_layer = anglePBC(num_spherical=3, num_radial=40, cutoff=8.0)
        
        
    def forward(self, data, print_data=False):
        # 初始节点特征
        if self.config.charge_map:
            node_features = self.atom_embedding(torch.cat([data.x, data.g_feats], -1))
        else:
            node_features = self.atom_embedding(data.x)

        # 初始边特征
        if self.config.euclidean:
            edge_features = self.edge_embedding(data.edge_attr)
        else:
            edge_features = self.edge_embedding(-0.75 / data.edge_attr)

        if not self.config.euclidean:
            inf_feat = sum([data.inf_edge_attr[:, i] * pot for i, pot in enumerate(self.config.potentials)])
            inf_edge_features = self.inf_edge_embedding(inf_feat)
            inf_edge_features = self.infinite_bn(F.softplus(self.infinite_linear(inf_edge_features)))

        if not self.config.euclidean and not self.config.transformer:
            edge_index = torch.cat([data.edge_index, data.inf_edge_index], dim=1)  # [2, num_edges]
            edge_features = torch.cat([edge_features, inf_edge_features], dim=0)  # [num_edges, 256]

        # 构建角度嵌入
        R = data.Rz  # [num_nodes, 3]
        idx_i = data.idx_i
        idx_j = data.idx_j
        idx_k = data.idx_k
        shift_j = data.shift_j
        shift_k = data.shift_k
        edge_i = data.edge_i
        edge_j = data.edge_j
        shift_edges = data.shift_edges
        batch = data.batch  # [num_nodes]

        # 处理 L_list_tensor
        if data.L.dim() == 2 and data.L.size(0) % 3 == 0:
            # 形状为 [batch_size * 3, 3]
            batch_size = data.L.size(0) // 3
            L_list_tensor = data.L.view(batch_size, 3, 3)
        elif data.L.dim() == 3:
            # 形状为 [batch_size, 3, 3]
            L_list_tensor = data.L
        else:
            raise ValueError(f"Unexpected shape of data.L: {data.L.shape}")

        # 获取每个节点所属的样本索引
        node_batch = batch  # [num_nodes]

        # 获取每条边和每个三元组所属的样本索引
        edge_batch = node_batch[edge_i]      # [num_edges]
        triplet_batch = node_batch[idx_i]    # [num_triplets]

        # 构建 L_edges 和 L_triplets
        L_edges = L_list_tensor[edge_batch]        # [num_edges, 3, 3]
        L_triplets = L_list_tensor[triplet_batch]  # [num_triplets, 3, 3]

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

        # 计算角度嵌入
        angle_output = self.angle_layer(angle_inputs)  # [num_triplets, 120]

        # 映射角度嵌入到边
        # 获取局部边的数量
        num_local_edges = data.edge_index.size(1)
        num_inf_edges = data.inf_edge_index.size(1)
        num_edges = num_local_edges + num_inf_edges

        # 创建唯一的边标识符
        num_nodes = data.x.size(0)
        edge_id_local = data.edge_index[0] * num_nodes + data.edge_index[1]  # [num_local_edges]
        edge_id_local = edge_id_local.to(angle_output.device)

        # 创建边的映射张量（向量化方法）
        max_edge_id = num_nodes * num_nodes
        edge_map = torch.full((max_edge_id,), -1, dtype=torch.long, device=angle_output.device)
        edge_map[edge_id_local] = torch.arange(num_local_edges, device=angle_output.device)

        # 对于每个 triplet，找到对应的两个边 (idx_i, idx_j) 和 (idx_i, idx_k)
        triplet_edges1 = data.idx_i * num_nodes + data.idx_j  # [num_triplets]
        triplet_edges1 = triplet_edges1.to(angle_output.device)
        triplet_edges2 = data.idx_i * num_nodes + data.idx_k  # [num_triplets]
        triplet_edges2 = triplet_edges2.to(angle_output.device)

        # 查找边索引
        triplet_edge_indices1 = edge_map[triplet_edges1]  # [num_triplets]
        triplet_edge_indices2 = edge_map[triplet_edges2]  # [num_triplets]

        # 过滤无效边（不存在的边）
        valid_mask1 = triplet_edge_indices1 != -1
        valid_mask2 = triplet_edge_indices2 != -1

        valid_triplet_edge_indices1 = triplet_edge_indices1[valid_mask1]  # [valid_triplets1]
        valid_triplet_edge_indices2 = triplet_edge_indices2[valid_mask2]  # [valid_triplets2]

        valid_angle_output1 = angle_output[valid_mask1]  # [valid_triplets1, 120]
        valid_angle_output2 = angle_output[valid_mask2]  # [valid_triplets2, 120]

        # 聚合角度嵌入到边上
        # 合并有效的边索引和角度嵌入
        all_valid_triplet_edge_indices = torch.cat([valid_triplet_edge_indices1, valid_triplet_edge_indices2], dim=0)  # [valid_triplets1 + valid_triplets2]
        all_valid_angle_output = torch.cat([valid_angle_output1, valid_angle_output2], dim=0)  # [valid_triplets1 + valid_triplets2, 120]

        # 聚合（平均）
        edge_angle_features = scatter_mean(
            all_valid_angle_output,
            all_valid_triplet_edge_indices,
            dim=0,
            dim_size=num_local_edges
        )  # [num_local_edges, 120]

        # 将角度嵌入转换为 256 维
        edge_angle_features_transformed = self.angle_linear(edge_angle_features)  # [num_local_edges, 256]

        # 对于无限势能边，角度嵌入赋零值
        inf_edge_angle_features = torch.zeros((num_inf_edges, 256), device=angle_output.device)  # [num_inf_edges, 256]

        # 拼接局部边和无限势能边的角度嵌入
        all_edge_angle_features = torch.cat([edge_angle_features_transformed, inf_edge_angle_features], dim=0)  # [num_edges, 256]

        # 将转换后的角度嵌入与原有的边特征拼接
        edge_features = torch.cat([edge_features, all_edge_angle_features], dim=1)  # [num_edges, 512]

        # 投影回 256 维
        edge_features = self.edge_projection(edge_features)  # [num_edges, 256]

        # 合并边索引（已在之前处理）
        edge_index = torch.cat([data.edge_index, data.inf_edge_index], dim=1)  # [2, num_edges]

        # 依次通过每层 Matformer 层
        # for matformer_layer in self.matformer_layers:
        #     node_features = matformer_layer(node_features, edge_index, edge_features)

        # 进行卷积层
        for conv in self.conv_layers:
            node_features = conv(node_features, edge_index, edge_features)
            
        # 经过 Matformer 层
        node_features = self.matformer_layer(node_features, edge_index, edge_features)

        # 全局池化
        features = global_mean_pool(node_features, data.batch)

        # 全连接层
        features = self.fc(features)

        # 输出层
        return torch.squeeze(self.fc_out(features))

        
#     def forward(self, data, print_data=False):
#         # 初始节点特征
#         if self.config.charge_map:
#             node_features = self.atom_embedding(torch.cat([data.x, data.g_feats], -1))
#         else:
#             node_features = self.atom_embedding(data.x)
#         print(f"node_features shape: {node_features.shape}")

#         # 初始边特征
#         if self.config.euclidean:
#             edge_features = self.edge_embedding(data.edge_attr)
#         else:
#             edge_features = self.edge_embedding(-0.75 / data.edge_attr)
#         print(f"edge_features shape (after initial embedding): {edge_features.shape}")

#         # 无限势能边特征
#         if not self.config.euclidean:
#             inf_feat = sum([data.inf_edge_attr[:, i] * pot for i, pot in enumerate(self.config.potentials)])
#             inf_edge_features = self.inf_edge_embedding(inf_feat)
#             inf_edge_features = self.infinite_bn(F.softplus(self.infinite_linear(inf_edge_features)))
#             print(f"inf_edge_features shape: {inf_edge_features.shape}")

#         # 拼接边特征
#         if not self.config.euclidean and not self.config.transformer:
#             edge_index = torch.cat([data.edge_index, data.inf_edge_index], dim=1)  # [2, num_edges]
#             edge_features = torch.cat([edge_features, inf_edge_features], dim=0)  # [num_edges, 256]
#             print(f"edge_index shape (after concatenation): {edge_index.shape}")
#             print(f"edge_features shape (after concatenation): {edge_features.shape}")

#         # 构建角度嵌入的输入
#         R = data.Rz  # [num_nodes, 3]
#         print(f"R shape: {R.shape}")
#         idx_i, idx_j, idx_k = data.idx_i, data.idx_j, data.idx_k
#         shift_j, shift_k = data.shift_j, data.shift_k
#         edge_i, edge_j = data.edge_i, data.edge_j
#         shift_edges = data.shift_edges
#         batch = data.batch  # [num_nodes]

#         # 构建 L_list_tensor
#         if data.L.dim() == 2 and data.L.size(0) % 3 == 0:
#             batch_size = data.L.size(0) // 3
#             L_list_tensor = data.L.view(batch_size, 3, 3)
#         elif data.L.dim() == 3:
#             L_list_tensor = data.L
#         else:
#             raise ValueError(f"Unexpected shape of data.L: {data.L.shape}")
#         print(f"L_list_tensor shape: {L_list_tensor.shape}")

#         # 边和三元组的样本索引
#         node_batch = batch
#         edge_batch = node_batch[edge_i]
#         triplet_batch = node_batch[idx_i]
#         print(f"edge_batch shape: {edge_batch.shape}")
#         print(f"triplet_batch shape: {triplet_batch.shape}")

#         # 构建 L_edges 和 L_triplets
#         L_edges = L_list_tensor[edge_batch]
#         L_triplets = L_list_tensor[triplet_batch]
#         print(f"L_edges shape: {L_edges.shape}")
#         print(f"L_triplets shape: {L_triplets.shape}")

#         # 构建 anglePBC 的输入
#         angle_inputs = {
#             'R': R,
#             'edge_i': edge_i,
#             'edge_j': edge_j,
#             'shift_edges': shift_edges,
#             'L_edges': L_edges,
#             'idx_i': idx_i,
#             'idx_j': idx_j,
#             'idx_k': idx_k,
#             'shift_j': shift_j,
#             'shift_k': shift_k,
#             'L_triplets': L_triplets
#         }

#         # 计算角度嵌入
#         angle_output = self.angle_layer(angle_inputs)
#         print(f"angle_output shape: {angle_output.shape}")

#         # 映射角度嵌入到边
#         # 映射角度嵌入到边
#         num_local_edges = data.edge_index.size(1)
#         num_inf_edges = data.inf_edge_index.size(1)
#         num_edges = num_local_edges + num_inf_edges
#         num_nodes = data.x.size(0)

#         print(f"num_local_edges: {num_local_edges}")
#         print(f"num_inf_edges: {num_inf_edges}")
#         print(f"num_edges (total): {num_edges}")
#         print(f"num_nodes: {num_nodes}")

#         # 创建唯一的局部边标识符
#         edge_id_local = data.edge_index[0] * num_nodes + data.edge_index[1]
#         print(f"edge_id_local shape: {edge_id_local.shape}")
#         print(f"edge_id_local: {edge_id_local}")

#         # 创建边的映射张量（向量化方法）
#         max_edge_id = num_nodes * num_nodes
#         edge_map = torch.full((max_edge_id,), -1, dtype=torch.long, device=angle_output.device)
#         edge_map[edge_id_local] = torch.arange(num_local_edges, device=angle_output.device)
#         print(f"edge_map shape: {edge_map.shape}")
#         print(f"edge_map: {edge_map}")

#         # 对于每个三元组，找到对应的两个边 (idx_i, idx_j) 和 (idx_i, idx_k)
#         triplet_edges1 = data.idx_i * num_nodes + data.idx_j
#         triplet_edges2 = data.idx_i * num_nodes + data.idx_k
#         print(f"triplet_edges1 shape: {triplet_edges1.shape}")
#         print(f"triplet_edges1: {triplet_edges1}")
#         print(f"triplet_edges2 shape: {triplet_edges2.shape}")
#         print(f"triplet_edges2: {triplet_edges2}")

#         # 查找边索引
#         triplet_edge_indices1 = edge_map[triplet_edges1]
#         triplet_edge_indices2 = edge_map[triplet_edges2]
#         print(f"triplet_edge_indices1 shape: {triplet_edge_indices1.shape}")
#         print(f"triplet_edge_indices1: {triplet_edge_indices1}")
#         print(f"triplet_edge_indices2 shape: {triplet_edge_indices2.shape}")
#         print(f"triplet_edge_indices2: {triplet_edge_indices2}")

#         # 过滤无效边（不存在的边）
#         valid_mask1 = triplet_edge_indices1 != -1
#         valid_mask2 = triplet_edge_indices2 != -1
#         valid_triplet_edge_indices1 = triplet_edge_indices1[valid_mask1]
#         valid_triplet_edge_indices2 = triplet_edge_indices2[valid_mask2]
#         valid_angle_output1 = angle_output[valid_mask1]
#         valid_angle_output2 = angle_output[valid_mask2]

#         print(f"valid_triplet_edge_indices1 shape: {valid_triplet_edge_indices1.shape}")
#         print(f"valid_triplet_edge_indices1: {valid_triplet_edge_indices1}")
#         print(f"valid_triplet_edge_indices2 shape: {valid_triplet_edge_indices2.shape}")
#         print(f"valid_triplet_edge_indices2: {valid_triplet_edge_indices2}")
#         print(f"valid_angle_output1 shape: {valid_angle_output1.shape}")
#         print(f"valid_angle_output1: {valid_angle_output1}")
#         print(f"valid_angle_output2 shape: {valid_angle_output2.shape}")
#         print(f"valid_angle_output2: {valid_angle_output2}")

#         # 合并有效的边索引和角度嵌入
#         all_valid_triplet_edge_indices = torch.cat([valid_triplet_edge_indices1, valid_triplet_edge_indices2], dim=0)
#         all_valid_angle_output = torch.cat([valid_angle_output1, valid_angle_output2], dim=0)

#         print(f"all_valid_triplet_edge_indices shape: {all_valid_triplet_edge_indices.shape}")
#         print(f"all_valid_triplet_edge_indices: {all_valid_triplet_edge_indices}")
#         print(f"all_valid_angle_output shape: {all_valid_angle_output.shape}")
#         print(f"all_valid_angle_output: {all_valid_angle_output}")


#         edge_angle_features = scatter_mean(
#             all_valid_angle_output,
#             all_valid_triplet_edge_indices,
#             dim=0,
#             dim_size=num_local_edges
#         )
#         print(f"edge_angle_features shape (after scatter_mean): {edge_angle_features.shape}")

#         edge_angle_features_transformed = self.angle_linear(edge_angle_features)
#         print(f"edge_angle_features_transformed shape: {edge_angle_features_transformed.shape}")
        
#         inf_edge_angle_features = torch.zeros((num_inf_edges, 256), device=angle_output.device)
#         print(f"inf_edge_angle_features shape: {inf_edge_angle_features.shape}")
        
#         all_edge_angle_features = torch.cat([edge_angle_features_transformed, inf_edge_angle_features], dim=0)
#         print(f"all_edge_angle_features shape: {all_edge_angle_features.shape}")

#         edge_features = torch.cat([edge_features, all_edge_angle_features], dim=1)
#         print(f"拼接之前edge_features shape: {edge_features.shape}")
        
#         edge_features = self.edge_projection(edge_features)
#         print(f"edge_features shape (final): {edge_features.shape}")

#         edge_index = torch.cat([data.edge_index, data.inf_edge_index], dim=1)

#         for matformer_layer in self.matformer_layers:
#             node_features = matformer_layer(node_features, edge_index, edge_features)
#             print(f"node_features shape (after matformer layer): {node_features.shape}")

#         for conv in self.conv_layers:
#             node_features = conv(node_features, edge_index, edge_features)
#             print(f"node_features shape (after convolution layer): {node_features.shape}")

#         features = global_mean_pool(node_features, data.batch)
#         print(f"features shape (after global mean pool): {features.shape}")

#         features = self.fc(features)
#         print(f"features shape (after fc layer): {features.shape}")

#         output = torch.squeeze(self.fc_out(features))
#         print(f"output shape: {output.shape}")

#         return output


# 打印输出测试？
#     def forward(self, data):
#         R = data.Rz  # [总节点数, 3]
#         idx_i = data.idx_i
#         idx_j = data.idx_j
#         idx_k = data.idx_k
#         shift_j = data.shift_j
#         shift_k = data.shift_k
#         edge_i = data.edge_i
#         edge_j = data.edge_j
#         shift_edges = data.shift_edges
#         batch = data.batch  # [总节点数]

#         # 打印 data.L 的形状和部分内容
#         print(f"data.L shape: {data.L.shape}\n")
#         print(f"data.L (部分): {data.L[:10]}\n")  # 打印前 3 项

#         # 处理 L_list_tensor
#         if data.L.dim() == 2 and data.L.size(0) % 3 == 0:
#             # 形状为 [batch_size * 3, 3]
#             batch_size = data.L.size(0) // 3
#             L_list_tensor = data.L.view(batch_size, 3, 3)
#         elif data.L.dim() == 3:
#             # 形状为 [batch_size, 3, 3]
#             L_list_tensor = data.L
#         else:
#             raise ValueError(f"Unexpected shape of data.L: {data.L.shape}")

#         # 获取每个节点所属的样本索引
#         node_batch = batch  # [总节点数]

#         # 打印节点数据
#         print(f"R (原子坐标) shape: {R.shape}\n")
#         print(f"R (部分): {R[:10]}\n")  # 打印前 3 个原子的坐标

#         print(f"idx_i shape: {idx_i.shape}, idx_j shape: {idx_j.shape}, idx_k shape: {idx_k.shape}\n")
#         print(f"idx_i (部分): {idx_i[:10]}\nidx_j (部分): {idx_j[:10]}\nidx_k (部分): {idx_k[:10]}\n")  # 前 5 项

#         print(f"shift_j shape: {shift_j.shape}, shift_k shape: {shift_k.shape}\n")
#         print(f"shift_j (部分): {shift_j[:7]}\nshift_k (部分): {shift_k[:7]}\n")  # 前 3 项

#         print(f"edge_i shape: {edge_i.shape}, edge_j shape: {edge_j.shape}\n")
#         print(f"edge_i (部分): {edge_i[:10]}\nedge_j (部分): {edge_j[:10]}\n")  # 前 5 项

#         print(f"shift_edges shape: {shift_edges.shape}\n")
#         print(f"shift_edges (部分): {shift_edges[:10]}\n")  # 前 3 项

#         print(f"batch shape: {batch.shape}\n")
#         print(f"batch (部分): {batch[:100]}\n")  # 前 10 项

#         # 获取每条边和每个三元组所属的样本索引
#         edge_batch = node_batch[edge_i]      # [总边数]
#         triplet_batch = node_batch[idx_i]    # [总三元组数]

#         # 打印边和三元组的样本索引
#         print(f"edge_batch shape: {edge_batch.shape}\n")
#         print(f"edge_batch (部分): {edge_batch[:10]}\n")  # 前 5 项

#         print(f"triplet_batch shape: {triplet_batch.shape}\n")
#         print(f"triplet_batch (部分): {triplet_batch[:10]}\n")  # 前 5 项

#         # 构建 L_edges 和 L_triplets
#         L_edges = L_list_tensor[edge_batch]        # [总边数, 3, 3]
#         L_triplets = L_list_tensor[triplet_batch]  # [总三元组数, 3, 3]

#         # 打印 L_edges 和 L_triplets 的形状和值
#         print(f"L_list_tensor shape: {L_list_tensor.shape}\n")
#         print(f"L_list_tensor (部分): {L_list_tensor[:10]}\n")  # 前 3 项

#         print(f"L_edges shape: {L_edges.shape}\n")
#         print(f"L_edges (部分): {L_edges[:10]}\n")  # 前 3 项

#         print(f"L_triplets shape: {L_triplets.shape}\n")
#         print(f"L_triplets (部分): {L_triplets[:10]}\n")  # 前 3 项

#         # 返回需要的输出或进行后续计算
#         return R 
