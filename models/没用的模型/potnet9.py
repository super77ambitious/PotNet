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

# 尝试用球谐函数加入键角
# 数据处理data2
# 这个应该是跑了50个epoch的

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


class PotNetConv(MessagePassing):
    def __init__(self, fc_features, angle_feature_dim, reduced_dim=64):
        """
        初始化 PotNetConv 层。

        参数：
        - fc_features: 节点和边特征的维度（整数，例如 256）
        - angle_feature_dim: 原始角度特征的维度（整数，例如 120）
        - reduced_dim: 降维后的角度特征维度（整数，默认 64）
        """
        super(PotNetConv, self).__init__(aggr='add', node_dim=0)
        self.fc_features = fc_features
        self.angle_feature_dim = angle_feature_dim
        self.reduced_dim = reduced_dim

        # 批归一化层
        self.bn = nn.BatchNorm1d(fc_features)
        self.bn_interaction = nn.BatchNorm1d(fc_features)

        # 角度特征降维层
        self.angle_dim_reduction = nn.Linear(angle_feature_dim, reduced_dim)

        # 更新 edge_attr_dim 和 input_dim
        self.edge_attr_dim = fc_features + reduced_dim  # 256 + 64 = 320
        self.input_dim = 2 * fc_features + self.edge_attr_dim  # 2*256 + 320 = 832

        # 非线性变换层
        self.nonlinear_full = nn.Sequential(
            nn.Linear(self.input_dim, fc_features),
            nn.SiLU(),
            nn.Linear(fc_features, fc_features)
        )
        self.nonlinear = nn.Sequential(
            nn.Linear(self.input_dim, fc_features),
            nn.SiLU(),
            nn.Linear(fc_features, fc_features),
        )

    def forward(self, x, edge_index, edge_attr, angle_output, idx_i, idx_j):
        """
        前向传播函数。

        参数：
        - x: 节点特征，形状 [num_nodes, fc_features]
        - edge_index: 边索引，形状 [2, num_edges]
        - edge_attr: 边特征，形状 [num_edges, fc_features]
        - angle_output: 角度特征，形状 [num_triplets, angle_feature_dim]
        - idx_i, idx_j: 三元组索引，形状 [num_triplets]

        返回：
        - 更新后的节点特征，形状 [num_nodes, fc_features]
        """

        # 聚合角度特征到边上
        angle_features_per_edge = self.aggregate_angle_features(
            x.size(0), edge_index, angle_output, idx_i, idx_j
        )  # [num_edges, angle_feature_dim]

        # 对角度特征降维
        angle_features_per_edge = self.angle_dim_reduction(angle_features_per_edge)  # [num_edges, reduced_dim]

        # 将边特征与降维后的角度特征连接
        edge_attr = torch.cat([edge_attr, angle_features_per_edge], dim=1)  # [num_edges, edge_attr_dim]

        # 执行消息传递和节点特征更新
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)  # [num_nodes, fc_features]

        # 返回更新后的节点特征
        return F.relu(x + self.bn(out))  # [num_nodes, fc_features]

    def message(self, x_i, x_j, edge_attr):
        """
        消息函数，用于计算从邻居节点传递的消息。

        参数：
        - x_i: 接收节点的特征，形状 [num_edges, fc_features]
        - x_j: 发送节点的特征，形状 [num_edges, fc_features]
        - edge_attr: 边特征，形状 [num_edges, edge_attr_dim]

        返回：
        - 消息，形状 [num_edges, fc_features]
        """

        # 拼接特征
        input = torch.cat((x_i, x_j, edge_attr), dim=1)  # [num_edges, input_dim]

        # 计算交互得分
        score = torch.sigmoid(self.bn_interaction(self.nonlinear_full(input)))  # [num_edges, fc_features]

        # 计算消息
        message = score * self.nonlinear(input)  # [num_edges, fc_features]

        return message  # [num_edges, fc_features]

    def aggregate(self, inputs, index):
        """
        聚合函数，用于聚合来自邻居的消息。

        参数：
        - inputs: 来自邻居的消息，形状 [num_edges, fc_features]
        - index: 接收节点的索引，形状 [num_edges]

        返回：
        - 聚合后的消息，形状 [num_nodes, fc_features]
        """
        return scatter_mean(inputs, index, dim=0, dim_size=None)  # [num_nodes, fc_features]

    def aggregate_angle_features(self, num_nodes, edge_index, angle_output, idx_i, idx_j):
        """
        将角度特征聚合到对应的边上。

        参数：
        - num_nodes: 节点数量（整数）
        - edge_index: 边索引，形状 [2, num_edges]
        - angle_output: 角度特征，形状 [num_triplets, angle_feature_dim]
        - idx_i, idx_j: 三元组索引，形状 [num_triplets]

        返回：
        - 每条边对应的角度特征，形状 [num_edges, angle_feature_dim]
        """

        num_edges = edge_index.size(1)
        angle_feature_dim = angle_output.size(1)

        # 创建稀疏张量，映射节点对到边索引
        edge_idx = torch.arange(num_edges, device=edge_index.device)
        adj_t = SparseTensor(
            row=edge_index[0], col=edge_index[1], value=edge_idx,
            sparse_sizes=(num_nodes, num_nodes)
        )

        # 获取每个三元组对应的边索引
        edge_indices = adj_t[idx_i, idx_j].to_dense().long()  # [num_triplets]

        # 过滤有效的边
        valid_mask = edge_indices >= 0
        valid_edge_indices = edge_indices[valid_mask]  # [num_valid_triplets]
        valid_angle_output = angle_output[valid_mask]  # [num_valid_triplets, angle_feature_dim]

        # 使用 scatter_mean 聚合角度特征到边上
        angle_features_per_edge = scatter_mean(
            valid_angle_output, valid_edge_indices, dim=0, dim_size=num_edges
        )  # [num_edges, angle_feature_dim]

        # 对于没有角度特征的边，填充零向量
        missing_edges = num_edges - angle_features_per_edge.size(0)
        if missing_edges > 0:
            zeros = torch.zeros(missing_edges, angle_feature_dim, device=angle_output.device)
            angle_features_per_edge = torch.cat([angle_features_per_edge, zeros], dim=0)

        return angle_features_per_edge  # [num_edges, angle_feature_dim]

    
#     def aggregate_angle_features(self, num_nodes, edge_index, angle_output, idx_i, idx_j):
#         num_edges = edge_index.size(1)
#         angle_feature_dim = angle_output.size(1)
#         device = edge_index.device

#         # 创建边映射张量
#         edge_map = -torch.ones((num_nodes, num_nodes), dtype=torch.long, device=device)
#         edge_map[edge_index[0], edge_index[1]] = torch.arange(num_edges, device=device)

#         # 获取每个三元组对应的边索引
#         edge_indices_tensor = edge_map[idx_i, idx_j]  # [num_triplets]

#         # 过滤有效的边
#         valid_mask = edge_indices_tensor >= 0
#         valid_edge_indices = edge_indices_tensor[valid_mask]  # [num_valid_triplets]
#         valid_angle_output = angle_output[valid_mask]         # [num_valid_triplets, angle_feature_dim]

#         # 使用 scatter_mean 聚合角度特征到边上
#         from torch_scatter import scatter_mean
#         angle_features_per_edge = torch.zeros(num_edges, angle_feature_dim, device=device)
#         angle_features_per_edge = scatter_mean(
#             valid_angle_output, valid_edge_indices, dim=0, out=angle_features_per_edge
#         )

#         return angle_features_per_edge  # [num_edges, angle_feature_dim]




    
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

        # self.conv_layers = nn.ModuleList(
        #     [
        #         PotNetConv(config.fc_features)
        #         for _ in range(config.conv_layers)
        #     ]
        # )
        # 初始化 PotNetConv 层
        self.conv_layers = nn.ModuleList([
            PotNetConv(fc_features=256, angle_feature_dim=120, reduced_dim=64)
            for _ in range(self.config.conv_layers)
        ])

        if not config.euclidean and config.transformer:
            self.transformer_conv_layers = nn.ModuleList(
                [
                    TransformerConv(config.fc_features, config.fc_features)
                    for _ in range(config.conv_layers)
                ]
            )
            
        # Matformer 层
        # 定义三层 Matformer 层
        self.matformer_layers = nn.ModuleList(
            [MatformerLayer(input_dim=config.output_dim, output_dim=config.output_dim) for _ in range(3)]
        )
        
        # 初始化 anglePBC 层
        self.angle_layer = anglePBC(num_spherical=3, num_radial=40, cutoff=8.0)
        

        self.fc = nn.Sequential(
            nn.Linear(config.fc_features, config.fc_features), ShiftedSoftplus()
        )

        self.fc_out = nn.Linear(config.output_dim, config.output_features)
    
    def forward(self, data, print_data=False):
        R = data.Rz  # [总节点数, 3]
        idx_i = data.idx_i
        idx_j = data.idx_j
        idx_k = data.idx_k
        shift_j = data.shift_j
        shift_k = data.shift_k
        edge_i = data.edge_i
        edge_j = data.edge_j
        shift_edges = data.shift_edges
        batch = data.batch  # [总节点数]

        # 打印 data.L 的形状
        # print(f"data.L shape: {data.L.shape}")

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
        node_batch = batch  # [总节点数]

        # 获取每条边和每个三元组所属的样本索引
        edge_batch = node_batch[edge_i]      # [总边数]
        triplet_batch = node_batch[idx_i]    # [总三元组数]

        # 构建 L_edges 和 L_triplets
        L_edges = L_list_tensor[edge_batch]        # [总边数, 3, 3]
        L_triplets = L_list_tensor[triplet_batch]  # [总三元组数, 3, 3]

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

        angle_output = self.angle_layer(angle_inputs)

        # fixed edge features: RBF-expanded bondlengths
        edge_index = data.edge_index
        if self.config.euclidean:
            edge_features = self.edge_embedding(data.edge_attr)
        else:
            edge_features = self.edge_embedding(-0.75 / data.edge_attr)
        
        if not self.config.euclidean:
            inf_edge_index = data.inf_edge_index
            inf_feat = sum([data.inf_edge_attr[:, i] * pot for i, pot in enumerate(self.config.potentials)])
            inf_edge_features = self.inf_edge_embedding(inf_feat)
            inf_edge_features = self.infinite_bn(F.softplus(self.infinite_linear(inf_edge_features)))

        # initial node features: atom feature network...
        if self.config.charge_map:
            node_features = self.atom_embedding(torch.cat([data.x, data.g_feats], -1))
        else:
            node_features = self.atom_embedding(data.x)

        if not self.config.euclidean and not self.config.transformer:
            edge_index = torch.cat([data.edge_index, inf_edge_index], 1)
            edge_features = torch.cat([edge_features, inf_edge_features], 0)
            
            
        # 依次通过每层 Matformer 层
        for matformer_layer in self.matformer_layers:
            node_features = matformer_layer(node_features, edge_index, edge_features)

        # 在 forward 方法中
        for i in range(self.config.conv_layers):
            node_features = self.conv_layers[i](
                node_features, edge_index, edge_features, angle_output, idx_i, idx_j
            )      
           
        # 经过 Matformer 层
        node_features = self.matformer_layer(node_features, edge_index, edge_features)

        features = global_mean_pool(node_features, data.batch)
        features = self.fc(features)
        return torch.squeeze(self.fc_out(features))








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
