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
import torch_scatter

from torch_scatter import scatter_mean

# 2. 为了引入多头自注意力机制，将 node_angle_features 与 node_features 通过注意力机制进行整合
# 使用多头注意力计算最终节点特征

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
            
        # Matformer 层
        # Define the Matformer layer after the convolution layers (using config.output_dim)
        # self.matformer_layer = MatformerLayer(input_dim=config.output_dim, output_dim=config.output_dim)
        
        # 定义三层 Matformer 层
        self.matformer_layers = nn.ModuleList(
            [MatformerLayer(input_dim=config.output_dim, output_dim=config.output_dim) for _ in range(3)]
        )
        
        # 初始化 anglePBC 层
        self.angle_layer = anglePBC(num_spherical=3, num_radial=40, cutoff=8.0)
        
        # 定义线性层，将维度从 256+120=376 转换为 92
        # self.dim_reduction = nn.Linear(376, 256)
        
         # 定义线性层，将 node_angle_features 从 120 维映射到 256 维
        # 定义多头注意力层，用于将 node_angle_features 映射到与 node_features 一致的 256 维
        self.attention = nn.MultiheadAttention(embed_dim=256, num_heads=4)

        # 用于将 node_angle_features 从 120 映射到 256 维，以便与 node_features 对齐
        self.W_alpha = nn.Linear(120, 256)
        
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
        
        print(f"angle_output shape：{angle_output.shape}\n")
        
        node_angle_features = torch_scatter.scatter_mean(angle_output, idx_i, dim=0)
        print(f"聚合后的节点特征node_angle_features shape：{node_angle_features.shape}\n")
        
        # initial node features: atom feature network...
        if self.config.charge_map:
            node_features = self.atom_embedding(torch.cat([data.x, data.g_feats], -1))
        else:
            node_features = self.atom_embedding(data.x)
            
        print(f"拼接前的节点特征：{node_features.shape}\n")       # 接前的节点特征：torch.Size([631, 256])
        
        # 确保 `node_angle_features` 的节点数量与 `node_features` 匹配
        if node_angle_features.shape[0] < node_features.shape[0]:
            # 填充 `node_angle_features`，以便它的第一个维度与 `node_features` 匹配
            padding = (0, 0, 0, node_features.shape[0] - node_angle_features.shape[0])
            node_angle_features = F.pad(node_angle_features, padding)
        elif node_angle_features.shape[0] > node_features.shape[0]:
            # 裁剪 `node_angle_features`，使其第一个维度与 `node_features` 一致
            node_angle_features = node_angle_features[:node_features.shape[0], :]

#         # 现在可以安全地进行拼接
#         node_features = torch.cat([node_features, node_angle_features], dim=-1)
#         print(f"拼接后的节点特征 shape：{node_features.shape}\n")  # 拼接后的节点特征 shape：torch.Size([631, 376])
        
#         # 应用线性层进行维度转换
#         node_features = self.dim_reduction(node_features)  
        
        # 将 node_angle_features 映射到 256 维
        mapped_angle_features = self.W_alpha(node_angle_features)

        # 应用多头注意力机制
        # 将 node_features 和 mapped_angle_features 增加 batch 维度
        node_features = node_features.unsqueeze(0)  # [1, N, 256]
        mapped_angle_features = mapped_angle_features.unsqueeze(0)  # [1, N, 256]

        # 使用多头注意力计算最终节点特征
        attn_output, _ = self.attention(node_features, mapped_angle_features, mapped_angle_features)
        node_features = node_features + attn_output  # 残差连接
        node_features = node_features.squeeze(0)  # 去掉 batch 维度
        
        print(f"最终节点特征 node_features shape：{node_features.shape}\n")
        
        
        
        """CGCNN function mapping graph to outputs."""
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


        if not self.config.euclidean and not self.config.transformer:
            edge_index = torch.cat([data.edge_index, inf_edge_index], 1)
            edge_features = torch.cat([edge_features, inf_edge_features], 0)
            
        # 经过 Matformer 层
        # node_features = self.matformer_layer(node_features, edge_index, edge_features)
        
        # 依次通过每层 Matformer 层
        for matformer_layer in self.matformer_layers:
            node_features = matformer_layer(node_features, edge_index, edge_features)

        for i in range(self.config.conv_layers):
            if not self.config.euclidean and self.config.transformer:
                local_node_features = self.conv_layers[i](node_features, edge_index, edge_features)
                inf_node_features = self.transformer_conv_layers[i](node_features, inf_edge_index, inf_edge_features)
                node_features = local_node_features + inf_node_features
            else:
                node_features = self.conv_layers[i](node_features, edge_index, edge_features)
        
        
        print(f"node_features shape after conv_layers: {node_features.shape}")
        print(f"edge_features shape after conv_layers: {edge_features.shape}")
        print(f"edge_index shape after conv_layers: {edge_index.shape}")
        
        # 经过 Matformer 层
        # node_features = self.matformer_layer(node_features, edge_index, edge_features)

        features = global_mean_pool(node_features, data.batch)
        features = self.fc(features)
        return torch.squeeze(self.fc_out(features))


#     def forward(self, data):
#         print("===== Forward Pass Start =====")
        
#         # 解包 Data 对象的属性并打印
#         """
#             x=node_features,
#             edge_attr=edge_attr,             # 原始边属性（保持不变）
#             edge_index=edge_index_nn,        # 原始边索引（保持不变）
#             inf_edge_index=edge_index_full,  # 原始无限图边索引（保持不变）
#             inf_edge_attr=inf_edge_attr,     # 原始无限图边属性（保持不变）
#         """
#         x = data.x
#         print(f"节点特征 shape：{x.shape}\n{x}\n")
        
#         edge_attr = data.edge_attr
#         print(f"局部边特征edge_attr shape：{edge_attr.shape}\n{edge_attr}\n")
#         edge_index = data.edge_index
#         print(f"局部边索引 shape：{edge_index.shape}\n{edge_index}\n")
#         inf_edge_index = data.inf_edge_index
#         print(f"无限势能索引 shape：{inf_edge_index.shape}\n{inf_edge_index}\n")
#         inf_edge_attr= data.inf_edge_attr
#         print(f"无限势能特征 shape：{inf_edge_attr.shape}\n{inf_edge_attr}\n")
        
#         R = data.Rz  # [总节点数, 3]
#         print(f"R (data.Rz) shape: {R.shape}\n{R}\n")

#         idx_i = data.idx_i
#         print(f"idx_i shape: {idx_i.shape}\n{idx_i[:50]}\n")

#         idx_j = data.idx_j
#         print(f"idx_j shape: {idx_j.shape}\n{idx_j[:50]}\n")

#         idx_k = data.idx_k
#         print(f"idx_k shape: {idx_k.shape}\n{idx_k[:50]}\n")

#         shift_j = data.shift_j
#         print(f"shift_j shape: {shift_j.shape}\n{shift_j}\n")

#         shift_k = data.shift_k
#         print(f"shift_k shape: {shift_k.shape}\n{shift_k}\n")

#         edge_i = data.edge_i
#         print(f"edge_i shape: {edge_i.shape}\n{edge_i[:50]}\n")

#         edge_j = data.edge_j
#         print(f"edge_j shape: {edge_j.shape}\n{edge_j[:50]}\n")

#         shift_edges = data.shift_edges
#         print(f"shift_edges shape: {shift_edges.shape}\n{shift_edges}\n")

#         batch = data.batch  # [总节点数]
#         print(f"batch shape: {batch.shape}\n{batch}\n")

#         L = data.L  # [batch_size * 3, 3] 或 [batch_size, 3, 3]
#         # 打印 data.L 的形状和部分内容
#         print(f"data.L shape: {data.L.shape}\n")
#         print(f"data.L (部分): {data.L[:10]}\n")  # 打印前 3 项


#         # 处理 L_list_tensor 并打印
#         if L.dim() == 2 and L.size(0) % 3 == 0:
#             # 形状为 [batch_size * 3, 3]
#             batch_size = L.size(0) // 3
#             L_list_tensor = L.view(batch_size, 3, 3)
#             # print(f"L_list_tensor (reshaped) shape: {L_list_tensor.shape}\n{L_list_tensor}\n")
#                     # 打印 L_edges 和 L_triplets 的形状和值
#             print(f"L_list_tensor shape: {L_list_tensor.shape}\n")
#             print(f"L_list_tensor (部分): {L_list_tensor[:5]}\n")  # 前 3 项

            
#         elif L.dim() == 3:
#             # 形状为 [batch_size, 3, 3]
#             L_list_tensor = L
#             print(f"L_list_tensor shape: {L_list_tensor.shape}\n{L_list_tensor[:5]}\n")
#         else:
#             raise ValueError(f"Unexpected shape of data.L: {L.shape}")

#         # 获取每个节点所属的样本索引并打印
#         node_batch = batch  # [总节点数]
#         print(f"node_batch shape: {node_batch.shape}\n{node_batch}\n")

#         # 获取每条边和每个三元组所属的样本索引并打印
#         edge_batch = node_batch[edge_i]      # [总边数]
#         print(f"edge_batch shape: {edge_batch.shape}\n{edge_batch}\n")

#         triplet_batch = node_batch[idx_i]    # [总三元组数]
#         print(f"triplet_batch部分输出 shape: {triplet_batch.shape}\n{triplet_batch[:10]}\n")

#         # 构建 L_edges 和 L_triplets 并打印
#         L_edges = L_list_tensor[edge_batch]        # [总边数, 3, 3]
#         print(f"L_edges部分输出 shape: {L_edges.shape}\n")

#         L_triplets = L_list_tensor[triplet_batch]  # [总三元组数, 3, 3]
#         print(f"L_triplets部分输出 shape: {L_triplets.shape}\n")

#         # 构建 anglePBC 的输入并打印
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

#         print("===== angle_inputs =====")
#         # for key, value in angle_inputs.items():
#         #     if isinstance(value, torch.Tensor):
#         #         print(f"{key} shape: {value.shape}\n{value}\n")
#         #     else:
#         #         print(f"{key}: {value}\n")
#         # print("========================\n")

#         # 传递给 angle_layer 并打印输出
#         angle_output = self.angle_layer(angle_inputs)
#         print(f"angle_output shape: {angle_output.shape}\n{angle_output}\n")

#         """CGCNN function mapping graph to outputs."""
#         # fixed edge features: RBF-expanded bondlengths
#         edge_index = data.edge_index
#         print(f"edge_index shape: {edge_index.shape}\n{edge_index}\n")

#         if self.config.euclidean:
#             edge_features = self.edge_embedding(data.edge_attr)
#             print(f"edge_features after edge_embedding (euclidean) shape: {edge_features.shape}\n{edge_features}\n")
#         else:
#             edge_features = self.edge_embedding(-0.75 / data.edge_attr)
#             print(f"edge_features after edge_embedding (non-euclidean) shape: {edge_features.shape}\n{edge_features}\n")
        
#         if not self.config.euclidean:
#             inf_edge_index = data.inf_edge_index
#             print(f"inf_edge_index shape: {inf_edge_index.shape}\n{inf_edge_index}\n")

#             inf_feat = sum([data.inf_edge_attr[:, i] * pot for i, pot in enumerate(self.config.potentials)])
#             print(f"inf_feat shape: {inf_feat.shape}\n{inf_feat}\n")

#             inf_edge_features = self.inf_edge_embedding(inf_feat)
#             print(f"inf_edge_features after inf_edge_embedding shape: {inf_edge_features.shape}\n{inf_edge_features}\n")

#             inf_edge_features = self.infinite_bn(F.softplus(self.infinite_linear(inf_edge_features)))
#             print(f"inf_edge_features after infinite_linear and infinite_bn shape: {inf_edge_features.shape}\n{inf_edge_features}\n")

#         # initial node features: atom feature network...
#         if self.config.charge_map:
#             node_features = self.atom_embedding(torch.cat([data.x, data.g_feats], -1))
#             print(f"node_features after atom_embedding (with charge_map) shape: {node_features.shape}\n{node_features}\n")
#         else:
#             node_features = self.atom_embedding(data.x)
#             print(f"node_features after atom_embedding (without charge_map) shape: {node_features.shape}\n{node_features}\n")

#         if not self.config.euclidean and not self.config.transformer:
#             edge_index = torch.cat([data.edge_index, inf_edge_index], 1)
#             print(f"edge_index after concatenation shape: {edge_index.shape}\n{edge_index}\n")
            
#             edge_features = torch.cat([edge_features, inf_edge_features], 0)
#             print(f"edge_features after concatenation shape: {edge_features.shape}\n{edge_features}\n")
            
#         # 经过 Matformer 层并打印
#         for idx, matformer_layer in enumerate(self.matformer_layers):
#             node_features = matformer_layer(node_features, edge_index, edge_features)
        
#         print(f"node_features after matformer_layers shape: {node_features.shape}\n{node_features}\n")
        
#         # 依次通过每层 convolution layers 并打印
#         for i in range(self.config.conv_layers):
#             if not self.config.euclidean and self.config.transformer:
#                 local_node_features = self.conv_layers[i](node_features, edge_index, edge_features)
#                 print(f"local_node_features after conv_layers[{i}] shape: {local_node_features.shape}\n{local_node_features}\n")
                
#                 inf_node_features = self.transformer_conv_layers[i](node_features, inf_edge_index, inf_edge_features)
#                 print(f"inf_node_features after transformer_conv_layers[{i}] shape: {inf_node_features.shape}\n{inf_node_features}\n")
                
#                 node_features = local_node_features + inf_node_features
#                 print(f"node_features after combining conv_layers[{i}] and transformer_conv_layers[{i}] shape: {node_features.shape}\n{node_features}\n")
#             else:
#                 node_features = self.conv_layers[i](node_features, edge_index, edge_features)
#         # print(f"node_features after conv_layers shape: {node_features.shape}\n{node_features}\n")
        
#         print(f"node_features shape after conv_layers: {node_features.shape}\n{node_features}\n")
#         print(f"edge_features shape after conv_layers: {edge_features.shape}\n{edge_features}\n")
#         print(f"edge_index shape after conv_layers: {edge_index.shape}\n{edge_index}\n")
        
#         # 经过 Matformer 层（如果有）
#         # node_features = self.matformer_layer(node_features, edge_index, edge_features)

#         # 全局池化并打印
#         features = global_mean_pool(node_features, data.batch)
#         print(f"features after global_mean_pool shape: {features.shape}\n")

#         # 全连接层并打印
#         features = self.fc(features)
#         print(f"features after self.fc shape: {features.shape}\n")

#         # 输出层并打印
#         output = torch.squeeze(self.fc_out(features))
#         print(f"output after self.fc_out shape: {output.shape}\n")

#         print("===== Forward Pass End =====\n")
#         return output      