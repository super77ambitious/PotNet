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

from models.features import angle_emb_mp, dist_emb
from torch_scatter import scatter_mean
import torch_scatter

import torch.nn.init as init
from torch_scatter import scatter_add

import warnings
warnings.filterwarnings("ignore")

# 复制的potnet6 从头来过
# 加入dimenet的embedding,interblock,outputlayer
# rbf,sbf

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
     

        # Calculate q_h_ij and k_h_ij
        q_h_ij = torch.cat([Q[edge_index[0]], Q[edge_index[0]], Q[edge_index[0]]], dim=-1)  # (E, 3 * output_dim)
        k_h_ij = torch.cat([K_i[edge_index[0]], K_j, e_h_ij], dim=-1)  # (E, 3 * output_dim)

        # Debug prints to verify dimensions after concatenation
       

        # Compute αh_ij without using softmax (as per your description)
        alpha_h_ij = q_h_ij * k_h_ij  # Hadamard Product, (E, 3 * output_dim)
      
        # alpha_h_ij = alpha_h_ij / math.sqrt(output_dim)  # Scale by sqrt(dk)
        alpha_h_ij = alpha_h_ij / math.sqrt(self.output_dim)
        alpha_h_ij = self.layer_norm(alpha_h_ij)  # Layer normalization

        # Debug print to verify the shape after normalization

        # After computing alpha_h_ij:
      
        # Project alpha_h_ij to match the output dimension
        alpha_h_ij = self.LNreduce(alpha_h_ij)  # Reduce to (E, output_dim)
      

        # Step 2: Compute edge message mh_ij
        V_i = self.LNV(node_features)  # (N, output_dim)
        V_j = self.LNV(node_features[edge_index[1]])  # (E, output_dim)
        e_h_ij = self.LNE(edge_features)  # Ensure this has the same (E, output_dim)

        msg_input = torch.cat([V_i[edge_index[0]], V_j, e_h_ij], dim=-1)  # (E, 3 * output_dim)
        # Ensure all tensors have the same size before concatenation
       
        msg_h_ij = torch.sigmoid(alpha_h_ij) * self.LNupdate(msg_input)  # (E, output_dim)
    
        # Step 3: Aggregate messages and update node features
        msg_i = torch.zeros_like(node_features)
        msg_i = msg_i.index_add_(0, edge_index[0], self.LNmsg(msg_h_ij))  # Aggregating messages from all edges
      

        # Update node features
        node_features = self.LNfea(node_features) + F.relu(self.batch_norm(msg_i))  # (N, output_dim)
        
        return node_features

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
    
    
# 2. anglePBC 类
class anglePBC(nn.Module):
    def __init__(self, num_spherical=3, num_radial=40, cutoff=8.0, envelope_exponent=5, output_dim=128):
        super(anglePBC, self).__init__()
        self.sbf_layer = angle_emb_mp(num_spherical=num_spherical, num_radial=num_radial, cutoff=cutoff, envelope_exponent=envelope_exponent)
        self.rbf_layer = dist_emb(num_radial, cutoff=cutoff, envelope_exponent=envelope_exponent, output_dim=output_dim)
       
    def calculate_interatomic_distances(self, R, idx_i, idx_j):
        Ri = torch.index_select(R, 0, idx_i)  # 获取原子i的坐标
        Rj = torch.index_select(R, 0, idx_j)  # 获取原子j的坐标
        # 计算欧氏距离（通过求平方和再开平方）
        Dij = torch.sqrt(torch.sum((Ri - Rj)**2, dim=-1))  # 计算原子对之间的距离
        return Dij

    def calculate_neighbor_angles(self, R, id3_i, id3_j, id3_k):
        Ri = torch.index_select(R, 0, id3_i)  # 获取原子i的坐标
        Rj = torch.index_select(R, 0, id3_j)  # 获取原子j的坐标
        Rk = torch.index_select(R, 0, id3_k)  # 获取原子k的坐标

        # 计算两个向量
        R1 = Rj - Ri  # 从原子i到原子j的向量
        R2 = Rk - Ri  # 从原子i到原子k的向量

        # 计算点积和叉积
        x = torch.sum(R1 * R2, dim=-1)  # 点积
        y = torch.cross(R1, R2, dim=-1)  # 叉积
        y = torch.norm(y, dim=-1)  # 叉积的模（即向量的大小）

        # 计算角度
        angle = torch.atan2(y, x)
        return angle


    def forward(self, inputs):
        """
        前向传播过程：计算距离、角度，并生成嵌入。
        """
        R = inputs['R']  # 原子位置
        idnb_i = inputs['idnb_i']  # 原子对索引 (source nodes)
        idnb_j = inputs['idnb_j']  # 原子对索引 (target nodes)
        id3dnb_i = inputs['id3dnb_i']  # 新三元组索引 i
        id3dnb_j = inputs['id3dnb_j']  # 新三元组索引 j
        id3dnb_k = inputs['id3dnb_k']  # 新三元组索引 k
        id_expand_kj = inputs['id_expand_kj']  # 扩展边索引 j -> k
        # lattice_mat = inputs['lattice_mat']  # 晶格矩阵
        # 1. 计算距离
        Dij = self.calculate_interatomic_distances(R, idnb_i, idnb_j)  # 计算原子对之间的距离
        rbf = self.rbf_layer(Dij)
        
        # 2. 计算角度
        angles = self.calculate_neighbor_angles(R, id3dnb_i, id3dnb_j, id3dnb_k)  # 计算邻居原子三元组之间的角度
        # sbf = self.sbf_layer([Dij, angles, id_expand_kj])
        # 修改这行，确保传递的参数与 sbf_layer 的 forward 方法一致
        sbf = self.sbf_layer(Dij, angles, id_expand_kj)  # 直接传递这些参数

        return sbf, rbf

  
    
class MessageEmbedding(nn.Module):
    def __init__(self, emb_size):
        super(MessageEmbedding, self).__init__()
        self.emb_size = emb_size
        # 定义用于生成消息 m^(1)_{ji} 的线性变换层
        self.linear = nn.Linear(3 * emb_size, emb_size) 

    def forward(self, node_features, rbf, idnb_i, idnb_j):

        # 提取源节点和目标节点的特征
        h_j = node_features[idnb_j]  # 源节点特征 h_j^(0)
        h_i = node_features[idnb_i]  # 目标节点特征 h_i^(0)
     
        # 将源节点、目标节点和边特征拼接
        concatenated_features = torch.cat([h_j, h_i, rbf], dim=-1)
        
        # 通过线性变换和激活函数生成消息 m^(1)_{ji}
        m_ji = F.relu(self.linear(concatenated_features))  # 可以根据需求选择其他激活函数
       
        return m_ji
    
def swish(x):
    return x * torch.sigmoid(x)

class ResidualLayer(nn.Module):
    def __init__(self, emb_size, activation=swish):
        super(ResidualLayer, self).__init__()
        self.linear = nn.Linear(emb_size, emb_size)
        self.activation = activation

    def forward(self, x):
        out = self.linear(x)
        if self.activation:
            out = self.activation(out)
        return x + out

class InteractionBlock(nn.Module):
    def __init__(self, emb_size, num_bilinear, num_before_skip, num_after_skip, activation=swish):
        super(InteractionBlock, self).__init__()
        self.emb_size = emb_size
        self.num_bilinear = num_bilinear

        # Transformations for rbf and sbf
        # self.dense_rbf = nn.Linear(256, emb_size, bias=False)
        self.dense_sbf = nn.Linear(120, num_bilinear, bias=False)

        # Dense transformations of input messages (for m_kj and m_ji)
        self.dense_ji = nn.Linear(emb_size, emb_size, bias=True)
        self.dense_kj = nn.Linear(emb_size, emb_size, bias=True)

        # Residual layers before skip connection
        self.layers_before_skip = nn.ModuleList([
            ResidualLayer(emb_size, activation) for _ in range(num_before_skip)
        ])
        self.final_before_skip = nn.Linear(emb_size, emb_size, bias=True)

        # Residual layers after skip connection
        self.layers_after_skip = nn.ModuleList([
            ResidualLayer(emb_size, activation) for _ in range(num_after_skip)
        ])

        # Bilinear layer
        self.W_bilin = nn.Parameter(torch.randn(emb_size, num_bilinear, emb_size) * (2 / emb_size) ** 0.5)

    def forward(self, x, rbf, sbf, id_expand_kj, id_reduce_ji):  
        num_interactions = x.size(0)

        # Initial transformations
        x_ji = self.dense_ji(x)
        x_kj = self.dense_kj(x)
        
        # Apply rbf transformation
        # g = self.dense_rbf(rbf)  # Shape (num_edges, emb_size)

        x_kj = x_kj * rbf  # Element-wise multiplication
 
        # Apply sbf transformation
        sbf = self.dense_sbf(sbf)  # Shape (num_triples, num_bilinear)
        
        x_kj = x_kj.index_select(0, id_expand_kj)  # Shape (num_triples, emb_size)
        

        # Directional message passing with bilinear layer
        x_kj = torch.einsum("wj,wl,ijl->wi", sbf, x_kj, self.W_bilin)  # Shape (num_triples, emb_size)
        
        # 重新将 `x_kj` 还原为原始边数的大小，方便进行 scatter_add
        x_kj = x_kj.index_select(0, id_reduce_ji)  # 转换为 (num_edges, emb_size)
        

        # Aggregate messages k -> j
        x_kj = torch_scatter.scatter_add(x_kj, id_reduce_ji, dim=0, dim_size=num_interactions)
        

        # Combine with x_ji and apply layers before skip connection
        x2 = x_ji + x_kj
        
        for layer in self.layers_before_skip:
            x2 = layer(x2)
        x2 = self.final_before_skip(x2)
        

        # Skip connection
        x = x + x2

        # Apply layers after skip connection
        for layer in self.layers_after_skip:
            x = layer(x)
        return x
    
class OutputBlock(nn.Module):
    def __init__(self, emb_size, num_dense, activation=swish):
        super(OutputBlock, self).__init__()

        self.emb_size = emb_size
        self.activation = activation

        # 多层全连接层
        self.dense_layers = nn.ModuleList([
            nn.Linear(emb_size, emb_size) for _ in range(num_dense)
        ])

        # 最终线性层，输出目标维度保持与 emb_size 一致
        self.dense_final = nn.Linear(emb_size, 256, bias=False)

    def forward(self, x, rbf, idnb_i, node_features):
        # 计算原始节点数量（node_features 的第一维大小）
        num_nodes = node_features.size(0)

        # 与 rbf 逐元素相乘
        x = rbf * x  # Shape: (num_edges, emb_size)

        # 按照 idnb_i 聚合到节点上
        x = torch_scatter.scatter_add(x, idnb_i, dim=0, dim_size=num_nodes)  # Shape: (num_nodes, emb_size)

        # 多层全连接层，逐层应用激活函数
        for layer in self.dense_layers:
            x = self.activation(layer(x))

        # 最终层
        x = self.dense_final(x)  # Shape: (num_nodes, emb_size)，与 node_features 保持一致

        return x



class PotNet(nn.Module):

    def __init__(self, config: PotNetConfig = PotNetConfig(name="potnet")):
        super().__init__()
        self.config = config
        if not config.charge_map:
            self.atom_embedding = nn.Linear(config.atom_input_features, 128)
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
        self.matformer_layer = MatformerLayer(input_dim=config.output_dim, output_dim=config.output_dim)
        

        self.fc = nn.Sequential(
            nn.Linear(config.fc_features, config.fc_features), ShiftedSoftplus()
        )

        self.fc_out = nn.Linear(config.output_dim, config.output_features)
        
        
        # 初始化 anglePBC 层时，应该传入 envelope_exponent 参数
        self.angle_layer = anglePBC(num_spherical=3, num_radial=40, cutoff=8.0, envelope_exponent=5, output_dim=128)
       
        self.message_embedding = MessageEmbedding(emb_size=128)
        
        # 初始化 InteractionBlock
        self.interaction_block = InteractionBlock(
            emb_size=128,  # 设定嵌入维度
            num_bilinear=8,  # 设定比尔尼尔层的维度
            num_before_skip=2,  # 设定跳跃连接前的残差层数量
            num_after_skip=2,  # 设定跳跃连接后的残差层数量
        )
        
        self.output_block = OutputBlock(emb_size=128, num_dense=3)

    def forward(self, data, print_data=False):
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

        # initial node features: atom feature network...
        if self.config.charge_map:
            node_features = self.atom_embedding(torch.cat([data.x, data.g_feats], -1))
        else:
            node_features = self.atom_embedding(data.x)
            
        print("atom_embedding嵌入之后的节点node_features",node_features)

        if not self.config.euclidean and not self.config.transformer:
            edge_index = torch.cat([data.edge_index, inf_edge_index], 1)
            edge_features = torch.cat([edge_features, inf_edge_features], 0)
            
        # 从 data 中提取所需的字段
        R = data.R  # 原子位置
        idnb_i = data.idnb_i  # 两原子对索引 (source nodes)
        idnb_j = data.idnb_j  # 两原子对索引 (target nodes)
        id3dnb_i = data.id3dnb_i  # 新三元组索引 i
        id3dnb_j = data.id3dnb_j  # 新三元组索引 j
        id3dnb_k = data.id3dnb_k  # 新三元组索引 k
        id_expand_kj = data.id_expand_kj  # 扩展边索引 j -> k
        id_reduce_ji = data.id_reduce_ji  # 缩减边索引 k -> j
        
        # 构建 anglePBC 的输入
        angle_inputs = {
            'R': R,
            'idnb_i': idnb_i,
            'idnb_j': idnb_j,
            'id3dnb_i': id3dnb_i,
            'id3dnb_j': id3dnb_j,
            'id3dnb_k': id3dnb_k,
            'id_expand_kj': id_expand_kj,
            # 'lattice_mat':lattice_mat
        }

        # 计算角度嵌入
        sbf, rbf = self.angle_layer(angle_inputs) 
        print("经过角度层angle_layer之后的输出sbf:", sbf.shape)
        print("经过角度层angle_layer之后的输出rbf:", rbf.shape)
        
        m_ji = self.message_embedding(node_features, rbf, idnb_i, idnb_j)
        print("After message embedding:", node_features.shape)

        m_ji = self.interaction_block(m_ji, rbf, sbf, id_expand_kj, id_reduce_ji)
        print("After interaction block:", m_ji.shape)
        
        node_features = self.output_block(m_ji, rbf, idnb_i, node_features)   
        print("After output block:", node_features.shape)
        
        for i in range(self.config.conv_layers):
            if not self.config.euclidean and self.config.transformer:
                local_node_features = self.conv_layers[i](node_features, edge_index, edge_features)
                inf_node_features = self.transformer_conv_layers[i](node_features, inf_edge_index, inf_edge_features)
                node_features = local_node_features + inf_node_features
            else:
                node_features = self.conv_layers[i](node_features, edge_index, edge_features)
        
        # 经过 Matformer 层
        node_features = self.matformer_layer(node_features, edge_index, edge_features)

        features = global_mean_pool(node_features, data.batch)
        features = self.fc(features)
        return torch.squeeze(self.fc_out(features))

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
#    # 打印所有数据特征的值和形状
#         print("x (node_features):")
#         print("Value:", data.x)
#         print("Shape:", data.x.shape)
#         print("")

#         print("edge_attr (r.norm(dim=-1)):")
#         print("Value:", data.edge_attr)
#         print("Shape:", data.edge_attr.shape)
#         print("")

#         print("edge_index (torch.stack([u, v])):")
#         print("Value:", data.edge_index)
#         print("Shape:", data.edge_index.shape)
#         print("")

#         print("inf_edge_index (edge_index):")
#         print("Value:", data.inf_edge_index)
#         print("Shape:", data.inf_edge_index.shape)
#         print("")

#         print("inf_edge_attr (inf_edge_attr):")
#         print("Value:", data.inf_edge_attr)
#         print("Shape:", data.inf_edge_attr.shape)
#         print("")

#         print("idnb_i (neighbor_indices['idnb_i']):")
#         print("Value:", data.idnb_i)
#         print("Shape:", data.idnb_i.shape)
#         print("")

#         print("idnb_j (neighbor_indices['idnb_j']):")
#         print("Value:", data.idnb_j)
#         print("Shape:", data.idnb_j.shape)
#         print("")

#         print("id3dnb_i (neighbor_indices['id3dnb_i']):")
#         print("Value:", data.id3dnb_i)
#         print("Shape:", data.id3dnb_i.shape)
#         print("")

#         print("id3dnb_j (neighbor_indices['id3dnb_j']):")
#         print("Value:", data.id3dnb_j)
#         print("Shape:", data.id3dnb_j.shape)
#         print("")

#         print("id3dnb_k (neighbor_indices['id3dnb_k']):")
#         print("Value:", data.id3dnb_k)
#         print("Shape:", data.id3dnb_k.shape)
#         print("")

#         print("id_expand_kj (neighbor_indices['id_expand_kj']):")
#         print("Value:", data.id_expand_kj)
#         print("Shape:", data.id_expand_kj.shape)
#         print("")

#         print("id_reduce_ji (neighbor_indices['id_reduce_ji']):")
#         print("Value:", data.id_reduce_ji)
#         print("Shape:", data.id_reduce_ji.shape)
#         print("")

#         print("R (positions):")
#         print("Value:", data.R)
#         print("Shape:", data.R.shape)
#         print("")

#         print("lattice_mat (lattice_mat):")
#         # print("Value:", data.lattice_mat)
#         print("Shape:", data.lattice_mat.shape)
#         print("")





# 加上了权重初始化

# def swish(x):
#     return x * torch.sigmoid(x)


# class ResidualLayer(nn.Module):
#     def __init__(self, emb_size, activation=swish):
#         super(ResidualLayer, self).__init__()
#         self.linear = nn.Linear(emb_size, emb_size)
#         self.activation = activation

#         # 权重初始化
#         init.xavier_normal_(self.linear.weight)  # 使用 Xavier 正态分布初始化权重
#         if self.linear.bias is not None:
#             init.zeros_(self.linear.bias)  # 偏置初始化为零

#     def forward(self, x):
#         out = self.linear(x)
#         if self.activation:
#             out = self.activation(out)
#         return x + out


# class InteractionBlock(nn.Module):
#     def __init__(self, emb_size, num_bilinear, num_before_skip, num_after_skip, activation=swish):
#         super(InteractionBlock, self).__init__()
#         self.emb_size = emb_size
#         self.num_bilinear = num_bilinear

#         # Dense transformations for rbf and sbf
#         self.dense_sbf = nn.Linear(120, num_bilinear, bias=False)
        
#         # Dense transformations for input messages (m_kj and m_ji)
#         self.dense_ji = nn.Linear(emb_size, emb_size, bias=True)
#         self.dense_kj = nn.Linear(emb_size, emb_size, bias=True)

#         # Residual layers before skip connection
#         self.layers_before_skip = nn.ModuleList([
#             ResidualLayer(emb_size, activation) for _ in range(num_before_skip)
#         ])
#         self.final_before_skip = nn.Linear(emb_size, emb_size, bias=True)

#         # Residual layers after skip connection
#         self.layers_after_skip = nn.ModuleList([
#             ResidualLayer(emb_size, activation) for _ in range(num_after_skip)
#         ])

#         # Bilinear layer (initialize the weights to avoid gradient issues)
#         self.W_bilin = nn.Parameter(torch.randn(emb_size, num_bilinear, emb_size) * (2 / emb_size) ** 0.5)
#         init.xavier_normal_(self.W_bilin)  # Xavier初始化 W_bilin 权重

#         # 权重初始化 (Xavier初始化)
#         init.xavier_normal_(self.dense_ji.weight)  # 对 dense_ji 权重使用 Xavier 正态初始化
#         if self.dense_ji.bias is not None:
#             init.zeros_(self.dense_ji.bias)  # 对偏置初始化为零

#         init.xavier_normal_(self.dense_kj.weight)  # 对 dense_kj 权重使用 Xavier 正态初始化
#         if self.dense_kj.bias is not None:
#             init.zeros_(self.dense_kj.bias)  # 对偏置初始化为零

#         init.xavier_normal_(self.dense_sbf.weight)  # 对 dense_sbf 权重使用 Xavier 正态初始化

#     def forward(self, x, rbf, sbf, id_expand_kj, id_reduce_ji):
#         num_interactions = x.size(0)

#         # 初始变换
#         x_ji = self.dense_ji(x)
#         x_kj = self.dense_kj(x)
        
#         # Apply rbf transformation
#         x_kj = x_kj * rbf  # Element-wise multiplication
        
#         # Apply sbf transformation
#         sbf = self.dense_sbf(sbf)  # Shape (num_triples, num_bilinear)
        
#         x_kj = x_kj.index_select(0, id_expand_kj)  # Shape (num_triples, emb_size)

#         # 通过比尔尼尔层进行信息传递
#         x_kj = torch.einsum("wj,wl,ijl->wi", sbf, x_kj, self.W_bilin)  # Shape (num_triples, emb_size)
        
#         # 还原 `x_kj` 为原始边数的大小，方便 scatter_add
#         x_kj = x_kj.index_select(0, id_reduce_ji)  # 转换为 (num_edges, emb_size)
        
#         # 进行消息汇聚 (k -> j)
#         x_kj = scatter_add(x_kj, id_reduce_ji, dim=0, dim_size=num_interactions)

#         # 结合 x_ji 和 x_kj，应用跳跃连接之前的层
#         x2 = x_ji + x_kj
        
#         for layer in self.layers_before_skip:
#             x2 = layer(x2)
#         x2 = self.final_before_skip(x2)

#         # 跳跃连接
#         x = x + x2

#         # 应用跳跃连接后的层
#         for layer in self.layers_after_skip:
#             x = layer(x)
#         return x
