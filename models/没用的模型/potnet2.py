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
from models.utils import RBFExpansion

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


class PotNetConvA(MessagePassing):
    def __init__(self, fc_features):
        super(PotNetConvA, self).__init__(node_dim=0)
        self.fc_features = fc_features
        
        # 定义局部和全局的注意力层
        self.query_local = nn.Linear(fc_features, fc_features)
        self.key_local = nn.Linear(fc_features, fc_features)
        self.query_global = nn.Linear(fc_features, fc_features)
        self.key_global = nn.Linear(fc_features, fc_features)
        
        # BatchNorm 和非线性激活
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
            nn.Linear(fc_features, fc_features)
        )

        # 可学习参数 λ
        self.lambda_param = nn.Parameter(torch.tensor(0.5))  # 初始化 λ=0.5

    def forward(self, x, edge_index, edge_attr, global_edge_index=None, global_edge_attr=None):
        # 消息传递，结合局部和全局注意力
        if global_edge_index is not None and global_edge_attr is not None:
            local_out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
            global_out = self.propagate(global_edge_index, x=x, edge_attr=global_edge_attr, global_attention=True)
            
            # 融合局部和全局的相互作用
            lambda_ = torch.sigmoid(self.lambda_param)  # 将 λ 控制在 [0, 1] 范围
            out = lambda_ * local_out + (1 - lambda_) * global_out
        else:
            out = self.propagate(edge_index, x=x, edge_attr=edge_attr)

        return F.relu(x + self.bn(out))

    def message(self, x_i, x_j, edge_attr, index, global_attention=False):
        # 分别计算局部和全局的注意力机制
        if global_attention:
            # 全局注意力
            Q_i = self.query_global(x_i)
            K_j = self.key_global(x_j)
        else:
            # 局部注意力
            Q_i = self.query_local(x_i)
            K_j = self.key_local(x_j)

        # 计算注意力分数
        score = (Q_i * K_j).sum(dim=-1) / torch.sqrt(torch.tensor(self.fc_features, dtype=torch.float32))
        attention = F.softmax(score, dim=0)
        
        # 计算加权消息
        return attention.unsqueeze(-1) * self.nonlinear(torch.cat((x_i, x_j, edge_attr), dim=1))


class PotNet(nn.Module):
    def __init__(self, config: PotNetConfig = PotNetConfig(name="potnet")):
        super().__init__()
        self.config = config

        # 节点特征嵌入
        self.atom_embedding = nn.Linear(config.atom_input_features, config.fc_features)

        # 局部边特征嵌入
        self.edge_embedding = nn.Sequential(
            RBFExpansion(
                vmin=config.rbf_min,
                vmax=config.rbf_max,
                bins=config.fc_features,
            ),
            nn.Linear(config.fc_features, config.fc_features),
            nn.SiLU(),
        )

        # 全局边特征嵌入
        if not self.config.euclidean:
            self.inf_edge_embedding = RBFExpansion(
                vmin=config.rbf_min,
                vmax=config.rbf_max,
                bins=config.inf_edge_features,
                type='multiquadric'
            )
            self.infinite_linear = nn.Linear(config.inf_edge_features, config.fc_features)
            self.infinite_bn = nn.BatchNorm1d(config.fc_features)

        # 消息传递层，包含注意力机制
        self.conv_layers = nn.ModuleList(
            [PotNetConvA(config.fc_features) for _ in range(config.conv_layers)]
        )

        self.fc = nn.Sequential(
            nn.Linear(config.fc_features, config.fc_features), ShiftedSoftplus()
        )

        self.fc_out = nn.Linear(config.output_dim, config.output_features)

    def forward(self, data):
        # 处理节点特征和局部边特征
        node_features = self.atom_embedding(data.x)
        edge_index = data.edge_index
        edge_features = self.edge_embedding(data.edge_attr)

        # 处理全局边特征（如果存在）
        if not self.config.euclidean:
            inf_edge_index = data.inf_edge_index
            inf_feat = sum([data.inf_edge_attr[:, i] * pot for i, pot in enumerate(self.config.potentials)])
            inf_edge_features = self.inf_edge_embedding(inf_feat)
            inf_edge_features = self.infinite_bn(F.softplus(self.infinite_linear(inf_edge_features)))

        # 消息传递和注意力计算
        for i in range(self.config.conv_layers):
            if not self.config.euclidean:
                node_features = self.conv_layers[i](node_features, edge_index, edge_features, inf_edge_index, inf_edge_features)
            else:
                node_features = self.conv_layers[i](node_features, edge_index, edge_features)

        # 全局池化
        features = global_mean_pool(node_features, data.batch)
        features = self.fc(features)
        
        return torch.squeeze(self.fc_out(features))

