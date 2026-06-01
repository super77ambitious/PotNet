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
from models.DimeNetpp import DimeNetPlusPlusWrap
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
        self.matformer_layer = MatformerLayer(input_dim=config.output_dim, output_dim=config.output_dim)
        

        self.fc = nn.Sequential(
            nn.Linear(config.fc_features, config.fc_features), ShiftedSoftplus()
        )

        self.fc_out = nn.Linear(config.output_dim, config.output_features)
        
        self.fc_reduce = nn.Linear(config.fc_features * 2, config.fc_features)
        
        # 直接初始化 DimeNetPlusPlusWrap
        self.dimenet_pp = DimeNetPlusPlusWrap(num_targets = 256)

    def forward(self, data, print_data=False):
        """CGCNN function mapping graph to outputs."""
        # fixed edge features: RBF-expanded bondlengths
        edge_index = data.edge_index
        edge_features = self.edge_embedding(-0.75 / data.edge_attr)

        # infinite edge features
        inf_edge_index = data.inf_edge_index
        inf_feat = sum([data.inf_edge_attr[:, i] * pot for i, pot in enumerate(self.config.potentials)])
        inf_edge_features = self.inf_edge_embedding(inf_feat)
        inf_edge_features = self.infinite_bn(F.softplus(self.infinite_linear(inf_edge_features)))

        # concatenate edge indices and features
        edge_index = torch.cat([edge_index, inf_edge_index], 1)
        edge_features = torch.cat([edge_features, inf_edge_features], 0)
        
        # initial node features: atom feature network
        node_features = self.atom_embedding(data.x)
        # print("node_features", node_features.shape)
        # print("node_features", node_features)
        
        output = self.dimenet_pp(data)
#         print("output", output.shape)
#         print("output", output)
        
        # print("拼接之前的节点特征features", node_features.shape)  # [num_nodes, hidden_channels * 2]
        # print("拼接之前的output", output.shape)  # [num_nodes, hidden_channels * 2]
        
        node_features = torch.cat([node_features, output], dim=-1)
#         print("拼接之后的节点特征features", node_features.shape)  # [num_nodes, hidden_channels * 2]
#         print("拼接之后的节点特征features", node_features)  # [num_nodes, hidden_channels * 2]
        
        node_features = self.fc_reduce(node_features)
        # print("完成维度转化之后的节点特征features", node_features.shape)  # [num_nodes, hidden_channels * 2]


        # process convolutional layers
        for i in range(self.config.conv_layers):
            node_features = self.conv_layers[i](node_features, edge_index, edge_features)

        # 经过 Matformer 层
        node_features = self.matformer_layer(node_features, edge_index, edge_features)

        features = global_mean_pool(node_features, data.batch)
        features = self.fc(features)
        return torch.squeeze(self.fc_out(features))


#     def forward(self, data, print_data=False):
#         """CGCNN function mapping graph to outputs."""
#         # fixed edge features: RBF-expanded bondlengths
#         edge_index = data.edge_index
#         if self.config.euclidean:
#             edge_features = self.edge_embedding(data.edge_attr)
#         else:
#             edge_features = self.edge_embedding(-0.75 / data.edge_attr)
        
#         if not self.config.euclidean:
#             inf_edge_index = data.inf_edge_index
#             inf_feat = sum([data.inf_edge_attr[:, i] * pot for i, pot in enumerate(self.config.potentials)])
#             inf_edge_features = self.inf_edge_embedding(inf_feat)
#             inf_edge_features = self.infinite_bn(F.softplus(self.infinite_linear(inf_edge_features)))

#         # initial node features: atom feature network...
#         if self.config.charge_map:
#             node_features = self.atom_embedding(torch.cat([data.x, data.g_feats], -1))
#         else:
#             node_features = self.atom_embedding(data.x)

#         if not self.config.euclidean and not self.config.transformer:
#             edge_index = torch.cat([data.edge_index, inf_edge_index], 1)
#             edge_features = torch.cat([edge_features, inf_edge_features], 0)

#         for i in range(self.config.conv_layers):
#             if not self.config.euclidean and self.config.transformer:
#                 local_node_features = self.conv_layers[i](node_features, edge_index, edge_features)
#                 inf_node_features = self.transformer_conv_layers[i](node_features, inf_edge_index, inf_edge_features)
#                 node_features = local_node_features + inf_node_features
#             else:
#                 node_features = self.conv_layers[i](node_features, edge_index, edge_features)
        
        
#         print(f"node_features shape after conv_layers: {node_features.shape}")
#         print(f"edge_features shape after conv_layers: {edge_features.shape}")
#         print(f"edge_index shape after conv_layers: {edge_index.shape}")
        
#         # 经过 Matformer 层
#         node_features = self.matformer_layer(node_features, edge_index, edge_features)

#         features = global_mean_pool(node_features, data.batch)
#         features = self.fc(features)
#         return torch.squeeze(self.fc_out(features))
