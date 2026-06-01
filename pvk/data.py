from __future__ import print_function, division
import csv
import os
import sys
import numpy as np
import torch
from pymatgen.core.structure import Structure

from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
from pymatgen.analysis.local_env import solid_angle
import pickle
from datetime import datetime
from time import time

from jarvis.core.atoms import Atoms
from jarvis.core.graphs import nearest_neighbor_edges, build_undirected_edgedata
from jarvis.core.specie import get_node_attributes
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm

# 将上层目录添加到系统路径中
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import algorithm

def get_loader(dataset, batch_size=64, idx_sets=None,
               num_workers=1, pin_memory=False):
    loaders = []
    for idx in idx_sets:
        loaders.append(DataLoader(dataset, batch_size=batch_size,
                       sampler=SubsetRandomSampler(idx),
                       num_workers=num_workers,
                       pin_memory=pin_memory))  # 去掉 collate_fn
    return loaders

class CIFData(InMemoryDataset):
    def __init__(self, data_path, infinite_funcs=["zeta", "zeta", "exp"], infinite_params=[0.5, 3.0, 3.0], R=3):
        super().__init__(data_path)
        self.data_path = data_path
        self.infinite_funcs = infinite_funcs
        self.infinite_params = infinite_params
        self.R = R
        self.data = self._load_data()

    def _load_data(self):
        data_list = []
        cif_files = [f for f in os.listdir(self.data_path) if f.endswith('.cif')]

        for cif_file in tqdm(cif_files, desc="Loading CIF files"):
            cif_path = os.path.join(self.data_path, cif_file)
            atoms = self._load_atoms_from_cif(cif_path)
            graph_data = self.atoms_to_graph(atoms)
            data_list.append(graph_data)

        return data_list
 
    def _load_atoms_from_cif(self, file_path):
        """从CIF文件加载原子结构并返回结构对象."""
        return Structure.from_file(file_path)  # 使用 Structure 加载文件

    def atoms_to_graph(self, structure):
        """将原子结构转换为图格式."""
       
        # 构建节点特征
        sps_features = []
        for s in structure.elements:
            feat = list(get_node_attributes(s, atom_features="atomic_number"))
            sps_features.append(feat)

        sps_features = np.array(sps_features)
        node_features = torch.tensor(sps_features, dtype=torch.float)

        u = torch.arange(0, node_features.size(0)).unsqueeze(1).repeat(1, node_features.size(0)).flatten().long()
        v = torch.arange(0, node_features.size(0)).unsqueeze(0).repeat(node_features.size(0), 1).flatten().long()
        edge_index = torch.stack([u, v])

        lattice_mat = structure.lattice.matrix.astype(np.double)

        vecs = structure.cart_coords[u.flatten().numpy().astype(int)] - structure.cart_coords[v.flatten().numpy().astype(int)]
        # print("vecs shape:", vecs.shape)

        inf_edge_attr = torch.FloatTensor(np.stack([
            getattr(algorithm, func)(vecs, lattice_mat, param=param, R=self.R)
            for func, param in zip(self.infinite_funcs, self.infinite_params)
        ], axis=0))
        
        # print("infinite_funcs:", self.infinite_funcs)
        # print("infinite_params:", self.infinite_params)

        # 获取最近邻边，返回字典格式
        edges = nearest_neighbor_edges(atoms=structure, cutoff=4, max_neighbors=16)
        
        # 转换 edges 为普通字典并确保索引为整数
        edges = {
            (int(src), int(dst)): images
            for (src, dst), images in edges.items()
        }
        
        u, v, r = build_undirected_edgedata(atoms=structure, edges=edges)

        data = Data(x=node_features, edge_attr=r.norm(dim=-1), edge_index=torch.stack([u, v]), inf_edge_index=edge_index,
                    inf_edge_attr=inf_edge_attr)
        return data

        # print("Edges type:", type(edges))
        # print("Edges content:", edges)
        # print("Edges (sample):", list(edges.items())[:5])  # 打印前5个边
    
        
#         print("Structure type:", type(structure))
#         print("Sites:", structure.sites)
#         print("Cart coordinates:", structure.cart_coords)
        
#         u, v, r = [], [], []
#         coords = structure.cart_coords

#         for (src, dst), images in edges.items():
#             # 检查 src 和 dst 是否在 coords 的范围内
#             if src < len(coords) and dst < len(coords):
#                 for image in images:
#                     u.append(src)
#                     v.append(dst)
#                     r.append(coords[dst] - coords[src] + image)
#             else:
#                 print(f"Warning: Index out of bounds for src={src}, dst={dst}")
                
#         # 将 u 和 v 转换为 Tensor
#         u_tensor = torch.tensor(u)
#         v_tensor = torch.tensor(v)

#         # 将 r 转换为 numpy 数组后再转为 Tensor
#         r_tensor = torch.tensor(np.array(r))

#         # 确保在计算 norm 时 r_tensor 是有效的
#         data = Data(x=node_features, edge_attr=r_tensor.norm(dim=-1), edge_index=torch.stack([u_tensor, v_tensor]),
#                     inf_edge_index=edge_index, inf_edge_attr=inf_edge_attr)

#         return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# 示例使用
data_path = "/root/autodl-tmp/PotNet/pvk/data"
data = CIFData(data_path)
