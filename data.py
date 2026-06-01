import itertools
import random
import sys
import time
from pathlib import Path
from typing import Optional

import os
import torch
import numpy as np
import pandas as pd
from jarvis.core.atoms import Atoms

from jarvis.core.graphs import nearest_neighbor_edges, build_undirected_edgedata
from jarvis.db.figshare import data as jdata
from jarvis.core.specie import chem_data, get_node_attributes

from pymatgen.core import Structure, Lattice
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.analysis.graphs import StructureGraph

# from torch.utils.data import DataLoader
from torch_geometric.data import Data, InMemoryDataset, Batch
from torch_geometric.loader import DataLoader
from multiprocessing import Pool, TimeoutError
import signal
import numpy as np
import torch
from dgl import DGLGraph
from tqdm import tqdm
import math
from jarvis.db.jsonutils import dumpjson

from pandarallel import pandarallel
import periodictable
import algorithm

from joblib import Parallel, delayed

pandarallel.initialize(progress_bar=True)

tqdm.pandas()

torch.set_printoptions(precision=10)

import warnings

warnings.filterwarnings("ignore", category=UserWarning)

def find_index_array(A, B):
    _, n = B.shape
    index_array = torch.zeros(n, dtype=torch.long)

    for i in range(n):
        idx = torch.where((A == B[:, i].unsqueeze(1)).all(dim=0))[0]
        index_array[i] = idx

    return index_array

class StructureDataset(InMemoryDataset):

    def __init__(self, df, data_path, processdir, target, name, atom_features="atomic_number",
                 id_tag="jid", root='./', transform=None, pre_transform=None, pre_filter=None,
                 mean=None, std=None, normalize=False):

        self.df = df
        self.data_path = data_path
        self.processdir = processdir
        self.target = target
        self.name = name
        self.atom_features = atom_features
        self.id_tag = id_tag
        self.ids = self.df[self.id_tag]
        self.labels = torch.tensor(self.df[self.target]).type(
            torch.get_default_dtype()
        )
        if mean is not None:
            self.mean = mean
        elif normalize:
            self.mean = torch.mean(self.labels)
        else:
            self.mean = 0.0
        if std is not None:
            self.std = std
        elif normalize:
            self.std = torch.std(self.labels)
        else:
            self.std = 1.0

        self.group_id = {
            "H": 0,
            "He": 1,
            "Li": 2,
            "Be": 3,
            "B": 4,
            "C": 0,
            "N": 0,
            "O": 0,
            "F": 5,
            "Ne": 1,
            "Na": 2,
            "Mg": 3,
            "Al": 6,
            "Si": 4,
            "P": 0,
            "S": 0,
            "Cl": 5,
            "Ar": 1,
            "K": 2,
            "Ca": 3,
            "Sc": 7,
            "Ti": 7,
            "V": 7,
            "Cr": 7,
            "Mn": 7,
            "Fe": 7,
            "Co": 7,
            "Ni": 7,
            "Cu": 7,
            "Zn": 7,
            "Ga": 6,
            "Ge": 4,
            "As": 4,
            "Se": 0,
            "Br": 5,
            "Kr": 1,
            "Rb": 2,
            "Sr": 3,
            "Y": 7,
            "Zr": 7,
            "Nb": 7,
            "Mo": 7,
            "Tc": 7,
            "Ru": 7,
            "Rh": 7,
            "Pd": 7,
            "Ag": 7,
            "Cd": 7,
            "In": 6,
            "Sn": 6,
            "Sb": 4,
            "Te": 4,
            "I": 5,
            "Xe": 1,
            "Cs": 2,
            "Ba": 3,
            "La": 8,
            "Ce": 8,
            "Pr": 8,
            "Nd": 8,
            "Pm": 8,
            "Sm": 8,
            "Eu": 8,
            "Gd": 8,
            "Tb": 8,
            "Dy": 8,
            "Ho": 8,
            "Er": 8,
            "Tm": 8,
            "Yb": 8,
            "Lu": 8,
            "Hf": 7,
            "Ta": 7,
            "W": 7,
            "Re": 7,
            "Os": 7,
            "Ir": 7,
            "Pt": 7,
            "Au": 7,
            "Hg": 7,
            "Tl": 6,
            "Pb": 6,
            "Bi": 6,
            "Po": 4,
            "At": 5,
            "Rn": 1,
            "Fr": 2,
            "Ra": 3,
            "Ac": 9,
            "Th": 9,
            "Pa": 9,
            "U": 9,
            "Np": 9,
            "Pu": 9,
            "Am": 9,
            "Cm": 9,
            "Bk": 9,
            "Cf": 9,
            "Es": 9,
            "Fm": 9,
            "Md": 9,
            "No": 9,
            "Lr": 9,
            "Rf": 7,
            "Db": 7,
            "Sg": 7,
            "Bh": 7,
            "Hs": 7
        }

        super(StructureDataset, self).__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return os.path.join(self.root, self.data_path)

    @property
    def processed_dir(self):
        return os.path.join(self.root, self.processdir)

    @property
    def processed_file_names(self):
        return self.name + '.pt'

    def process(self):
        mat_data = torch.load(self.raw_file_names)

        data_list = []
        features = self._get_attribute_lookup(self.atom_features)

        for i in tqdm(range(len(mat_data))):
            if mat_data[i] is None:
                print(f"Skipping invalid entry at index {i}")
                continue            
            z = mat_data[i].x
            mat_data[i].atom_numbers = z

            group_feats = []
            for atom in z:
                group_feats.append(self.group_id[periodictable.elements[int(atom)].symbol])
            group_feats = torch.tensor(np.array(group_feats)).type(torch.LongTensor)
            identity_matrix = torch.eye(10)
            g_feats = identity_matrix[group_feats]
            if len(list(g_feats.size())) == 1:
                g_feats = g_feats.unsqueeze(0)

            f = torch.tensor(features[mat_data[i].atom_numbers.long().squeeze(1)]).type(torch.FloatTensor)
            if len(mat_data[i].atom_numbers) == 1:
                f = f.unsqueeze(0)

            mat_data[i].x = f
            mat_data[i].g_feats = g_feats

            mat_data[i].y = (self.labels[i] - self.mean) / self.std
            mat_data[i].label = self.labels[i]

            data_list.append(mat_data[i])

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        mat_data, slices = self.collate(data_list)

        print('Saving...')
        torch.save((mat_data, slices), self.processed_paths[0])

    @staticmethod
    def _get_attribute_lookup(atom_features: str = "cgcnn"):
        max_z = max(v["Z"] for v in chem_data.values())

        template = get_node_attributes("C", atom_features)

        features = np.zeros((1 + max_z, len(template)))

        for element, v in chem_data.items():
            z = v["Z"]
            x = get_node_attributes(element, atom_features)

            if x is not None:
                features[z, :] = x

        return features


# def load_radius_graphs(
#         df: pd.DataFrame,
#         name: str = "dft_3d",
#         target: str = "",
#         radius: float = 4.0,
#         max_neighbors: int = 16,
#         cachedir: Optional[Path] = None,
# ):
#     def atoms_to_graph(atoms):
#         structure = Atoms.from_dict(atoms)
#         sps_features = []
#         for ii, s in enumerate(structure.elements):
#             feat = list(get_node_attributes(s, atom_features="atomic_number"))
#             sps_features.append(feat)
            
#         sps_features = np.array(sps_features)
#         node_features = torch.tensor(sps_features).type(
#             torch.get_default_dtype()
#         )
#         edges = nearest_neighbor_edges(atoms=structure, cutoff=radius, max_neighbors=max_neighbors)
#         u, v, r = build_undirected_edgedata(atoms=structure, edges=edges)

#         data = Data(x=node_features, edge_index=torch.stack([u, v]), edge_attr=r.norm(dim=-1))
#         return data

#     if cachedir is not None:
#         cachefile = cachedir / f"{name}-{target}-radius.bin"
#     else:
#         cachefile = None

#     if cachefile is not None and cachefile.is_file():
#         pass
#     else:
#         graphs = df["atoms"].parallel_apply(atoms_to_graph).values
#         torch.save(graphs, cachefile)


def build_features_from_atoms(atoms, graph_method='crystalnn'):

    # Convert Atoms to pymatgen Structure
    lattice = atoms.lattice_mat  # 3x3 lattice matrix
    frac_coords = atoms.frac_coords  # Fractional coordinates
    atom_types = atoms.atomic_numbers  # Atomic numbers
    
    # Create pymatgen Structure object
    pymatgen_structure = Structure(
        lattice=Lattice(lattice),
        species=atom_types,
        coords=frac_coords,
        coords_are_cartesian=False
    )

    # Extract lattice parameters
    lengths = pymatgen_structure.lattice.abc  # [a, b, c]
    angles = pymatgen_structure.lattice.angles  # [alpha, beta, gamma]
    
    # Construct the graph if a method is specified
    edge_indices, to_jimages = [], []
    if graph_method != 'none':
        if graph_method == 'crystalnn':
            # crystal_graph = StructureGraph.from_local_env_strategy(pymatgen_structure, CrystalNN())
            try:
                crystal_graph = StructureGraph.from_local_env_strategy(pymatgen_structure, CrystalNN())
            except ValueError as e:
                # print(f"Error: {e}")
                # print("Lattice matrix:\n", pymatgen_structure.lattice.matrix)
                # print("Fractional coordinates:\n", pymatgen_structure.frac_coords)
                return None  # 或其他默认处理方式
        else:
            raise NotImplementedError(f"Graph method '{graph_method}' is not supported.")

        # Extract edges and PBC offsets
        for i, j, to_jimage in crystal_graph.graph.edges(data='to_jimage'):
            edge_indices.append([j, i])
            to_jimages.append(to_jimage)
            edge_indices.append([i, j])
            to_jimages.append(tuple(-tj for tj in to_jimage))

    # Convert to numpy arrays
    edge_indices = np.array(edge_indices, dtype=int)
    to_jimages = np.array(to_jimages, dtype=int)
    lengths, angles = np.array(lengths), np.array(angles)
    num_atoms = len(atom_types)

    return frac_coords, atom_types, lengths, angles, edge_indices, to_jimages, num_atoms



from concurrent.futures import ProcessPoolExecutor, TimeoutError
from timeout_decorator import timeout, TimeoutError
import signal
import pandas as pd
import torch
from pathlib import Path
from typing import Optional
import numpy as np

# Custom timeout exception
class TimeoutException(Exception):
    pass

# Timeout handler function
def timeout_handler(signum, frame):
    raise TimeoutException("Function timed out")

# Register the timeout handler
signal.signal(signal.SIGALRM, timeout_handler)



def load_infinite_graphs(
        df: pd.DataFrame,
        name: str = "dft_3d",
        target: str = "",
        cachedir: Optional[Path] = Path('cache'),
        infinite_funcs=[],
        infinite_params=[],
        R=5,
):
    timeout = 400  # 设定超时时间为 150 秒
    # @timeout(200)  # 限制 atoms_to_graph 函数的执行时间为 200 秒
    def atoms_to_graph(atoms):
        """Convert structure dict to DGLGraph."""
        structure = Atoms.from_dict(atoms)       
        # build up atom attribute tensor
        sps_features = []
        for ii, s in enumerate(structure.elements):
            feat = list(get_node_attributes(s, atom_features="atomic_number"))
            sps_features.append(feat)

        sps_features = np.array(sps_features)
        node_features = torch.tensor(sps_features).type(
            torch.get_default_dtype()
        )

        u = torch.arange(0, node_features.size(0), 1).unsqueeze(1).repeat((1, node_features.size(0))).flatten().long()
        v = torch.arange(0, node_features.size(0), 1).unsqueeze(0).repeat((node_features.size(0), 1)).flatten().long()

        edge_index = torch.stack([u, v])

        lattice_mat = structure.lattice_mat.astype(dtype=np.double)

        # vecs = structure.cart_coords[u.flatten().numpy().astype(np.int)] - structure.cart_coords[v.flatten().numpy().astype(np.int)]
        vecs = structure.cart_coords[u.flatten().numpy().astype(int)] - structure.cart_coords[v.flatten().numpy().astype(int)]
        
        inf_edge_attr = torch.FloatTensor(np.stack([getattr(algorithm, func)(vecs, lattice_mat, param=param, R=R)
                                     for func, param in zip(infinite_funcs, infinite_params)], 1))
        edges = nearest_neighbor_edges(atoms=structure, cutoff=4, max_neighbors=16)
        u, v, r = build_undirected_edgedata(atoms=structure, edges=edges)
        
        # frac_coords, atom_types, lengths, angles, edge_indices, to_jimages, num_atoms = build_features_from_atoms(structure, graph_method='crystalnn')
    
    
        try:
            # Build graph features
            frac_coords, atom_types, lengths, angles, edge_indices, to_jimages, num_atoms = build_features_from_atoms(structure, graph_method='crystalnn')

            # 检查是否包含 NaN 数据
            if (
                np.any(np.isnan(frac_coords)) or 
                np.any(np.isnan(lengths)) or 
                np.any(np.isnan(angles)) or 
                np.any(np.isnan(edge_indices)) or 
                np.any(np.isnan(to_jimages))
            ):
                print("Skipping structure due to NaN values in build_features_from_atoms output.")
                return None  # 或继续处理下一个结构

        except Exception as e:
            print(f"Error in build_features_from_atoms: {e}")
            return None  # 跳过有问题的数据
            # Build graph features
        #  frac_coords, atom_types, lengths, angles, edge_indices, to_jimages, num_atoms = build_features_from_atoms(structure, graph_method='crystalnn')
        data = Data(x=node_features, 
                    edge_attr=r.norm(dim=-1), 
                    edge_index=torch.stack([u, v]), 
                    inf_edge_index=edge_index,
                    inf_edge_attr=inf_edge_attr,
                    frac_coords=torch.Tensor(frac_coords),
                    atom_types=torch.LongTensor(atom_types),
                    lengths=torch.Tensor(lengths).view(1, -1),
                    angles=torch.Tensor(angles).view(1, -1),
                    edge_index2=torch.LongTensor(edge_indices.T).contiguous(),
                    to_jimages=torch.LongTensor(to_jimages),
                    num_atoms=num_atoms,
                    num_bonds=edge_indices.shape[0])
   
        return data
    # Wrapper function with timeout
    def safe_atoms_to_graph(atoms):
        """Safe wrapper for atoms_to_graph with timeout."""
        #  signal.alarm(timeout)  # Start the timeout clock
        signal.alarm(int(timeout))

        try:
            return atoms_to_graph(atoms)
        except TimeoutException:
            # print(f"Timeout occurred for sample {atoms}")
            print(f"Timeout occurred for sample with ID: {atoms['id']}" if 'id' in atoms else "Timeout occurred for a sample.")

            return None  # Return None for samples that timed out
        finally:
            signal.alarm(0)  # Disable the alarm after function completes

    if cachedir is not None:
        cachefile = cachedir / f"{name}-{target}-infinite.bin"
    else:
        cachefile = None

    # Load from cache if available
    if cachefile is not None and cachefile.is_file():
        graphs = torch.load(cachefile)
    else:
        # Apply the safe_atoms_to_graph function
        graphs = df["atoms"].parallel_apply(safe_atoms_to_graph).values
        if cachefile is not None:
            torch.save(graphs, cachefile)

    
    
#     if cachedir is not None:
#         cachefile = cachedir / f"{name}-{target}-infinite.bin"
#     else:
#         cachefile = None

#     if cachefile is not None and cachefile.is_file():
#         pass
#     else:
#         graphs = df["atoms"].parallel_apply(atoms_to_graph).values
#         torch.save(graphs, cachefile)
        
# def load_infinite_graphs(
#         df: pd.DataFrame,
#         name: str = "dft_3d",
#         target: str = "",
#         cachedir: Optional[Path] = Path('cache'),
#         infinite_funcs=[],
#         infinite_params=[],
#         R=5,
# ):
#     def atoms_to_graph(atoms):
#         """Convert structure dict to DGLGraph."""
#         structure = Atoms.from_dict(atoms)       
#         # build up atom attribute tensor
#         sps_features = []
#         for ii, s in enumerate(structure.elements):
#             feat = list(get_node_attributes(s, atom_features="atomic_number"))
#             sps_features.append(feat)

#         sps_features = np.array(sps_features)
#         node_features = torch.tensor(sps_features).type(
#             torch.get_default_dtype()
#         )

#         u = torch.arange(0, node_features.size(0), 1).unsqueeze(1).repeat((1, node_features.size(0))).flatten().long()
#         v = torch.arange(0, node_features.size(0), 1).unsqueeze(0).repeat((node_features.size(0), 1)).flatten().long()

#         edge_index = torch.stack([u, v])

#         lattice_mat = structure.lattice_mat.astype(dtype=np.double)

#         # vecs = structure.cart_coords[u.flatten().numpy().astype(np.int)] - structure.cart_coords[v.flatten().numpy().astype(np.int)]
#         vecs = structure.cart_coords[u.flatten().numpy().astype(int)] - structure.cart_coords[v.flatten().numpy().astype(int)]
        
#         inf_edge_attr = torch.FloatTensor(np.stack([getattr(algorithm, func)(vecs, lattice_mat, param=param, R=R)
#                                      for func, param in zip(infinite_funcs, infinite_params)], 1))
#         edges = nearest_neighbor_edges(atoms=structure, cutoff=4, max_neighbors=16)
#         u, v, r = build_undirected_edgedata(atoms=structure, edges=edges)
        
#         # frac_coords, atom_types, lengths, angles, edge_indices, to_jimages, num_atoms = build_features_from_atoms(structure, graph_method='crystalnn')
#         try:
#             # Build graph features
#             frac_coords, atom_types, lengths, angles, edge_indices, to_jimages, num_atoms = build_features_from_atoms(structure, graph_method='crystalnn')

#             # 检查是否包含 NaN 数据
#             if (
#                 np.any(np.isnan(frac_coords)) or 
#                 np.any(np.isnan(lengths)) or 
#                 np.any(np.isnan(angles)) or 
#                 np.any(np.isnan(edge_indices)) or 
#                 np.any(np.isnan(to_jimages))
#             ):
#                 print("Skipping structure due to NaN values in build_features_from_atoms output.")
#                 return None  # 或继续处理下一个结构

#         except Exception as e:
#             print(f"Error in build_features_from_atoms: {e}")
#             return None  # 跳过有问题的数据
#         # print("Fractional coordinates:", frac_coords)
#         # print("Atomic types:", atom_types)
#         # print("Lattice lengths:", lengths)
#         # print("Lattice angles:", angles)
#         # print("Edge indices:", edge_indices)
#         # print("PBC offsets:", to_jimages)
#         # print("Number of atoms:", num_atoms)
        
        
#         # data = Data(x=node_features, edge_attr=r.norm(dim=-1), edge_index=torch.stack([u, v]), inf_edge_index=edge_index,
#         #             inf_edge_attr=inf_edge_attr)
        
#         data = Data(x=node_features, 
#                     edge_attr=r.norm(dim=-1), 
#                     edge_index=torch.stack([u, v]), 
#                     inf_edge_index=edge_index,
#                     inf_edge_attr=inf_edge_attr,
#                     frac_coords=torch.Tensor(frac_coords),
#                     atom_types=torch.LongTensor(atom_types),
#                     lengths=torch.Tensor(lengths).view(1, -1),
#                     angles=torch.Tensor(angles).view(1, -1),
#                     edge_index2=torch.LongTensor(edge_indices.T).contiguous(),
#                     to_jimages=torch.LongTensor(to_jimages),
#                     num_atoms=num_atoms,
#                     num_bonds=edge_indices.shape[0])
#         return data
#     def atoms_to_graph_with_timeout(atoms):
#         """Wrapper to apply timeout on atoms_to_graph."""
#         try:
#             with Pool(processes=1) as pool:  # 使用单独的进程池处理
#                 result = pool.apply_async(atoms_to_graph, (atoms,))
#                 return result.get(timeout=200)  # 设置超时时间
#         except TimeoutError:
#             print(f"Skipping structure due to timeout after {timeout_duration} seconds.")
#             return None

#     if cachedir is not None:
#         cachefile = cachedir / f"{name}-{target}-infinite.bin"
#     else:
#         cachefile = None

#     if cachefile is not None and cachefile.is_file():
#         pass
#     else:
#         graphs = []
#         for atoms in df["atoms"]:
#             graph = atoms_to_graph_with_timeout(atoms)
#             if graph is not None:
#                 graphs.append(graph)
#         torch.save(graphs, cachefile)       
    
#     def process_in_chunks(df, chunk_size, atoms_to_graph, cachefile):
#         num_rows = len(df)
#         graphs = []

#         # 检查缓存文件是否存在并加载已有结果
#         if os.path.exists(cachefile):
#             graphs = torch.load(cachefile)
#             processed_rows = len(graphs)  # 获取已经处理的行数
#             print(f"Resuming from chunk {processed_rows // chunk_size}...")
#         else:
#             processed_rows = 0  # 如果缓存不存在，则从头开始

#         # 计算已处理的块数
#         start_chunk = processed_rows // chunk_size

#         # 定义一个包装函数，用于捕获每个任务的异常
#         def safe_atoms_to_graph(atoms):
#             try:
#                 # 去除元素中的空格
#                 if "elements" in atoms and isinstance(atoms["elements"], list):
#                     atoms["elements"] = [el.strip() for el in atoms["elements"]]

#                 return atoms_to_graph(atoms)
#             except KeyError as e:
#                 print(f"Skipping invalid structure due to missing key: {e}")
#                 return None  # 返回 None 以跳过该结构
#             except Exception as e:
#                 print(f"Error processing structure: {e}")
#                 return None  # 捕获其他可能的异常并跳过

#         # 使用 tqdm 包裹迭代器，添加进度条
#         for start_idx in tqdm(range(start_chunk * chunk_size, num_rows, chunk_size), desc="Processing chunks", unit="chunk"):
#             end_idx = min(start_idx + chunk_size, num_rows)
#             chunk = df.iloc[start_idx:end_idx]

#             # 处理当前的 chunk
#             chunk_graphs = Parallel(n_jobs=8)(
#                 delayed(safe_atoms_to_graph)(atoms) for atoms in chunk["atoms"]
#             )

#             # 过滤掉返回 None 的元素（即出现异常的任务）
#             chunk_graphs = [graph for graph in chunk_graphs if graph is not None]
            
#             if not chunk_graphs:
#                 print(f"All graphs in chunk [{start_idx}:{end_idx}] are invalid.")
    
#             # 将当前块的结果添加到 graphs 中
#             graphs.extend(chunk_graphs)

#             # 保存中间结果
#             torch.save(graphs, cachefile)
#             print(f"Intermediate cache saved: {cachefile}, Size: {os.path.getsize(cachefile)} bytes")

#         return graphs

#     # 检查缓存文件是否存在
#     if cachedir is not None:
#         cachefile = cachedir / f"{name}-{target}-infinite.bin"
#     else:
#         cachefile = None

#     if cachefile is not None and cachefile.is_file():
#         pass
#     else:
#         # 替换原来的 parallel_apply 为分块处理
#         graphs = process_in_chunks(df, chunk_size=1000, atoms_to_graph=atoms_to_graph, cachefile=cachefile)
#         torch.save(graphs, cachefile)    
#         if graphs:
#             print(f"Total graphs generated: {len(graphs)}")
#         else:
#             print("No graphs generated.")
    
#     if cachedir is not None:
#         cachefile = cachedir / f"{name}-{target}-infinite.bin"
#     else:
#         cachefile = None

#     if cachefile is not None and cachefile.is_file():
#         pass
#     else:
#         graphs = df["atoms"].parallel_apply(atoms_to_graph).values
#         torch.save(graphs, cachefile)

# 在pvk中把这个函数删了

def get_id_train_val_test(
        total_size=1000,
        split_seed=123,
        train_ratio=None,
        val_ratio=0.1,
        test_ratio=0.1,
        n_train=None,
        n_test=None,
        n_val=None,
        keep_data_order=False,
):
    """Get train, val, test IDs."""
    if (
            train_ratio is None
            and val_ratio is not None
            and test_ratio is not None
    ):
        if train_ratio is None:
            assert val_ratio + test_ratio < 1
            train_ratio = 1 - val_ratio - test_ratio
            print("Using rest of the dataset except the test and val sets.")
        else:
            assert train_ratio + val_ratio + test_ratio <= 1

    if n_train is None:
        n_train = int(train_ratio * total_size)
    if n_test is None:
        n_test = int(test_ratio * total_size)
    if n_val is None:
        n_val = int(val_ratio * total_size)
    ids = list(np.arange(total_size))
    if not keep_data_order:
        random.seed(split_seed)
        random.shuffle(ids)

    if n_train + n_val + n_test > total_size:
        raise ValueError(
            "Check total number of samples.",
            n_train + n_val + n_test,
            ">",
            total_size,
        )

    id_train = ids[:n_train]
    id_val = ids[-(n_val + n_test): -n_test]  # noqa:E203
    id_test = ids[-n_test:]
    return id_train, id_val, id_test


def get_torch_dataset(
        dataset=None,
        root="",
        cachedir="",
        processdir="",
        name="",
        id_tag="jid",
        target="",
        atom_features="",
        normalize=False,
        euclidean=False,
        cutoff=4.0,
        max_neighbors=16,
        infinite_funcs=[],
        infinite_params=[],
        R=5,
        mean=0.0,
        std=1.0,
):
    """Get Torch Dataset."""
    df = pd.DataFrame(dataset)
    vals = df[target].values
    print("data range", np.max(vals), np.min(vals))
    cache = os.path.join(root, cachedir)
    if not os.path.exists(cache):
        os.makedirs(cache)
    if euclidean:
        load_radius_graphs(
            df,
            radius=cutoff,
            max_neighbors=max_neighbors,
            name=name + "-" + str(cutoff),
            target=target,
            cachedir=Path(cache),
        )

        data = StructureDataset(
            df,
            os.path.join(cachedir, f"{name}-{cutoff}-{target}-radius.bin"),
            processdir,
            target=target,
            name=f"{name}-{cutoff}-{target}-radius",
            atom_features=atom_features,
            id_tag=id_tag,
            root=root,
            mean=mean,
            std=std,
            normalize=normalize,
        )
    else:
        load_infinite_graphs(
            df,
            name=name,
            target=target,
            cachedir=Path(cache),
            infinite_funcs=infinite_funcs,
            infinite_params=infinite_params,
            R=R,
        )

        data = StructureDataset(
            df,
            os.path.join(cachedir, f"{name}-{target}-infinite.bin"),
            processdir,
            target=target,
            name=f"{name}-{target}-infinite",
            atom_features=atom_features,
            id_tag=id_tag,
            root=root,
            mean=mean,
            std=std,
            normalize=normalize,
        )
    return data


def get_train_val_loaders(
        dataset: str = "dft_3d",
        root: str = "",
        cachedir: str = "",
        processdir: str = "",
        dataset_array=None,
        target: str = "formation_energy_peratom",
        atom_features: str = "cgcnn",
        n_train=None,
        n_val=None,
        n_test=None,
        train_ratio=None,
        val_ratio=0.1,
        test_ratio=0.1,
        batch_size: int = 64,
        split_seed: int = 123,
        keep_data_order=False,
        workers: int = 4,
        pin_memory: bool = True,
        id_tag: str = "jid",
        normalize=False,
        euclidean=False,
        cutoff: float = 4.0,
        max_neighbors: int = 16,
        infinite_funcs=[],
        infinite_params=[],
        R=5,
):
    if not dataset_array:
        d = jdata(dataset)
    else:
        d = dataset_array

    dat = []
    all_targets = []

    for i in d:
        if isinstance(i[target], list):
            all_targets.append(torch.tensor(i[target]))
            dat.append(i)

        elif (
                i[target] is not None
                and i[target] != "na"
                and not math.isnan(i[target])
        ):
            dat.append(i)
            all_targets.append(i[target])

    id_train, id_val, id_test = get_id_train_val_test(
        total_size=len(dat),
        split_seed=split_seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        n_train=n_train,
        n_test=n_test,
        n_val=n_val,
        keep_data_order=keep_data_order,
    )
    ids_train_val_test = {}
    ids_train_val_test["id_train"] = [dat[i][id_tag] for i in id_train]
    ids_train_val_test["id_val"] = [dat[i][id_tag] for i in id_val]
    ids_train_val_test["id_test"] = [dat[i][id_tag] for i in id_test]
    dumpjson(
        data=ids_train_val_test,
        filename=os.path.join(root, "ids_train_val_test.json"),
    )
    dataset_train = [dat[x] for x in id_train]
    dataset_val = [dat[x] for x in id_val]
    dataset_test = [dat[x] for x in id_test]

    # print('using mp bulk dataset')
    # with open('/data/kruskallin/bulk_megnet_train.pkl', 'rb') as f:
    #     dataset_train = pk.load(f)
    # with open('/data/kruskallin/bulk_megnet_val.pkl', 'rb') as f:
    #     dataset_val = pk.load(f)
    # with open('/data/kruskallin/bulk_megnet_test.pkl', 'rb') as f:
    #     dataset_test = pk.load(f)
    #
    # target = 'bulk modulus'

    # print('using mp shear dataset')
    # with open('/data/kruskallin/shear_megnet_train.pkl', 'rb') as f:
    #     dataset_train = pk.load(f)
    # with open('/data/kruskallin/shear_megnet_val.pkl', 'rb') as f:
    #     dataset_val = pk.load(f)
    # with open('/data/kruskallin/shear_megnet_test.pkl', 'rb') as f:
    #     dataset_test = pk.load(f)
    # target = 'shear modulus'

    start = time.time()
    train_data = get_torch_dataset(
        dataset=dataset_train,
        root=root,
        cachedir=cachedir,
        processdir=processdir,
        name=dataset + "_train",
        id_tag=id_tag,
        target=target,
        atom_features=atom_features,
        normalize=normalize,
        euclidean=euclidean,
        cutoff=cutoff,
        max_neighbors=max_neighbors,
        infinite_funcs=infinite_funcs,
        infinite_params=infinite_params,
        R=R,
    )

    mean = train_data.mean
    std = train_data.std

    val_data = get_torch_dataset(
        dataset=dataset_val,
        root=root,
        cachedir=cachedir,
        processdir=processdir,
        name=dataset + "_val",
        id_tag=id_tag,
        target=target,
        atom_features=atom_features,
        normalize=normalize,
        euclidean=euclidean,
        cutoff=cutoff,
        max_neighbors=max_neighbors,
        infinite_funcs=infinite_funcs,
        infinite_params=infinite_params,
        R=R,
        mean=mean,
        std=std
    )

    test_data = get_torch_dataset(
        dataset=dataset_test,
        root=root,
        cachedir=cachedir,
        processdir=processdir,
        name=dataset + "_test",
        id_tag=id_tag,
        target=target,
        atom_features=atom_features,
        normalize=normalize,
        euclidean=euclidean,
        cutoff=cutoff,
        max_neighbors=max_neighbors,
        infinite_funcs=infinite_funcs,
        infinite_params=infinite_params,
        R=R,
        mean=mean,
        std=std,
    )

    print("------processing time------: " + str(time.time() - start))

    # use a regular pytorch dataloader
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )

    print("n_train:", len(train_loader.dataset))
    print("n_val:", len(val_loader.dataset))
    print("n_test:", len(test_loader.dataset))
    return (
        train_loader,
        val_loader,
        test_loader,
        mean,
        std,
    )
