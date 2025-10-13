from torch.utils.data.dataset import Dataset
import torch
import numpy as np
from torch.distributions import Bernoulli
from torch_geometric.data.data import Data
from torch_geometric.data.batch import Batch
from torch_geometric.utils.dropout import dropout_edge
import random

def collate_fp(data):
    graph_list = []
    fp_list = []
    for item in data:
        graph_list.append(item[0])
        fp_list.append(item[1])
    return graph_list, torch.stack(fp_list,dim=0)

def collate_mask(data):

    drug_data = []
    mask_feat_list = []
    mask_indices_list = []
    cumu_nodes = 0
    for item in data:
        drug_data.append(item[0])
        mask_feat_list.append(item[1])
        mask_indices_list.append(item[2] + cumu_nodes)
        cumu_nodes += item[0].c_size
    drug_list = Batch.from_data_list(drug_data)
    return drug_list, torch.cat(mask_feat_list, dim=0), np.concatenate(mask_indices_list, axis=0)

def collate(data):
    drug_list = Batch.from_data_list([ item[0] for item in data])
    label_list = [item[1] for item in data]
    return drug_list, torch.Tensor(label_list)

def negative_sampling(edge_index, num_neg_samples, num_nodes):
    # 根据edge_index进行负采样
    neg_samples = []
    edge_index = edge_index.t().tolist()
    for i in range(num_neg_samples):
        src = random.randint(0, num_nodes - 1)
        dst = random.randint(0, num_nodes - 1)
        while [src, dst] in edge_index[1] or dst == src:
            src = random.randint(0, num_nodes - 1)
            dst = random.randint(0, num_nodes - 1)
        neg_samples.append((src, dst))
    neg_samples = torch.LongTensor(neg_samples).t()
    return neg_samples



class myDataset(Dataset):
    def __init__(self, dataframe=None, smiles_graph=None, mask_node_ratio = None, remove_edge_ratio = None):
        self.smiles_list = list(dataframe['SMILES'])
        self.smiles_graph = smiles_graph
        self.label_list = list(dataframe['pIC50'])
        self.mask_node_ratio = mask_node_ratio
        self.remove_edge_ratio = remove_edge_ratio

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, index):
        smile = self.smiles_list[index]
        features, edge_index, c_size = self.smiles_graph[smile]
        if self.mask_node_ratio != None:
            num_nodes_to_mask = int(self.mask_node_ratio * c_size)
            mask_indices = np.random.choice(c_size, num_nodes_to_mask, replace=False)
            #节点掩码
            features_ = features.clone()
            mask_feat = features_[mask_indices]
            features_[mask_indices] = 0
            if self.remove_edge_ratio != None:
                edge_index_ = edge_index.clone()
                # 边掩码
                edge_index_st, edge_index_mask = dropout_edge(edge_index_, self.remove_edge_ratio)
                # 边重构正样本
                # pos_edge_index = edge_index_[:,~edge_index_mask]
                edge_indices = np.random.choice(edge_index_.shape[1], int(0.5 * edge_index_.shape[1]), replace=False)
                pos_edge_index = edge_index_[:,edge_indices]
                # 边重构负样本
                neg_edge_index = negative_sampling(edge_index_, pos_edge_index.shape[1], num_nodes=c_size)
                #封装DATA
                drug_data = Data(x=features_, edge_index = edge_index_st, pos_edge_index = pos_edge_index, neg_edge_index = neg_edge_index, c_size = c_size)
                return drug_data, mask_feat, mask_indices
            else:
                drug_data = Data(x=features_, edge_index = edge_index, c_size = c_size)
                return drug_data, mask_feat, mask_indices
        else:
            label = self.label_list[index]
            drug_data = Data(x=features, edge_index=edge_index, c_size = c_size)
            return drug_data, label






# class my_cl_Dataset(Dataset):
#     def __init__(self, dataframe=None, smiles_graph=None, mask_node_ratio = None, remove_edge_ratio = None):
#         self.smiles_list = list(dataframe['SMILES'])
#         self.smiles_graph = smiles_graph
#         self.label_list = list(dataframe['pIC50'])
#         self.mask_node_ratio = mask_node_ratio
#         self.remove_edge_ratio = remove_edge_ratio
#
#     def __len__(self):
#         return len(self.smiles_list)
#
#     def __getitem__(self, index):
#         smile = self.smiles_list[index]
#         graph = self.smiles_graph[smile]
#         if self.mask_node_ratio != None:
#             with graph.local_scope():
#                 num_nodes = graph.number_of_nodes()
#                 num_nodes_to_mask = int(self.mask_node_ratio * num_nodes)
#                 mask_indices1 = np.random.choice(num_nodes, num_nodes_to_mask, replace=False)
#                 mask_indices2 = np.random.choice(num_nodes, num_nodes_to_mask, replace=False)
#                 n_feat1 = graph.ndata['n_feat'].clone()
#                 e_feat = graph.edata['e_feat'].clone()
#                 n_feat2 = graph.ndata['n_feat'].clone()
#                 # e_feat2 = graph.edata['e_feat'].clone()
#                 mask_feat1 = n_feat1[mask_indices1]
#                 mask_feat2 = n_feat2[mask_indices2]
#                 n_feat1[mask_indices1] = 0
#                 n_feat2[mask_indices2] = 0
#                 new_g1 = dgl.graph(graph.edges(),num_nodes=graph.number_of_nodes())
#                 new_g1.ndata['n_feat'] = n_feat1
#                 new_g1.edata['e_feat'] = e_feat
#                 new_g2 = dgl.graph(graph.edges(), num_nodes=graph.number_of_nodes())
#                 new_g2.ndata['n_feat'] = n_feat2
#                 new_g2.edata['e_feat'] = e_feat
#                 if self.remove_edge_ratio != None:
#                     new_g = my_drop_edge(new_g1, self.remove_edge_ratio)
#             return (new_g1, mask_feat1, mask_indices1), (new_g2, mask_feat2, mask_indices2)
#         else:
#             label = self.label_list[index]
#             return graph, label












