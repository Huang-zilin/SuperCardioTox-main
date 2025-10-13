# -*- coding:utf-8 -*-
"""
作者：毕宸浩
日期：2024年04月23日
"""
import torch.nn as nn
from torch_geometric.nn.conv import GraphConv,GATConv
import torch
EPS = 1e-15

class Encoder(nn.Module):
    def __init__(self, node_dim = 78, hidden_dim = 128):
        super(Encoder, self).__init__()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.gnn1 = GraphConv(node_dim, hidden_dim)
        self.gnn2 = GraphConv(hidden_dim, hidden_dim)
        self.gnn3 = GraphConv(hidden_dim, node_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(node_dim)

    def forward(self, n_feat, edge_index):
        n_feat = self.gnn1(n_feat, edge_index)
        n_feat = self.bn1(n_feat)
        n_feat = self.dropout(self.relu(n_feat))
        n_feat = self.gnn2(n_feat, edge_index)
        n_feat = self.bn2(n_feat)
        n_feat = self.dropout(self.relu(n_feat))
        n_feat = self.gnn3(n_feat, edge_index)
        n_feat = self.bn3(n_feat)
        n_feat = self.dropout(n_feat)
        return n_feat

class InnerProductDecoder(nn.Module):
    def forward(self, z, edge_index, sigmoid=True):
        value = z[edge_index[0]] * z[edge_index[1]]
        value = value.sum(dim=1)
        return torch.sigmoid(value) if sigmoid else value

class AttentionDecoder(nn.Module):
    def __init__(self, input_dim = 78):
        super(AttentionDecoder, self).__init__()
        self.q = nn.Parameter(torch.Tensor(1, input_dim * 2))

    def forward(self, z, edge_index, sigmoid=True):
        value = torch.cat((z[edge_index[0]], z[edge_index[1]]), dim=-1)
        value = (value * self.q).sum(dim=-1)
        return torch.sigmoid(value) if sigmoid else value

class Decoder(nn.Module):
    def __init__(self,hidden_dim = 78):
        super(Decoder, self).__init__()
        self.enc_to_dec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gnn = GraphConv(hidden_dim,hidden_dim)
        self.activation = nn.PReLU()
    def forward(self, n_feat, edge_index, mask_node_indices):
        n_feat = self.activation(n_feat)
        n_feat = self.enc_to_dec(n_feat)
        n_feat[mask_node_indices] = 0
        n_feat = self.gnn(n_feat, edge_index)
        return n_feat


class preTrain(nn.Module):
    def __init__(self,node_dim=78, hidden_dim = 128):
        super(preTrain, self).__init__()
        self.encoder = Encoder(node_dim, hidden_dim)
        self.decoder = Decoder(node_dim)
        self.edge_decoder = InnerProductDecoder()
        # self.edge_decoder = AttentionDecoder(node_dim)
    def recon_loss(self, z, pos_edge_index, neg_edge_index=None):
        pos_loss = -torch.log(self.edge_decoder(z, pos_edge_index, sigmoid=True) + EPS).mean()
        # neg_loss = -torch.log(1 - self.edge_decoder(z, neg_edge_index, sigmoid=True) + EPS).mean()
        return pos_loss + 0

    def forward(self, drug_data, mask_node_indices):
        # n_feat, edge_index, pos_edge_index, neg_edge_index = drug_data.x, drug_data.edge_index, drug_data.pos_edge_index,drug_data.neg_edge_index
        n_feat, edge_index= drug_data.x, drug_data.edge_index
        n_feat = self.encoder(n_feat, edge_index)
        # edge_loss = self.recon_loss(n_feat, pos_edge_index, neg_edge_index)
        n_feat = self.decoder(n_feat, edge_index, mask_node_indices)
        return n_feat


# class preTrain(nn.Module):
#     def __init__(self,node_dim=78, hidden_dim = 128):
#         super(preTrain, self).__init__()
#         self.encocer = Encoder(node_dim, hidden_dim)
#         self.decoder = Decoder(node_dim)
#         self.pooling = AvgPooling()
#
#     def forward(self, graph_data1, graph_data2, mask_node_indices):
#         n_feat1 = graph_data1.ndata['n_feat']
#         n_feat1 = self.encocer(graph_data1, n_feat1)
#         n_feat1 = self.decoder(graph_data1, n_feat1, mask_node_indices)
#
#         n_feat2 = graph_data2.ndata['n_feat']
#         n_feat2 = self.encocer(graph_data2, n_feat2)
#         n_feat2 = self.decoder(graph_data2, n_feat2, mask_node_indices)
#         return n_feat1, n_feat2




# class preTrain(nn.Module):
#     def __init__(self,node_dim=78, hidden_dim = 128):
#         super(preTrain, self).__init__()
#         self.encocer = Encoder(node_dim, hidden_dim)
#         self.decoder = Decoder(node_dim)
#         self.pooling = AvgPooling()
#         # self.constrast = Contrast(node_dim, 0.5, ['g1', 'g2'])
#
#     def forward(self, graph_data1, graph_data2, mask_node_indices1, mask_node_indices2):
#         n_feat1 = graph_data1.ndata['n_feat']
#         n_feat1 = self.encocer(graph_data1, n_feat1)
#         # g_feat1 = self.pooling(graph_data1, n_feat1)
#         n_feat1 = self.decoder(graph_data1, n_feat1, mask_node_indices1)
#         g_feat1 = self.pooling(graph_data1, n_feat1)
#
#         n_feat2 = graph_data2.ndata['n_feat']
#         n_feat2 = self.encocer(graph_data2, n_feat2)
#         # g_feat2 = self.pooling(graph_data2, n_feat2)
#         n_feat2 = self.decoder(graph_data2, n_feat2, mask_node_indices2)
#         g_feat2 = self.pooling(graph_data2, n_feat2)
#         # loss_cl = self.constrast(g_feat1, g_feat2)
#         return n_feat1, n_feat2, g_feat1, g_feat2


# class myGNN(nn.Module):
#     def __init__(self, n_input_dim = 128, hidden_dim = 128):
#         super(myGNN, self).__init__()
#         self.relu = nn.ReLU()
#         self.sig = nn.Sigmoid()
#         self.node_fc = nn.Linear(n_input_dim, hidden_dim)
#
#     def forward(self, graph, node_feat):
#         with graph.local_scope():
#             n_feat = self.relu(self.node_fc(node_feat))
#             graph.ndata.update({'n_feat': n_feat})
#             graph.update_all(fn.copy_u('n_feat', 'm'), fn.sum('m', 'n_feat'))  #因为有自环，所以其实已经考虑本身特征了
#             node_feat = graph.ndata['n_feat']
#         return node_feat