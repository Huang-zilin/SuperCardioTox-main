# -*- coding:utf-8 -*-
"""
作者：毕宸浩
日期：2024年04月24日
"""
import torch.nn as nn
from torch_geometric.nn import GraphConv,GCNConv,GatedGraphConv,TAGConv,ARMAConv,SGConv,ResGatedGraphConv,LEConv,FAConv,SAGEConv,GATConv,GATv2Conv,TransformerConv,AGNNConv,MFConv,FeaStConv
from torch_geometric.nn import ClusterGCNConv,GENConv,SuperGATConv,EGConv,GeneralConv
from torch_geometric.nn import global_mean_pool as gmp


class finetuneGNN(nn.Module):
    def __init__(self,input_dim = 78, hidden_dim1 = 128, hidden_dim2 = 156,output_dim = 1):
        super(finetuneGNN, self).__init__()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.gnn1 = GraphConv(input_dim,hidden_dim1)#0.556
        self.gnn2 = GCNConv(input_dim,hidden_dim1)#0.587
        self.gnn3 = GatedGraphConv(input_dim,hidden_dim1)#0.577    78/78
        self.gnn4 = TAGConv(input_dim,hidden_dim1)#0.530   0.525   0.524    0.522
        self.gnn5 = ARMAConv(input_dim,hidden_dim1)#0.57
        self.gnn6 = SGConv(input_dim,hidden_dim1)#0.598
        # self.gnn7 = FAConv(input_dim,hidden_dim1)#
        # self.gnn8 = ResGatedGraphConv(input_dim,hidden_dim1)#0.56
        # self.gnn9 = LEConv(input_dim,hidden_dim1)#0.554
        # self.gnn10 = FAConv(input_dim,hidden_dim1)
        # self.gnn11 = SAGEConv(input_dim,hidden_dim1)#0.565
        # self.gnn12 = GATConv(input_dim,hidden_dim1)#0.594
        # self.gnn13 = GATv2Conv(input_dim,hidden_dim1)#0.587
        # self.gnn14 = TransformerConv(input_dim,hidden_dim1)#0.571
        # self.gnn15 = AGNNConv(input_dim,hidden_dim1)#0.76
        # self.gnn16 = MFConv(input_dim,hidden_dim1)#0.570
        # self.gnn17 = FeaStConv(input_dim,hidden_dim1)#0.612
        # self.gnn18 = ClusterGCNConv(input_dim,hidden_dim1)#0.565
        # self.gnn19 = GENConv(input_dim,hidden_dim1)#0.553
        # self.gnn20 = SuperGATConv(input_dim,hidden_dim1)#0.582
        # # self.gnn21 = EGConv(input_dim,hidden_dim1)#0.577
        # self.gnn22 = GeneralConv(input_dim,hidden_dim1)#0.545
        # self.gnn23 = TAGConv(hidden_dim1*4,128*2)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim1,hidden_dim1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim1, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim1, output_dim)
        )


    def forward(self, drug_data):
        n_feat, edge_index, batch = drug_data.x, drug_data.edge_index, drug_data.batch
        n_feat = self.dropout(self.relu(self.gnn6(n_feat,edge_index)))
        n_feat = gmp(n_feat, batch)
        out = self.classifier(n_feat)
        return out