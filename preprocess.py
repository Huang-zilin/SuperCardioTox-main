from rdkit import Chem
import numpy as np
import pandas as pd
import torch
import pickle as pkl
from tqdm import tqdm
from torch_geometric.utils import add_self_loops
import networkx as nx

def atom_features(atom):
    # Generating initial atomic descriptors based on atomic properties.
    return np.array(one_of_k_encoding_unk(atom.GetSymbol(),
                                          ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe', 'As',
                                           'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se',
                                           'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr',
                                           'Pt', 'Hg', 'Pb', 'Unknown']) +
                    one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
                    one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
                    one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
                    [atom.GetIsAromatic()])

def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception("input {0} not in allowable set{1}:".format(x, allowable_set))
    return list(map(lambda s: x == s, allowable_set))


def one_of_k_encoding_unk(x, allowable_set):
    """Maps inputs not in the allowable set to the last element."""
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def smile_to_graph(smile):
    smile = Chem.MolToSmiles(Chem.MolFromSmiles(smile))
    mol = Chem.MolFromSmiles(smile)
    c_size = mol.GetNumAtoms()

    features = []
    for atom in mol.GetAtoms():
        feature = atom_features(atom)
        # features.append(feature / sum(feature))
        features.append(feature)
    features = torch.Tensor(np.array(features))
    assert c_size == len(features)

    edges = []
    for bond in mol.GetBonds():
        edges.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
    g = nx.Graph(edges).to_directed()
    edge_index = []
    for e1, e2 in g.edges:
        edge_index.append([e1, e2])
    edge_index = torch.LongTensor(edge_index).transpose(1,0)
    return features, edge_index, c_size

def data_split():
    df_s1 = pd.read_csv('GraphDTA-master/GraphDTA-master/data/ic50/Table_S1.csv')
    smiles = list(df_s1['SMILES'])
    df_s1['SMILES'] = smiles
    df_s1.to_csv('mol_tox_pyg/data/new_IC50_all.csv',index=False)
if __name__ == '__main__':
    data_split()
    # type_dict = {'SINGLE':1, 'AROMATIC':2, 'DOUBLE':3, 'TRIPLE':4}
    df = pd.read_csv('mol_tox_pyg/data/new_IC50_all.csv')
    smiles = list(df['SMILES'])
    graph_dict = {}
    for smile in tqdm(smiles):
        g = smile_to_graph(smile)
        graph_dict[smile] = g
    with open('mol_tox_pyg/data/smile_graph_s1.pkl','wb') as file:
        pkl.dump(graph_dict,file)