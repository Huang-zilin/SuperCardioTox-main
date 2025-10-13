import pickle as pkl
import argparse
from dataset import myDataset, collate
from torch.utils.data.dataloader import DataLoader
import torch
import pandas as pd
from model.pretrainGMAE import preTrain
from train_and_test import pre_train, gen_emb


def main(args):


    with open('mol_tox_pyg/data/smile_graph.pkl','rb') as file:
        smile_graph = pkl.load(file)
    df = pd.read_csv('mol_tox_pyg/data/new_IC50_all.csv')
    # df_test = df1[df1['Training.Test'] == 'Test']
    # df_train = df1[~df1['Name'].isin(df_test['Name'])]
    # df2 = pd.read_csv('/media/ST-18T/wangzhan/GraphDTA-master/GraphDTA-master/data/ic50/Table_S2.csv')
    # df = pd.concat([df_train, df2])

    train_dataset = myDataset(dataframe=df, smiles_graph=smile_graph)
    train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=False, collate_fn = collate, num_workers=args.num_workers)

    device = torch.device('cuda:'+ str(args.device_id) if torch.cuda.is_available() else "cpu")
    model = preTrain()
    model = model.to(device)
    path = f'mol_tox_pyg/link_rec_pretrain_model_pkl/epoch460.pkl'
    model.load_state_dict(torch.load(path))
    total_data = gen_emb(model, device, train_loader)
    emb_graph_dict = {}
    for index, smile in enumerate(list(df['SMILES'])):
        graph = smile_graph[smile]
        emb_graph_dict[smile] = (torch.Tensor(total_data[index]), graph[1], graph[2])
    with open('mol_tox_pyg/link_rec_pretrain_model_pkl/pretrain_emb_460.pkl','wb') as file:
        pkl.dump(emb_graph_dict, file)



if __name__ == '__main__':
    parse = argparse.ArgumentParser()
    parse.add_argument('--output_dim', type = int, default = 0)
    parse.add_argument('--device_id', type = int, default = 1)
    parse.add_argument('--batch_size', type=int, default = 512)
    parse.add_argument('--num_workers', type=int, default = 0)
    parse.add_argument('--log_interval', type=int, default=5)
    args = parse.parse_args()
    main(args)