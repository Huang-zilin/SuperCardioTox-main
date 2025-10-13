import pickle as pkl
import argparse
from dataset import myDataset, collate
from torch.utils.data.dataloader import DataLoader
import torch
import pandas as pd
from model.finetuneGNN import finetuneGNN
from train_and_test import train, test
from lifelines.utils import concordance_index
from sklearn.metrics import mean_squared_error as mse
from tqdm import tqdm

def main(args):
    with open('mol_tox_pyg/link_rec_pretrain_model_pkl/pretrain_emb_450.pkl','rb') as file: ###770的时候是0.513#  760 ：0.525；780：516
        pretrain_emb = pkl.load(file)

    # df1 = pd.read_csv('/media/ST-18T/wangzhan/mol_tox_pyg/train_1.csv')
    # df2 = pd.read_csv('/media/ST-18T/wangzhan/mol_tox_pyg/train_2.csv')
    # df3 = pd.read_csv('/media/ST-18T/wangzhan/mol_tox_pyg/train_3.csv')
    # df4 = pd.read_csv('/media/ST-18T/wangzhan/mol_tox_pyg/train_4.csv')
    # df5 = pd.read_csv('/media/ST-18T/wangzhan/mol_tox_pyg/train_5.csv')
    # df = pd.read_csv('/media/ST-18T/wangzhan/mol_tox_pyg/data/new_IC50_all.csv')
    # df_1 = pd.read_csv('/media/ST-18T/wangzhan/GraphDTA-master/GraphDTA-master/data/ic50/Table_S1.csv')
    # df_valid = pd.read_csv('/media/ST-18T/wangzhan/GraphDTA-master/GraphDTA-master/data/ic50/Table_S2.csv')

    df = pd.read_csv('/media/ST-18T/wangzhan/mol_tox_pyg/data/IC50_all.csv')
    df_valid = pd.read_csv('/media/ST-18T/wangzhan/GraphDTA-master/GraphDTA-master/data/ic50/Table_S2.csv')
    # df1 = df[df['Training.Test']=='Training']

    df = pd.concat([df,df[df['Training.Test']=='Test']])
    df_test = df[df['Training.Test']=='Test']
    df_train = df[~df['Name'].isin(df_test['Name']) ]
    train_data = df_train
    valid_data = df_valid

    train_dataset = myDataset(dataframe = train_data, smiles_graph = pretrain_emb)
    train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate,num_workers=args.num_workers)
    # test_dataset = myDataset(dataframe = df_test, smiles_graph = pretrain_emb)

    valid_dataset = myDataset(dataframe = valid_data, smiles_graph = pretrain_emb)
    # test_loader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=args.num_workers)

    valid_loader = DataLoader(dataset=valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=args.num_workers)
    device = torch.device('cuda:'+ str(args.device_id) if torch.cuda.is_available() else "cpu")
    model = finetuneGNN(input_dim=78)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()

    best_rmse = 1000
    best_mse = 1000
    best_ci = 0
    best_epoch = -1
    for epoch in range(args.epochs):
        train(model, device, train_loader, optimizer,  loss_fn, args, epoch + 1)
        G, P = test(model, device, valid_loader,)
        # ret = [mse(G, P), concordance_index(G, P)]
        ret = [mse(G,P, squared=False), mse(G, P),  concordance_index(G, P)]
        if ret[0] < best_rmse:
            # torch.save(model.state_dict(), model_file_name)
            # with open(result_file_name, 'w') as f:
            #     f.write(','.join(map(str, ret)))
            best_epoch = epoch + 1
            best_rmse = ret[0]
            best_mse = ret[1]
            best_ci = ret[2]
            print('rmse improved at epoch ', best_epoch, '; best_rmse,best_mse,best_ci:', best_rmse,best_mse, best_ci)
        else:
            print(ret[0], 'No improvement since epoch ', best_epoch, '; best_rmse,best_mse, best_ci:', best_rmse, best_mse, best_ci)


if __name__ == '__main__':
    parse = argparse.ArgumentParser()
    parse.add_argument('--output_dim', type = int, default = 1)
    parse.add_argument('--device_id', type = int, default = 0)
    parse.add_argument('--batch_size', type=int, default = 512)
    parse.add_argument('--epochs', type=int, default = 2000)
    parse.add_argument('--lr', type=float, default = 0.001)
    parse.add_argument('--num_workers', type=int, default = 0)
    parse.add_argument('--do_Save', type=bool, default = True)
    parse.add_argument("--rst_path", type=str, default = './model_pkl/')
    parse.add_argument("--do_Test", type=bool, default = True)
    parse.add_argument('--log_interval', type=int, default=5)
    args = parse.parse_args()
    main(args)