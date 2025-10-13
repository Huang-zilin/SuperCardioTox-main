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
    with open('mol_tox_pyg/data/smile_graph.pkl','rb') as file:
        smiles_graph = pkl.load(file)
    df = pd.read_csv('mol_tox_pyg/data/new_IC50_all.csv')
    df_test = df[df['Training.Test']=='Test']
    df_train = df[~df['Name'].isin(df_test['Name']) ]
    df_valid = pd.read_csv('GraphDTA/data/ic50/Table_S2.csv')

    train_dataset = myDataset(dataframe = df_train, smiles_graph = smiles_graph)
    train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate,num_workers=args.num_workers)
    test_dataset = myDataset(dataframe = df_test, smiles_graph = smiles_graph)
    test_loader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=args.num_workers)
    valid_dataset = myDataset(dataframe = df_valid, smiles_graph = smiles_graph)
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
        G, P = test(model, device, test_loader,)
        G1,P1 = test(model, device, valid_loader,)
        # ret = [mse(G, P), concordance_index(G, P)]
        ret = [mse(G,P, squared=False), mse(G, P),  concordance_index(G, P)]
        ret1 = [mse(G1,P1, squared=False), mse(G1, P1),  concordance_index(G1, P1)]
        if ret[0] < best_rmse:
            # torch.save(model.state_dict(), model_file_name)
            # with open(result_file_name, 'w') as f:
            #     f.write(','.join(map(str, ret)))
            best_epoch = epoch + 1
            best_rmse = ret[0]
            best_mse = ret[1]
            best_ci = ret[2]
            best_rmse_valid = ret1[0]
            best_mse_valid = ret1[1]
            best_ci_valid = ret1[2]
            print('rmse improved at epoch ', best_epoch, '; best_rmse,best_mse,best_ci:', best_rmse,best_mse, best_ci)
            print('rmse for valid improved at epoch ', best_epoch, '; best_rmse,best_mse,best_ci:', best_rmse_valid,best_mse_valid, best_ci_valid)
        else:
            print(ret[0], 'No improvement since epoch ', best_epoch, '; best_rmse,best_mse, best_ci:', best_rmse, best_mse, best_ci)
            print(ret[0], 'No improvement since epoch ', best_epoch, '; best_rmse,best_mse,best_ci:', best_rmse_valid,
                  best_mse_valid, best_ci_valid)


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