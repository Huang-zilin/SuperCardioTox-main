import pickle as pkl
import argparse
from dataset import myDataset, collate_mask
from torch.utils.data.dataloader import DataLoader
import torch
import pandas as pd
from model.pretrainGMAE import preTrain
from train_and_test import pre_train
from utils import sce_loss,sig_loss
from functools import partial

def main(args):
    with open('mol_tox_pyg/data/smile_graph.pkl','rb') as file:
        smile_graph = pkl.load(file)
    df = pd.read_csv('mol_tox_pyg/data/new_IC50_all.csv')
    print('dataset is loaded over.')
    train_dataset = myDataset(dataframe=df, smiles_graph=smile_graph, mask_node_ratio=0.3, remove_edge_ratio = None)
    train_loader = DataLoader(dataset = train_dataset, batch_size = args.batch_size , shuffle = True, collate_fn = collate_mask, num_workers = args.num_workers)

    device = torch.device('cuda:'+ str(args.device_id) if torch.cuda.is_available() else "cpu")
    model = preTrain()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = partial(sce_loss, alpha=3)
    # loss_fn = torch.nn.MSELoss()
    # loss_fn = partial(sig_loss)
    for epoch in range(args.epochs):
        pre_train(model, device, train_loader, optimizer,  loss_fn, args, epoch + 1)
        if epoch%10 == 0:
            torch.save(model.state_dict(), args.pkl_path + f'epoch' + f'{epoch}.pkl')


if __name__ == '__main__':
    parse = argparse.ArgumentParser()
    parse.add_argument('--output_dim', type = int, default = 0)
    parse.add_argument('--device_id', type = int, default = 0)
    parse.add_argument('--batch_size', type=int, default = 512)
    parse.add_argument('--epochs', type=int, default = 1000)
    parse.add_argument('--lr', type=float, default = 0.0005)
    parse.add_argument('--num_workers', type=int, default = 0)
    parse.add_argument('--do_Save', type=bool, default = True)
    parse.add_argument("--pkl_path", type=str, default = './link_rec_pretrain_model_pkl/')
    parse.add_argument("--do_Test", type=bool, default = True)
    parse.add_argument('--log_interval', type=int, default=5)
    args = parse.parse_args()
    main(args)