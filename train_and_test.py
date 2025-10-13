import torch
import numpy as np
from tqdm import tqdm

def train(model, device, train_loader,optimizer,loss_fn,args,epoch):
    print('Training on {} samples...'.format(len(train_loader.dataset)))
    model.train()
    for batch_idx, data in enumerate(train_loader):
        graph_data = data[0].to(device)
        label = data[1].to(device)
        optimizer.zero_grad()
        output= model(graph_data)
        loss = loss_fn(output, label.view(-1, 1))
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(epoch,batch_idx * args.batch_size,len(train_loader.dataset),100. * batch_idx / len(train_loader),loss.item()))

def test(model, device, loader):
    model.eval()
    total_preds = torch.Tensor()
    total_labels = torch.Tensor()
    print('Make prediction for {} samples...'.format(len(loader.dataset)))
    with torch.no_grad():
        for data in loader:
            graph_data = data[0].to(device)
            label = data[1].to(device)
            output = model(graph_data)
            total_preds = torch.cat((total_preds, output.cpu()), 0)
            total_labels = torch.cat((total_labels, label.view(-1, 1).cpu()), 0)
    return total_labels.numpy().flatten(),total_preds.numpy().flatten()



def pre_train(model, device, train_loader,optimizer,loss_fn, args,epoch):
    print('Training on {} samples...'.format(len(train_loader.dataset)))
    model.train()
    for batch_idx, data in enumerate(train_loader):
        graph_data = data[0].to(device)
        mask_feat = data[1].to(device)
        mask_node_indices = data[2]
        optimizer.zero_grad()
        output = model(graph_data, mask_node_indices)
        # loss = edge_loss
        loss = loss_fn(mask_feat, output[mask_node_indices])
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(epoch,batch_idx * args.batch_size,len(train_loader.dataset),100. * batch_idx / len(train_loader),loss.item()))


def gen_emb(model, device,train_loader):
    print('Training on {} samples...'.format(len(train_loader.dataset)))
    model.eval()
    total_data = []
    for batch_idx, data in tqdm(enumerate(train_loader),total=7836/512):
        drug_data = data[0].to(device)
        output = model.encoder(drug_data.x, drug_data.edge_index)
        batch = drug_data.batch
        counts = torch.bincount(batch)
        split_features = torch.split(output, counts.tolist())
        new_batch_data = [item.cpu().detach().numpy() for item in split_features]
        total_data += new_batch_data
    return total_data



