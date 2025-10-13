import numpy as np
import torch.nn.functional as F
import torch
def mse(y,f):
    mse = ((y - f)**2).mean(axis=0)
    return mse

def rmse(y,f):
   return (np.sqrt((y - f)**2)).mean(axis=0)

def sce_loss(x, y, alpha=3):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)

    loss = loss.mean()
    return loss


def sig_loss(x, y):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)

    loss = (x * y).sum(1)
    loss = torch.sigmoid(-loss)
    loss = loss.mean()
    return loss