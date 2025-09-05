import torch
import torch.nn.functional as F

def data_loss_mse(u,u_pred):
    return F.mse_loss(u.flatten(),u_pred.flatten())