import numpy as np
from scipy.integrate import odeint, solve_ivp
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pickle


def data_loss_mse(model):
    u_pred = model.net_u(model.t)
    return F.mse_loss(model.u.flatten(),u_pred.flatten())

def mse(x,y):
    return np.mean((x - y)**2)
