import torch
import numpy as np
import torch.nn as nn


class DNN(nn.Module):
    def __init__(self, in_dim, layer, out_dim):
        super(DNN, self).__init__()
        self.layer = layer
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.mean = torch.tensor([-6.579694, 0.6807031], dtype=torch.float64)
        self.std = torch.tensor([77.77191, 90.70427], dtype=torch.float64)
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(in_dim, layer[0]))
        for i in range(1, len(layer)):
            self.layers.append(nn.Linear(layer[i-1], layer[i]))
        self.layers.append(nn.Linear(layer[-1], out_dim))
        self.activation = nn.Tanh()
              
    def forward(self, x):
        for i in range(len(self.layers)-1):
            x = self.activation(self.layers[i](x))
        x = self.layers[-1](x)
        return x