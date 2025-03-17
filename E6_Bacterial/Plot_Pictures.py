import torch
import numpy as np
import matplotlib.pyplot as plt
from Netstructure import DNN

def make_grid(Region, lines):
    x = np.linspace(Region[0, 0], Region[0, 1], lines)
    y = np.linspace(Region[1, 0], Region[1, 1], lines)
    grid = np.meshgrid(x, y)
    grid = np.array(grid)
    grid = torch.tensor(grid, dtype=torch.float64)

    return x, y, grid

Region = np.array([[-250, 250], [-250, 200]])
[in_dim, out_dim] = [2, 1]
layer = [128, 128, 128]
x, y, grid = make_grid(Region, 50)
model = DNN(in_dim, layer, out_dim)
model.load_state_dict(torch.load('Parameters.pth'))
model.double()
values = model((grid.view(2, -1).t() - model.mean)/model.std).detach().numpy().reshape(50, 50)
plt.contourf(x, y, values, levels=20, cmap='Spectral_r')
plt.colorbar()
plt.savefig('Picture.png')
plt.show()