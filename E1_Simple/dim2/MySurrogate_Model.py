import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from functions import Potential
from functions import Potential_grad
from NetStructure import CustomNet
from HISD_origin import hisd
from HISD_origin import hisdNes
from HISD_NN import HISDNN
from HISD_NN import HISDNes
current_dir = os.path.dirname(os.path.abspath(__file__))

def create_uniform_dataset(Region, num_points, alpha):
    x = np.linspace(Region[0, 0], Region[0, 1], num_points)
    y = np.linspace(Region[1, 0], Region[1, 1], num_points)
    X, Y = np.meshgrid(x, y)
    alpha = np.repeat(alpha, num_points ** 2)
    grid = np.c_[X.ravel(), Y.ravel(), alpha.ravel()]
    Z = torch.ones(num_points ** 2, dtype=torch.float64)
    for i in range(num_points ** 2):
        Z[i] = Potential(grid[i, :])
    grid = torch.tensor(grid, dtype=torch.float64)

    return X, Y, grid, Z


n = 100
Region = np.array([[-1, 7], [-1, 7]])
net = CustomNet(input_size=3, layer_sizes=[128, 128, 128], output_size=1)
net.double()
model_filename = 'Parameters.pth'
net.load_state_dict(torch.load(os.path.join(current_dir, model_filename)))

alpha = 5
X, Y, grid, true_values = create_uniform_dataset(Region, n, alpha=alpha)
predicted_values = net(grid).detach().numpy()

plt.figure(figsize=(5, 3))
plt.title('True Potential')
plt.contour(X, Y, true_values.numpy().reshape(n, n), cmap='viridis', levels=30)
plt.colorbar()

grad = lambda w: Potential_grad(w, alpha=alpha)
w0 = np.array([0.7, 0.7])
dt = 5e-2
k = 1
steps = 1000
index = np.arange(0, steps, 10)
saddle_Origin, record_Origin = hisd(grad=grad, w0=w0, v0=None, dt=dt, ds=dt,
                                    max_iter=steps, k=k, sub_iter=1,
                                    momentum=0.8, step_interval=100)

saddle_OriginNes, record_OriginNes = hisdNes(grad=grad, w0=w0, v0=None, dt=dt, ds=dt,
                                             max_iter=steps, k=k, sub_iter=1, restart=20,
                                             momentum=0.0, step_interval=100, style=1)

record_Origin = np.array(record_Origin)
record_OriginNes = np.array(record_OriginNes)
plt.plot(record_Origin[index, 0], record_Origin[index, 1], 'o-', color='green', markersize=3, label='$\mathrm{HiSD}_\mathrm{Hb}$')
plt.plot(record_OriginNes[index, 0], record_OriginNes[index, 1], '*-', markersize=5, color='blue', label='$\mathrm{HiSD}_\mathrm{NA}$')
plt.plot(w0[0], w0[1], 'o', color='brown', markersize=10, label='Initial point')
plt.plot(saddle_OriginNes[0], saddle_OriginNes[1], '*', color='red', markersize=10, label='Saddle point')
plt.legend()
print(saddle_OriginNes)
plt.savefig("Simple1.jpg", dpi=150)
plt.show()

plt.figure(figsize=(5, 3))
plt.title('Learned Potential')
plt.contour(X, Y, predicted_values.reshape(n, n), cmap='viridis', levels=30)

net = CustomNet(input_size=3, layer_sizes=[128, 128, 128], output_size=1)
net.double()
model_filename = 'Parameters.pth'
net.load_state_dict(torch.load(os.path.join(current_dir, model_filename)))

alpha0 = torch.tensor(alpha, dtype=torch.float64)
alpha0 = alpha0.unsqueeze(-1)
model1 = lambda w: net(torch.cat((w, alpha0)))
saddle_NN, record_NN = HISDNN(model=model1, w0=w0, v0=None, dt=dt, ds=dt,
                              max_iter=steps, k=k, sub_iter=1,
                              momentum=0.8, step_interval=100)

saddle_NN_Nes, record_NN_Nes = HISDNes(model=model1, w0=w0, v0=None, dt=dt, ds=dt,
                                 max_iter=steps, k=k, sub_iter=1, restart=20, 
                                 momentum=0.0, step_interval=100)

record_NN = np.array(record_NN)
record_NN_Nes = np.array(record_NN_Nes)
plt.plot(record_NN[index, 0], record_NN[index, 1], 'o-', markersize=3, color='green', label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$')
plt.plot(record_NN_Nes[index, 0], record_NN_Nes[index, 1], '*-', markersize=5, color='blue', label='$\mathrm{NN{-}HiSD}_\mathrm{NA}$')
plt.plot(w0[0], w0[1], 'o', color='brown', markersize=10, label='Initial point')
plt.plot(saddle_NN_Nes[0], saddle_NN_Nes[1], '*', color='red', markersize=10, label='Saddle point')
plt.legend()
plt.colorbar()
print(saddle_NN_Nes)

plt.savefig("Simple2.jpg", dpi=150)
plt.show()