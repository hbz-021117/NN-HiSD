import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from Functions import Potential
from Functions import Potential_grad
from NetStructure import CustomNet
from HISD_origin import hisd
from HISD_origin import hisdNes
from HISD_NN import HISDNN
from HISD_NN import HISDNes
current_dir = os.path.dirname(os.path.abspath(__file__))

def create_uniform_dataset(Region, num_points):
    x = np.linspace(Region[0, 0], Region[0, 1], num_points)
    y = np.linspace(Region[1, 0], Region[1, 1], num_points)
    X, Y = np.meshgrid(x, y)
    grid = torch.tensor(np.c_[X.ravel(), Y.ravel()], dtype=torch.float64)
    Z = Potential(grid)

    return X, Y, grid, Z


n = 100
Region = np.array([[-1.5, 0.25], [0, 1.95]])
net = CustomNet(input_size=2, layer_sizes=[128, 128, 128], output_size=1)
net.double()
model_filename = 'Parameters.pth'
model_path = os.path.join(current_dir, model_filename)
net.load_state_dict(torch.load(model_path))

X, Y, grid, true_values = create_uniform_dataset(Region, n)
predicted_values = net(grid).detach().numpy()
plt.figure(figsize=(5, 4))
plt.title('True Potential')
plt.contour(X, Y, true_values.numpy().reshape(n, n), cmap='viridis', levels=30, alpha=0.5)
plt.colorbar()

grad = lambda w: Potential_grad(w, add=False)
w0 = np.array([0.15, 1.5])
dt = 3e-4
k = 1
steps = 500
index = np.arange(0, steps, 1)
saddle_Origin, record_Origin = hisd(grad=grad, w0=w0, v0=None, dt=dt, ds=dt,
                                    max_iter=steps, k=k, sub_iter=1,
                                    momentum=0.8, step_interval=100)

saddle_Origin2, record_Origin2 = hisd(grad=grad, w0=w0, v0=None, dt=dt, ds=dt,
                                    max_iter=steps, k=k, sub_iter=1,
                                    momentum=0.0, step_interval=100)

saddle_OriginNes, record_OriginNes = hisdNes(grad=grad, w0=w0, v0=None, dt=dt, ds=dt,
                                             max_iter=steps, k=k, sub_iter=1, restart=100,
                                             momentum=0.0, step_interval=100, style=1)

record_Origin = np.array(record_Origin)
record_Origin2 = np.array(record_Origin2)
record_OriginNes = np.array(record_OriginNes)
plt.plot(record_Origin2[index, 0], record_Origin2[index, 1], 'o-', color='black', label='$\mathrm{HiSD}_\mathrm{Hb}$, $\gamma$=0', markersize=5)
plt.plot(record_Origin[index, 0], record_Origin[index, 1], 'o-', color='green', label='$\mathrm{HiSD}_\mathrm{Hb}$, $\gamma$=0.8', markersize=5)
plt.plot(record_OriginNes[index, 0], record_OriginNes[index, 1], 'o-', color='blue', label='$\mathrm{HiSD}_\mathrm{NA}$', markersize=5)
plt.legend()
print(saddle_OriginNes)
plt.savefig("MB1.jpg", dpi=300)
plt.show()

plt.figure(figsize=(5, 4))
plt.title('Learned Potential')
plt.contour(X, Y, predicted_values.reshape(n, n), cmap='viridis', levels=30, alpha=0.5)
plt.colorbar()

net = CustomNet(input_size=2, layer_sizes=[128, 128, 128], output_size=1)
net.double()
net.load_state_dict(torch.load(model_path))

saddle_NN, record_NN = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                              max_iter=steps, k=k, sub_iter=1,
                              momentum=0.8, step_interval=100)

saddle_NN2, record_NN2 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                              max_iter=steps, k=k, sub_iter=1,
                              momentum=0.0, step_interval=100)

saddle_NN_Nes, record_NN_Nes = HISDNes(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                                       max_iter=steps, k=k, sub_iter=1, restart=100,
                                       momentum=0.0, step_interval=100)

record_NN = np.array(record_NN)
record_NN2 = np.array(record_NN2)
record_NN_Nes = np.array(record_NN_Nes)
plt.plot(record_NN2[index, 0], record_NN2[index, 1], 'o-', color='black', label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$, $\gamma$=0', markersize=5)
plt.plot(record_NN[index, 0], record_NN[index, 1], 'o-', color='green', label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$, $\gamma$=0.8', markersize=5)
plt.plot(record_NN_Nes[index, 0], record_NN_Nes[index, 1], 'o-', color='blue', label='$\mathrm{NN{-}HiSD}_\mathrm{NA}$', markersize=5)
plt.legend()
print(saddle_NN_Nes)
plt.savefig("MB2.jpg", dpi=300)
plt.show()
