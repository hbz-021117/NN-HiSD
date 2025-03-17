import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from NetStructure import CustomNet
from HISD_NN import HISDNN
from HISD_NN import HISDNes

layer = [256, 256, 256]
# saddle_point = np.array([1, 1, 1, 1, 1, 1, 1])
Region = []
for i in range(7):
    Region.append([0.8, 1.2])
Region = np.array(Region)
partition_points = 10

w0 = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
steps = 1000
k = 3
dt = 1e-4

Saddle_error = []
dir = os.path.dirname(os.path.abspath(__file__))

net = CustomNet(input_size=7, layer_sizes=layer, output_size=1)
net.double()
model_filename = 'Parameters.pth'
model_path = os.path.join(dir, 'Parameters.pth')
net.load_state_dict(torch.load(model_path))

saddle, record = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.0, step_interval=100)
saddle0, record0 = HISDNes(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, restart=40,
                         momentum=0.0, step_interval=100)
saddle1, record1 = HISDNes(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, method='lobpcg', restart=40,
                         momentum=0.0, step_interval=100)
saddle2_1, record2_1 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.9, step_interval=100)
saddle2, record2 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.95, step_interval=100)
saddle_point = saddle0

dist = np.linalg.norm(np.array(record) - np.array(saddle_point), axis=1)
dist2_1 = np.linalg.norm(np.array(record2_1) - np.array(saddle_point), axis=1)
dist2 = np.linalg.norm(np.array(record2) - np.array(saddle_point), axis=1)
dist0 = np.linalg.norm(np.array(record0) - np.array(saddle_point), axis=1)
dist1 = np.linalg.norm(np.array(record1) - np.array(saddle_point), axis=1)

plt.figure(figsize=(10, 7))
plt.semilogy(dist, label='$\mathrm{NN{-}HiSD}$', color='brown', marker='s', markersize=6, markevery=50)
plt.semilogy(dist2_1, label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$, $\gamma$=0.9', color='gray')
plt.semilogy(dist2, label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$, $\gamma$=0.95', color='blue')
plt.semilogy(dist1, label='$\mathrm{NN{-}HiSD}_\mathrm{NA}$, LOBPCG', color='green', marker='o', markersize=6, markevery=50)
plt.semilogy(dist0, label='$\mathrm{NN{-}HiSD}_\mathrm{NA}$, SIRQIT', color='red', marker='o', markersize=6, markevery=50)

plt.legend()
plt.xlabel('Iteration')
plt.ylabel('$||x^{(n)}-x_{NN}^*||_2$')
plt.grid(True)
plt.savefig('Rosenbrock.jpg', dpi=150)
plt.show()