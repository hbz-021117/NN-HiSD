import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from NetStructure import CustomNet
from HISD_NN import HISDNN
from HISD_NN import HISDNes

layer = [128, 128, 128]

w0 = np.array([0.15, 1.5])
steps = 500
k = 1
dt = 3e-4

Saddle_error = []
dir = os.path.dirname(os.path.abspath(__file__))

net = CustomNet(input_size=2, layer_sizes=layer, output_size=1)
net.double()
model_filename = 'Parameters.pth'
model_path = os.path.join(dir, 'Parameters.pth')
net.load_state_dict(torch.load(model_path))

saddle, record = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.0, step_interval=100)
saddle0, record0 = HISDNes(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, restart=5,
                         momentum=0.0, step_interval=100)
saddle1, record1 = HISDNes(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, method='lobpcg', restart=5,
                         momentum=0.0, step_interval=100)
saddle2, record2 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.8, step_interval=100)
saddle4, record4 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.6, step_interval=100)
saddle_point = saddle0

dist = np.linalg.norm(np.array(record) - np.array(saddle_point), axis=1)
dist2 = np.linalg.norm(np.array(record2) - np.array(saddle_point), axis=1)
dist0 = np.linalg.norm(np.array(record0) - np.array(saddle_point), axis=1)
dist1 = np.linalg.norm(np.array(record1) - np.array(saddle_point), axis=1)
dist4 = np.linalg.norm(np.array(record4) - np.array(saddle_point), axis=1)

plt.semilogy(dist, label='$\mathrm{NN{-}HiSD}$', color='brown', marker='s', markersize=6, markevery=20)
plt.semilogy(dist4, label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$, $\gamma$=0.6', color='gray')
plt.semilogy(dist2, label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$, $\gamma$=0.8', color='blue')
plt.semilogy(dist1, label='$\mathrm{NN{-}HiSD}_\mathrm{NA}$, LOBPCG', color='green', marker='o', markersize=6, markevery=20)
plt.semilogy(dist0, label='$\mathrm{NN{-}HiSD}_\mathrm{NA}$, SIRQIT', color='red', marker='o', markersize=6, markevery=20)
plt.legend()
plt.title('MB')
plt.xlabel('Iteration')
plt.ylabel('$||x^{(n)}-x_{NN}^*||_2$')
plt.grid(True)
plt.savefig('MB.jpg', dpi=300)
plt.show()