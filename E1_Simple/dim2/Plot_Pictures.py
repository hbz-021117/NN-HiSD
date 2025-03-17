import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from NetStructure import CustomNet
from HISD_NN import HISDNN
from HISD_NN import HISDNes

layer = [128, 128, 128]

alpha = 5
w0 = np.array([0.7, 0.7])
dt = 5e-2
k = 1
steps = 1000
plt.figure(figsize=(6, 4))
plt.title('Dimer method')
dir = os.path.dirname(os.path.abspath(__file__))
model = CustomNet(input_size=3, layer_sizes=[128, 128, 128], output_size=1)
model.double()
model_filename = 'Parameters.pth'
model_path = os.path.join(dir, 'Parameters.pth')
model.load_state_dict(torch.load(model_path))

alpha0 = torch.tensor(alpha, dtype=torch.float64)
alpha0 = alpha0.unsqueeze(-1)
net = lambda w: model(torch.cat((w, alpha0)))

saddle, record = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.0, step_interval=100, ADAD=False)
saddle0, record0 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.7, step_interval=100, ADAD=False)
saddle1, record1 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.8, step_interval=100, ADAD=False)
saddle2, record2 = HISDNes(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, restart=20,
                         momentum=0.0, step_interval=100, ADAD=False)
saddle_point = saddle2
print(saddle_point)

dist = np.linalg.norm(np.array(record) - np.array(saddle_point), axis=1)
dist0 = np.linalg.norm(np.array(record0) - np.array(saddle_point), axis=1)
dist1 = np.linalg.norm(np.array(record1) - np.array(saddle_point), axis=1)
dist2 = np.linalg.norm(np.array(record2) - np.array(saddle_point), axis=1)

plt.semilogy(dist, label='$\mathrm{NN{-}HiSD}$', color='brown', marker='s', markevery=40)
plt.semilogy(dist0, label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$, $\gamma$=0.7', color='red')
plt.semilogy(dist1, label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$, $\gamma$=0.8', color='grey')
plt.semilogy(dist2, label='$\mathrm{NN{-}HiSD}_\mathrm{NA}$', color='blue', marker='o', markevery=20)
plt.legend()
plt.xlabel('Iteration')
plt.ylabel('$||x^{(n)}-x_{NN}^*||_2$')
plt.grid(True)
plt.savefig('Dimer.jpg', dpi=150)
plt.show()


plt.figure(figsize=(6, 4))
plt.title('ADAD')
dir = os.path.dirname(os.path.abspath(__file__))
model = CustomNet(input_size=3, layer_sizes=[128, 128, 128], output_size=1)
model.double()
model_filename = 'Parameters.pth'
model_path = os.path.join(dir, 'Parameters.pth')
model.load_state_dict(torch.load(model_path))

alpha0 = torch.tensor(alpha, dtype=torch.float64)
alpha0 = alpha0.unsqueeze(-1)
net = lambda w: model(torch.cat((w, alpha0)))

saddle, record = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.0, step_interval=100)
saddle0, record0 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.7, step_interval=100)
saddle1, record1 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.8, step_interval=100)
saddle2, record2 = HISDNes(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, restart=20,
                         momentum=0.0, step_interval=100)
saddle_point = saddle2
print(saddle_point)

dist = np.linalg.norm(np.array(record) - np.array(saddle_point), axis=1)
dist0 = np.linalg.norm(np.array(record0) - np.array(saddle_point), axis=1)
dist1 = np.linalg.norm(np.array(record1) - np.array(saddle_point), axis=1)
dist2 = np.linalg.norm(np.array(record2) - np.array(saddle_point), axis=1)

plt.semilogy(dist, label='$\mathrm{NN{-}HiSD}$', color='brown', marker='s', markevery=40)
plt.semilogy(dist0, label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$, $\gamma$=0.7', color='red')
plt.semilogy(dist1, label='$\mathrm{NN{-}HiSD}_\mathrm{Hb}$, $\gamma$=0.8', color='gray')
plt.semilogy(dist2, label='$\mathrm{NN{-}HiSD}_\mathrm{NA}$', color='blue', marker='o', markevery=20)
plt.legend()
plt.xlabel('Iteration')
plt.ylabel('$||x^{(n)}-x_{NN}^*||_2$')
plt.grid(True)
plt.savefig('ADAD.jpg', dpi=150)
plt.show()