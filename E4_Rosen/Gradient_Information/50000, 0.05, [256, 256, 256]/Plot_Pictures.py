import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from All_results.Example4_MB_addition.NetStructure import CustomNet
from All_results.HISD_NN import HISDNN
from All_results.HISD_NN import HISDNes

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
                         max_iter=steps, k=k, sub_iter=1, restart=30,
                         momentum=0.0, step_interval=100)
saddle1, record1 = HISDNes(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, method='lobpcg', restart=30,
                         momentum=0.0, step_interval=100)
saddle2, record2 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1,
                         momentum=0.95, step_interval=100)
saddle3, record3 = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, bb_step_size=True,
                         momentum=0.0, step_interval=100)
saddle_point = saddle1

dist = np.linalg.norm(np.array(record) - np.array(saddle_point), axis=1)
dist2 = np.linalg.norm(np.array(record2) - np.array(saddle_point), axis=1)
dist0 = np.linalg.norm(np.array(record0) - np.array(saddle_point), axis=1)
dist1 = np.linalg.norm(np.array(record1) - np.array(saddle_point), axis=1)
dist3 = np.linalg.norm(np.array(record3) - np.array(saddle_point), axis=1)

plt.semilogy(dist, label='Origin', color='brown')
plt.semilogy(dist2, label=f'$\gamma$=0.95', color='pink')
plt.semilogy(dist0, label='Nes, sirqit', color='blue')
plt.semilogy(dist1, label='Nes, lobpcg', color='red')
plt.semilogy(dist3, label='BBStep', color='black')
plt.legend()
plt.xlabel('Iteration')
plt.ylabel('$||x^{(n)}-x^*||_2$')
plt.savefig('Methods.png')
plt.show()