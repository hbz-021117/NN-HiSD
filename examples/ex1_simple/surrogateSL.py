import numpy as np
import torch
import os
import sys

sys.path.append(".../..")
import core
from utils.networks import DNN

w0 = np.array([6.61, 3.26, 5.92])

k = 0
steps = 5000
dt = 1e-4
alpha = 6

net = DNN(input_size=4, layer_sizes=[128, 128, 128], output_size=1)
net.double()

dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(dir, 'parameters/parametric3d.pth')
net.load_state_dict(torch.load(model_path))

alpha0 = torch.tensor(alpha, dtype=torch.float64)
alpha0 = alpha0.unsqueeze(-1)
model1 = lambda w: net(torch.cat((w, alpha0)))
for i in range(20):
    addition = np.random.normal(0, 0.05, 3)
    w = w0 + addition
    w_saddle, _ = core.hisdnn(model=model1, w0=w, v0=None, method='sirqit',
                         dt=dt, ds=dt, max_iter=steps, k=k,
                         report=True, initial_hessian='full_hessian',
                         sub_iter=1, momentum=0.0, step_interval=10000)
    if (-1 < w_saddle[0] < 7) & (-1 < w_saddle[1] < 7) & (-1 < w_saddle[2] < 7):
        print(f"[{w_saddle[0]:.2f}, {w_saddle[1]:.2f}, {w_saddle[2]:.2f}]")
