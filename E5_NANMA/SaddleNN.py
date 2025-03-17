import numpy as np
import torch
import os
from HISD_NN import HISDNes
from HISD_NN import HISDNN
from NetStructure import CustomNet

w0 = np.array([0, 0])

k = 2
steps = 500
dt = 1e-3

net = CustomNet(input_size=2, layer_sizes=[128, 128, 128, 128, 128], output_size=1)
net.double()
dir = os.path.dirname(os.path.abspath(__file__))
model_filename = os.path.join(dir, 'Parameters.pth')
net.load_state_dict(torch.load(model_filename))

for i in range(10):
    addition = np.random.normal(0, 10, 2)
    w = (w0 + addition) / 180
    w_saddle, _ = HISDNN(model=net, w0=w, v0=None, method='sirqit',
                         dt=dt, ds=dt, max_iter=steps, k=k,
                         report=True, initial_hessian='full_hessian',
                         sub_iter=1, momentum=0.6, step_interval=100)
    w_saddle = w_saddle * 180
    if (-180 < w_saddle[0] < 180) & (-180 < w_saddle[1] < 180):
        print(f"[{w_saddle[0]:.1f}, {w_saddle[1]:.1f}]")
