import numpy as np
import torch
import os
from HISD_NN import HISDNN
from Netstructure import DNN

k = 1
dt = 1e-3
w0 = np.array([-71, -49])

Region = np.array([[-150, 150], [-200, 150]])
[in_dim, out_dim] = [2, 1]
layer = [128, 128, 128]
model = DNN(in_dim, layer, out_dim)
model_filename = 'parameters.pth'
dir = os.path.dirname(os.path.abspath(__file__))
model.load_state_dict(torch.load(os.path.join(dir, model_filename)))
model.double()

for i in range(20):
    addition = np.random.normal(0, 10, 2)
    w = (w0 + addition - model.mean.numpy())/model.std.numpy()
    w_saddle, _ = HISDNN(model=model, w0=w, v0=None, method='sirqit',
                         dt=dt, ds=dt, max_iter=2000, k=k,
                         report=True, initial_hessian='full_hessian',
                         sub_iter=1, momentum=0.8, step_interval=500)
    w_saddle = w_saddle * model.std.numpy() + model.mean.numpy()
    print(f"[{w_saddle[0]:.0f}, {w_saddle[1]:.0f}]")