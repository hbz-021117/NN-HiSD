import numpy as np
import torch
import os
import time
import utils, core

dt = 5e-4
w0 = np.array([69, -105])
k = 2

Region = np.array([[-150, 150], [-200, 150]])
[in_dim, out_dim] = [2, 1]
layer = [128, 128, 128]
model = utils.networks.DNN(input_size=in_dim, layer_sizes=layer, output_size=out_dim)
model_filename = 'bacterial.pth'
dir = os.path.dirname(os.path.abspath(__file__))
model.load_state_dict(torch.load(os.path.join(dir, model_filename)))
model.double()

for i in range(10):
    addition = np.random.normal(0, 1, 2)
    w = (w0 + addition - model.mean.numpy())/model.std.numpy()
    start_time = time.time()
    w_saddle, _ = HISDNN(model=model, w0=w, v0=None, method='sirqit',
                         dt=dt, ds=dt, max_iter=5000, k=k,
                         report=True, initial_hessian='full_hessian',
                         sub_iter=1, momentum=0.5, step_interval=500)
    end_time = time.time()
    print(f"运行时间: {end_time - start_time:.4f} 秒")
    
    w_saddle = w_saddle * model.std.numpy() + model.mean.numpy()
    print(f"[{w_saddle[0]:.0f}, {w_saddle[1]:.0f}]")