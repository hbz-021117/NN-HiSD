import os
import torch
import numpy as np
from HISD_NN import HISDNN
from NetStructure import CustomNet

current_dir = os.path.dirname(os.path.abspath(__file__))
saddle_point = [-0.82200156, 0.6243128]
layer = [128, 128, 128]
num_point = 5000
ratio = 0.0
steps = 500
k = 1
dt = 1e-4
w0 = np.array([-0.85, 0.65])
All_errors = []

for seed in range(40, 50):
    net = CustomNet(input_size=2, layer_sizes=layer, output_size=1)
    net.double()
    dir = os.path.join(current_dir, f'{num_point}')
    model_path = os.path.join(dir, f'{num_point}, {ratio}, {seed}, Parameters.pth')
    net.load_state_dict(torch.load(model_path))

    saddle, record = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                            max_iter=steps, k=k, sub_iter=1,
                            momentum=0.0, step_interval=100)
    print(saddle)
    print(np.linalg.norm(saddle - saddle_point))
    output_path = os.path.join(dir, f'error.txt')
    with open(output_path, 'a') as f:
        f.write(f"{np.linalg.norm(saddle - saddle_point)}\n")