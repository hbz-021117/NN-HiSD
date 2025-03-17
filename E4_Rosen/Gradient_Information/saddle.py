import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from NetStructure import CustomNet
from HISD_NN import HISDNN
from HISD_NN import HISDNes    

layer = [256, 256, 256]
Region = []
for i in range(7):
    Region.append([0.8, 1.2])
Region = np.array(Region)
partition_points = 10

w0 = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
steps = 1000
k = 3
dt = 1e-4
num_point = 10000
ratio = 0.05

Saddle_error = []
dir = os.path.dirname(os.path.abspath(__file__))
dir = os.path.join(dir, f"{num_point}, {ratio}, {layer}")

net = CustomNet(input_size=7, layer_sizes=layer, output_size=1)
net.double()
model_filename = 'Parameters.pth'
model_path = os.path.join(dir, 'Parameters.pth')
net.load_state_dict(torch.load(model_path))

saddle, record = HISDNes(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, restart=40,
                         momentum=0.0, step_interval=100)
print(saddle)