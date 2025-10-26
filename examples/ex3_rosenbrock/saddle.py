import os
import torch
import time
import numpy as np
import matplotlib.pyplot as plt
import sys, core

sys.path.append(".../..")
import utils
from functions import Potential

def Potential_grad(w=np.array([1,1,1,1,1])):
    w = np.array(w)
    n = len(w)
    output = np.zeros(n)
    output[0] = -400 * w[0] * (w[1] - w[0] ** 2) - 2 * (1 - w[0])
    for i in range(1, n - 1, 1):
        output[i] = 200 * (w[i] - w[i - 1] ** 2) - 400 * w[i] * (w[i + 1] - w[i] ** 2) - 2 * (1 - w[i])
    output[n - 1] = 200 * (w[n - 1] - w[n - 2] ** 2)
    s = np.ones(n)
    s[0:5] = -50000
    addition = 2 * s * np.arctan(w - 1) * 1 / (1 + (w - 1) ** 2)
    output = output + addition
    return output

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

net = utils.CustomNet(input_size=7, layer_sizes=layer, output_size=1)
net.double()
model_filename = 'Parameters.pth'
model_path = os.path.join(dir, 'Parameters.pth')
net.load_state_dict(torch.load(model_path))


start_time = time.time()

saddle, record = HISDNes(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, restart=40,
                         momentum=0.0, step_interval=100)
end_time = time.time() 
print(f"Running Time: {end_time - start_time:.4f} s")

print(saddle)

start_time = time.time()

w0 = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
saddle, record = HISD_origin.hisd(grad=Potential_grad, w0=w0, v0=None, dt=dt, ds=dt,
                         max_iter=steps, k=k, sub_iter=1, restart=40,
                         momentum=0.0, step_interval=100)
end_time = time.time() 
print(f"Running Time: {end_time - start_time:.4f} 秒")

print(saddle)