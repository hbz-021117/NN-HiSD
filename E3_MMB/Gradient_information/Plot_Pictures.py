import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from Functions import Potential
from CreateData import create_uniform_dataset
from NetStructure import CustomNet
from HISD_NN import HISDNN

layer = [128, 128, 128]
saddle_point = [0.06601893, 0.18404094]
Region = np.array([[saddle_point[0] - 0.1, saddle_point[0] + 0.1],
                   [saddle_point[1] - 0.1, saddle_point[1] + 0.1]])
partition_points = 200

w0 = np.array([0.053, 0.4])
steps = 1000
k = 1
dt = 1e-4

X, Y, grid, true_values = create_uniform_dataset(Potential, Region, partition_points)
gradient_set = [0, 0.05, 0.1, 0.15]
num_set = [100, 200, 300, 500, 1000, 2000, 5000, 10000]
for j in range(len(gradient_set)):
    Mean_error = []
    ratio = gradient_set[j]
    for i in range(len(num_set)):
        dir = os.path.dirname(os.path.abspath(__file__))
        num_points = num_set[i]
        if gradient_set[j] == 0:
            current_dir = os.path.join(dir, f'{num_points}, {layer}/')
        else:
            current_dir = os.path.join(dir, f'{num_points}, {ratio}, {layer}/')

        net = CustomNet(input_size=2, layer_sizes=layer, output_size=1)
        net.double()
        model_filename = 'Parameters.pth'
        model_path = os.path.join(current_dir, 'Parameters.pth')
        net.load_state_dict(torch.load(model_path))

        predicted_values = net(grid)
        error = true_values - predicted_values
        error = np.abs(error.detach().numpy())
        mean = error.sum() / (partition_points ** 2)
        Mean_error.append(mean)

    plt.semilogy(num_set, Mean_error, label=f'ratio={ratio}')
    plt.xlabel('num_points')
    plt.ylabel('Mean_error')

plt.legend()
plt.savefig('Mean_error.png')
plt.show()
plt.figure()

for j in range(len(gradient_set)):
    Saddle_error = []
    ratio = gradient_set[j]
    for i in range(len(num_set)):
        dir = os.path.dirname(os.path.abspath(__file__))
        num_points = num_set[i]
        if gradient_set[j] == 0:
            current_dir = os.path.join(dir, f'{num_points}, {layer}/')
        else:
            current_dir = os.path.join(dir, f'{num_points}, {ratio}, {layer}/')

        net = CustomNet(input_size=2, layer_sizes=layer, output_size=1)
        net.double()
        model_filename = 'Parameters.pth'
        model_path = os.path.join(current_dir, 'Parameters.pth')
        net.load_state_dict(torch.load(model_path))

        saddle, record = HISDNN(model=net, w0=w0, v0=None, dt=dt, ds=dt,
                                 max_iter=steps, k=k, sub_iter=1,
                                 momentum=0.9, step_interval=100)
        print(saddle)
        Saddle_error.append(np.linalg.norm(saddle - saddle_point))

    plt.semilogy(num_set, Saddle_error, label=f'ratio={ratio}')
    plt.xlabel('num points')
    plt.ylabel('Saddle Point error')

plt.legend()
plt.savefig('Saddle Point error.png')
plt.show()