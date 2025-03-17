import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from NetStructure import CustomNet
from Functions import Potential
from CreateData import create_uniform_dataset
from TrainSurrogateGrad import TrainSurrogateGrad

Gradient_set = [0.10, 0.15]
num_set = [100, 200, 300, 500, 1000, 2000, 5000, 10000]
batch_size = [10, 20, 30, 50, 100, 100, 200, 200]
Mean_error = []
for j in range(len(Gradient_set)):
    for i in range(len(num_set)):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        dimension = 2
        Region = np.array([[-2.8, 0.89], [0.0, 2.2]])
        lr = 1e-3
        num_points = num_set[i]
        layer = [128, 128, 128]
        epoch = 30000
        ratio = Gradient_set[j]
        current_dir = os.path.join(current_dir, f'{num_points}, {ratio}, {layer}/')
        if not os.path.exists(current_dir):
            os.makedirs(current_dir)
        TrainingLoss = TrainSurrogateGrad(dir=current_dir, Region=Region, num_points=num_points, layer=layer,
                                          ratio=ratio, learning_rate=lr, epochs=epoch, batch_size=batch_size[i])

        net = CustomNet(input_size=dimension, layer_sizes=layer, output_size=1)
        net.double()
        model_filename = 'Parameters.pth'
        model_path = os.path.join(current_dir, 'Parameters.pth')
        net.load_state_dict(torch.load(model_path))

        # Plot Surrogate Model
        partition_points = 1000
        X, Y, grid, true_values = create_uniform_dataset(Potential, Region, partition_points)
        predicted_values = net(grid)
        plt.figure(figsize=(5, 5))
        plt.title('Learned Potential')
        plt.contourf(X, Y, predicted_values.detach().numpy().reshape(partition_points, partition_points), cmap='viridis')
        plt.colorbar()
        plt.savefig(os.path.join(current_dir, f'{num_points}, {layer}.png'))

        plt.figure()
        Iteration = range(0, epoch, 10)
        plt.semilogy(Iteration, TrainingLoss)
        plt.xlabel('Iteration')
        plt.ylabel('TrainingLoss')
        plt.title(f'n={num_points}')
        plt.savefig(os.path.join(current_dir, f'n={num_points}, ratio={ratio}.png'))