import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from NetStructure import CustomNet
from Functions import Potential
from CreateData import create_uniform_dataset
from TrainSurrogateNoise import TrainSurrogateNoise

num_set = [300, 500, 1000, 2000, 5000, 8000, 10000]
Mean_error = []
for i in range(len(num_set)):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dimension = 2
    Region = np.array([[-2.8, 0.89], [0.0, 2.2]])
    lr = 1e-3
    num_points = num_set[i]
    layer = [128, 128, 128]
    epoch = 30000
    current_dir = os.path.join(current_dir, f'{num_points}, {layer}/')
    if not os.path.exists(current_dir):
        os.makedirs(current_dir)
    TrainingLoss = TrainSurrogateNoise(dir=current_dir, Region=Region, num_points=num_points, layer=layer,
                                       learning_rate=lr, epochs=epoch, batch_size=num_points // 100)


    net = CustomNet(input_size=dimension, layer_sizes=layer, output_size=1)
    net.double()
    model_filename = 'Parameters.pth'
    model_path = os.path.join(current_dir, 'Parameters.pth')
    net.load_state_dict(torch.load(model_path))