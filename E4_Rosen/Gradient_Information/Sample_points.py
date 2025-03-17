import os
import torch
import numpy as np

from NetStructure import CustomNet
from TrainSurrogateGrad import TrainSurrogateGrad

num_set = [10000, 20000, 30000, 40000, 50000]
Mean_error = []

current_dir = os.path.dirname(os.path.abspath(__file__))
dimension = 7
Region = []
for _ in range(dimension):
    Region.append([0.8, 1.2])
Region = np.array(Region)
lr = 1e-4
num_points = 10000
ratio = 0.05
layer = [256, 256, 256]
epoch = 5000
current_dir = os.path.join(current_dir, f'{num_points}, {ratio}, {layer}/')
if not os.path.exists(current_dir):
    os.makedirs(current_dir)
TrainingLoss = TrainSurrogateGrad(dir=current_dir, Region=Region, num_points=num_points, layer=layer,
                                    ratio=ratio, learning_rate=lr, epochs=epoch, batch_size=num_points // 100)

net = CustomNet(input_size=dimension, layer_sizes=layer, output_size=1)
net.double()
model_filename = 'Parameters.pth'
model_path = os.path.join(current_dir, 'Parameters.pth')
net.load_state_dict(torch.load(model_path))
