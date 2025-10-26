import os
import torch
import numpy as np
import argparse

import sys
sys.path.append(".../..")
import utils, core

parser = argparse.ArgumentParser(description="Hello")
parser.add_argument('--points', type=int, default=1000)
parser.add_argument('--ratio', type=float, default=0.0)
parser.add_argument('--seed', type=int, default=42)

args = parser.parse_args()
point_set = [1000, 2000, 3000, 4000, 5000]
ratio = 0

for i in range(len(point_set)):
    for seed in range(40, 50, 1):
        num_points = point_set[i]
        current_dir = os.path.dirname(os.path.abspath(__file__))
        dimension = 2
        Region = np.array([[-1.5, 0.25], [0.0, 1.95]])
        lr = 1e-3
        layer = [128, 128, 128]
        epoch = 30000
        current_dir = os.path.join(current_dir, f'{num_points}')
        if not os.path.exists(current_dir):
            os.makedirs(current_dir)
        TrainSurrogateGrad(dir=current_dir, Region=Region, num_points=num_points, layer=layer,
                           ratio=ratio, learning_rate=lr, epochs=epoch, batch_size=50, seed=seed)
