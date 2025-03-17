import numpy as np
import torch

def create_random_dataset(Potential, Region, num_points):
    np.random.seed(42)
    x = np.random.uniform(Region[0, 0], Region[0, 1], num_points)
    y = np.random.uniform(Region[1, 0], Region[1, 1], num_points)
    grid = torch.tensor(np.column_stack((x, y)), dtype=torch.float64)
    Z = Potential(grid)

    return grid, Z


def create_uniform_dataset(Potential, Region, num_points):
    x = np.linspace(Region[0, 0], Region[0, 1], num_points)
    y = np.linspace(Region[1, 0], Region[1, 1], num_points)
    X, Y = np.meshgrid(x, y)
    grid = torch.tensor(np.c_[X.ravel(), Y.ravel()], dtype=torch.float64)
    Z = Potential(grid)

    return X, Y, grid, Z


def create_random_dataset_grad(Potential, Potential_grad, Region, num_points, ratio):
    x = np.random.uniform(Region[0, 0], Region[0, 1], num_points)
    y = np.random.uniform(Region[1, 0], Region[1, 1], num_points)
    grid = torch.tensor(np.column_stack((x, y)), dtype=torch.float64)
    Z = Potential(grid)
    size = int(ratio * num_points)
    indices = np.random.choice(len(Z), size=size, replace=False)
    sign = torch.zeros((len(Z), 1), dtype=torch.float64)
    grads = torch.zeros((len(Z), 2), dtype=torch.float64)
    sign[indices] = 1
    grads[indices] = Potential_grad(grid[indices])
    Z = torch.cat((Z, sign, grads), dim=-1)

    return grid, Z