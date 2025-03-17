import numpy as np
import torch

def create_random_dataset(Potential, Region, num_points):
    np.random.seed(42)
    x = np.random.uniform(Region[0, 0], Region[0, 1], num_points)
    y = np.random.uniform(Region[1, 0], Region[1, 1], num_points)
    grid = torch.tensor(np.column_stack((x, y)), dtype=torch.float64)
    Z = Potential(grid)

    return grid, Z


def create_random_dataset_Noise(Potential, Region, num_points):
    np.random.seed(42)
    x = np.random.uniform(Region[0, 0], Region[0, 1], num_points)
    y = np.random.uniform(Region[1, 0], Region[1, 1], num_points)
    grid = torch.tensor(np.column_stack((x, y)), dtype=torch.float64)
    Z = Potential(grid) + np.random.random(size=num_points)

    return grid, Z


def create_uniform_dataset(Potential, Region, num_points):
    x = np.linspace(Region[0, 0], Region[0, 1], num_points)
    y = np.linspace(Region[1, 0], Region[1, 1], num_points)
    X, Y = np.meshgrid(x, y)
    grid = torch.tensor(np.c_[X.ravel(), Y.ravel()], dtype=torch.float64)
    Z = Potential(grid)

    return X, Y, grid, Z


def create_random_dataset_grad(Potential, Potential_grad, Region, num_points, ratio, seed=42):
    np.random.seed(seed)
    x = np.random.uniform(Region[0, 0], Region[0, 1], num_points)
    y = np.random.uniform(Region[1, 0], Region[1, 1], num_points)
    grid = np.column_stack((x, y))
    Z = torch.zeros((num_points, 1), dtype=torch.float64)
    for i in range(num_points):
        Z[i, 0] = Potential(grid[i, :])
    size = int(ratio * num_points)
    indices = np.random.choice(len(Z), size=size, replace=False)
    sign = torch.zeros((len(Z), 1), dtype=torch.float64)
    grads = np.zeros((len(Z), 2))
    sign[indices] = 1
    for i in range(len(indices)):
        grads[indices[i]] = Potential_grad(grid[indices[i], :])
    grads = torch.tensor(grads, dtype=torch.float64)
    grid = torch.tensor(grid, dtype=torch.float64)
    Z = torch.cat((Z, sign, grads), dim=-1)

    return grid, Z