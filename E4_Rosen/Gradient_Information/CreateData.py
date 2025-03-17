import numpy as np
import torch

def create_random_dataset(Potential, Region, num_points):
    np.random.seed(42)
    dimension = np.shape(Region)[0]
    grid = np.zeros((num_points, dimension))
    for i in range(dimension):
        grid[:, i] = np.random.uniform(Region[0, 0], Region[0, 1], num_points)
    Z = torch.zeros(num_points, 1, dtype=torch.float64)
    for i in range(num_points):
        Z[i] = Potential(grid[i, :])
    grid = torch.tensor(grid, dtype=torch.float64)

    return grid, Z

def create_random_dataset_grad(Potential, Potential_grad, Region, num_points, ratio):
    np.random.seed(42)
    dimension = np.shape(Region)[0]
    grid = np.zeros((num_points, dimension))
    for i in range(dimension):
        grid[:, i] = np.random.uniform(Region[i, 0], Region[i, 1], num_points)
    Z = torch.zeros(num_points, 1, dtype=torch.float64)
    for i in range(num_points):
        Z[i] = Potential(grid[i, :])

    size = int(ratio * num_points)
    indices = np.random.choice(len(Z), size=size, replace=False)
    sign = torch.zeros((len(Z), 1), dtype=torch.float64)
    grads = torch.zeros((len(Z), dimension), dtype=torch.float64)
    sign[indices] = 1
    for i in indices:
        grads[i, :] = Potential_grad(grid[i, :])
    grid = torch.tensor(grid, dtype=torch.float64)
    Z = torch.cat((Z, sign, grads), dim=-1)

    return grid, Z