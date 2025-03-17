import numpy as np
import torch

def Potential(x, add=True):
    s = torch.from_numpy(np.where(np.arange(x.size) < 5, -500, 1))
    x_star = torch.ones_like(torch.from_numpy(x))
    x = torch.tensor(x, dtype=torch.float64, requires_grad=False)
    s = torch.tensor(s, dtype=torch.float64)
    x_star = torch.tensor(x_star, dtype=torch.float64)
    part1 = torch.sum(100.0 * (x[1:] - x[:-1] ** 2.0) ** 2.0 + (1 - x[:-1]) ** 2.0)
    part2 = torch.sum(s * (torch.atan(x - x_star)) ** 2) if add else 0
    return part1 + part2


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
    output = torch.tensor(output, dtype=torch.float64)
    return output