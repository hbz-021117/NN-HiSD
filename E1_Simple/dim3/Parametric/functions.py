import numpy as np

def Potential(w):
    x = w[0:3]
    alpha = w[3]
    A = -0.5
    B = 0.2
    M = np.array([[0.8, -0.2, A], [-0.2, 0.5, B], [A, B, 1]])
    part1 = 0.5 * np.matmul(x.T, np.matmul(M, x))
    part2 = np.sum(np.arctan(x - 5 * np.ones(x.size)))
    return part1 - alpha * part2

def Potential_alpha(w):
    x = w[0:3]
    alpha = 5
    M = np.array([[0.8, -0.2, 0], [-0.2, 0.5, 0.5], [0, 0.5, 1]])
    part1 = 0.5 * np.matmul(x.T, np.matmul(M, x))
    part2 = np.sum(np.arctan(x - 5 * np.ones(x.size)))
    return part1 - alpha * part2


def Potential_grad(w, alpha=7, A=-0.5, B=0.2):
    x = w[0:3]
    M = np.array([[0.8, -0.2, A], [-0.2, 0.5, B], [A, B, 1]])
    part1 = np.matmul(M, x)
    part2 = 1 / (1 + (x - 5 * np.ones(x.size)) ** 2)
    return part1 - alpha * part2