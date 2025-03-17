import numpy as np
import torch
import matplotlib.pyplot as plt

def CreateData(Region):
    data = np.load('tsne_s28.npy')
    value = np.loadtxt('num.txt')
    value = 13.7 - np.log(value)
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    data = (data - mean) / std
    
    data = torch.tensor(data, dtype=torch.float64)
    value = torch.tensor(value, dtype=torch.float64)
    
    return data, value, mean, std