import numpy as np
import matplotlib.pyplot as plt

data = np.load('tsne_s28.npy')
data_list = data.tolist()
data_list = [point for point in data_list if -500 <= point[0] <= 500]

x = [point[0] for point in data_list]
y = [point[1] for point in data_list]
with open('num.txt', 'r') as f:
    values = [13.8-np.log(float(line.strip())) for line in f.readlines()]

plt.scatter(x, y, c=values, cmap='Spectral_r')
plt.colorbar()
plt.show()