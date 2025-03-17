import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as lines
from NetStructure import CustomNet
from HISD_NN import HISDNN

current_dir = os.path.dirname(os.path.abspath(__file__))
saddle_point = [-0.82200156, 0.6243128]
layer = [128, 128, 128]
num_points = [1000, 2000, 3000, 4000, 5000]
ratio = 0.0
steps = 200
k = 1
dt = 2e-3
w0 = np.array([-0.85, 0.65])
All_errors = []

for i in range(len(num_points)):
    num_point = num_points[i]
    dir = os.path.join(current_dir, f'{num_point}')
    file_path = os.path.join(dir, "error.txt")
    with open(file_path, 'r') as file:
        data = file.readlines()
    error_set = [float(line.strip()) for line in data]
    All_errors.append(error_set)

labels = '1000', '2000', '3000', '4000', '5000'

max_values = [np.max(error) for error in All_errors]
min_values = [np.min(error) for error in All_errors]
q1_values = [np.percentile(error, 25) for error in All_errors]
q3_values = [np.percentile(error, 75) for error in All_errors]
median_values = [np.median(error) for error in All_errors]
mean_values = [np.mean(error) for error in All_errors]

fig, ax = plt.subplots()

for i in range(len(All_errors)):
    rect = patches.Rectangle((i+0.75, q1_values[i]), 0.5, q3_values[i]-q1_values[i], 
                             linewidth=1, edgecolor='k', facecolor='lightskyblue', alpha=0.5)
    ax.add_patch(rect)

    median_line = lines.Line2D([i+0.75, i+1.25], [median_values[i], median_values[i]], color='r')
    ax.add_line(median_line)

    min_line = lines.Line2D([i+1, i+1], [min_values[i], q1_values[i]], color='k')
    ax.add_line(min_line)
    max_line = lines.Line2D([i+1, i+1], [q3_values[i], max_values[i]], color='k')
    ax.add_line(max_line)


plt.plot(range(1, len(labels) + 1), max_values, marker='o', color='r', label='Max Error')
plt.plot(range(1, len(labels) + 1), mean_values, marker='o', color='b', label='Mean Error')
plt.plot(range(1, len(labels) + 1), min_values, marker='o', color='g', label='Min Error')

plt.xticks(range(1, len(labels) + 1), labels)
plt.ylim(bottom=1e-5, top=1e-1)
plt.xlabel('Training data amount')
plt.ylabel('Errors')
plt.legend()
plt.grid(True)
plt.yscale('log')
plt.title('Trained by potential values of data')
plt.savefig(os.path.join(current_dir, 'Error_Picture.jpg'))
plt.show()
