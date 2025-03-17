import matplotlib.pyplot as plt
import numpy as np

# 使用numpy的loadtxt函数读取PMF文件
data = np.loadtxt('vacuum.pmf')

angle1 = data[:, 0]
angle2 = data[:, 1]
free_energy = data[:, 2]

angle1_unique = np.unique(angle1)
angle2_unique = np.unique(angle2)
X, Y = np.meshgrid(angle1_unique, angle2_unique)
Z = free_energy.reshape(len(angle1_unique), len(angle2_unique))

# 绘制等高线图
plt.contour(Y, X, Z, levels=np.linspace(Z.min(), Z.max(), 20))
# plt.xlabel('$\psi$')
# plt.ylabel('$\phi$')
plt.title('Free energy')
plt.show()