import numpy as np
import matplotlib.pyplot as plt
from HISD_origin import hisd
from functions import Potential_alpha
from functions import Potential_grad

w0 = np.array([1, 1, 5])

k = 2
steps = 10000
dt = 1e-4

grad = lambda w: Potential_grad(w, alpha=6)
for i in range(20):
    addition = np.random.normal(0, 0.05, 3)
    w = w0 + addition
    w_saddle, record = hisd(grad=grad, w0=w, v0=None, method='sirqit',
                   dt=dt, ds=dt, max_iter=steps, k=k, bb_step_size='True',
                   report=True, initial_hessian='full_hessian',
                   sub_iter=1, momentum=0.0, step_interval=20000)
    if np.linalg.norm(grad(record[9999])) < 1e-5:
        print(f"[{w_saddle[0]:.2f}, {w_saddle[1]:.2f}, {w_saddle[2]:.2f}]")
