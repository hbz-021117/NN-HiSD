import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(".../..")
import utils
from functions import Potential_2d

center = np.array([1.2842, 3.4484])
radius = 0.2

np.random.seed(43)
num_points = 500
angles = np.random.uniform(0, 2 * np.pi, num_points)
radii = np.sqrt(np.random.uniform(0, 1, num_points)) * radius
x_samples = center[0] + radii * np.cos(angles)
y_samples = center[1] + radii * np.sin(angles)
points = np.column_stack((x_samples, y_samples))
points = torch.tensor(points, dtype=torch.float64, requires_grad=True)

def calculate_derivatives(net, Potential):
    net_output = net(points)
    potential_output = Potential(points)
 
    grad_net = torch.autograd.grad(net_output, points, grad_outputs=torch.ones_like(net_output), create_graph=True)[0]
    grad_potential = torch.autograd.grad(potential_output, points, grad_outputs=torch.ones_like(potential_output), create_graph=True)[0]
    grad_diff = grad_net - grad_potential
    max_grad_diff_norm = torch.max(torch.norm(grad_diff, p=2, dim=1)).item()

    hessian_net = []
    hessian_potential = []
    for i in range(dimension):
        second_grad_net = torch.autograd.grad(grad_net[:, i], points, grad_outputs=torch.ones_like(grad_net[:, i]), create_graph=True)[0]
        second_grad_potential = torch.autograd.grad(grad_potential[:, i], points, grad_outputs=torch.ones_like(grad_potential[:, i]), create_graph=True)[0]
        hessian_net.append(second_grad_net)
        hessian_potential.append(second_grad_potential)
    hessian_net = torch.stack(hessian_net, dim=1)
    hessian_potential = torch.stack(hessian_potential, dim=1)
    hessian_diff = hessian_net - hessian_potential
    max_hessian_diff_norm = torch.max(torch.norm(hessian_diff, p=2, dim=(1, 2))).item()
    return {
        "grad_diff": max_grad_diff_norm,
        "hessian_diff": max_hessian_diff_norm,
    }

current_dir = os.path.dirname(os.path.abspath(__file__))
dimension = 2
Region = []
for j in range(dimension):
    Region.append([-1, 7])
Region = np.array(Region)
lr = 3e-4
num_points = 10000
layer = [128, 128, 128]
epochs = 30000
batch_size = 1000
current_dir = os.path.join(current_dir, f'parameters')
if not os.path.exists(current_dir):
    os.makedirs(current_dir)
model_path = os.path.join(current_dir, f'Epsilons.pth')

data, target = utils.create_random_dataset(Potential, Region, num_points=num_points)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

dimension = np.shape(data)[-1]
net = utils.NetStructure.CustomNet(input_size=dimension, layer_sizes=layer, output_size=1)
net.double()
criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(net.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2000, gamma=0.7)

if os.path.exists(model_path):
    net.load_state_dict(torch.load(model_path))
    print("Loaded pre-trained model.")

net.to(device)
data, target = data.to(device), target.to(device)
dataset = torch.utils.data.TensorDataset(data, target)
train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
TrainingLoss = []

grad_diff_history = []
hessian_diff_history = []

for epoch in range(epochs):
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    scheduler.step()

    if epoch % 200 == 0:
        net.to('cpu')
        result = calculate_derivatives(net, Potential_2d)
        grad_diff_history.append(result["grad_diff"])
        hessian_diff_history.append(result["hessian_diff"])
        print(f'Epoch {epoch}, Loss: {loss.item()}, first deviation: {result["grad_diff"]}, second deviation: {result["hessian_diff"]}')
        net.to(device)

net.to('cpu')
torch.save(net.state_dict(), model_path)

np.save("grad_diff_history.npy", np.array(grad_diff_history))
np.save("hessian_diff_history.npy", np.array(hessian_diff_history))

font = 22
plt.figure(figsize=(10, 6))
plt.semilogy(range(0, epochs, 200), grad_diff_history, label="Max Gradient Differences", color="blue", marker="o", markersize=3)
plt.semilogy(range(0, epochs, 200), hessian_diff_history, label="Max Hessian Differences", color="red", marker="x", markersize=3)
plt.xlabel("Epochs", fontsize=font)
plt.ylabel("L2 Norm", fontsize=font)
plt.title("Gradient & Hessian Error vs. Epochs", fontsize=font)
plt.legend(fontsize=font)
plt.grid(True)
plt.savefig("grad_hessian_diff_plot.png", dpi=300)
plt.show()