import os
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from NetStructure import CustomNet
current_dir = os.path.dirname(os.path.abspath(__file__))

def create_dataset():
    data = np.loadtxt(os.path.join(current_dir, 'vacuum.pmf'))
    angle = torch.tensor(data[:, 0:2], dtype=torch.float64)
    free_energy = torch.tensor(data[:, 2], dtype=torch.float64)

    return angle, free_energy


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
net = CustomNet(input_size=2, layer_sizes=[128, 128, 128, 128, 128], output_size=1).to(device)
net.double()

model_filename = 'parameters.pth'
model_path = os.path.join(current_dir, model_filename)
if os.path.exists(model_path):
    net.load_state_dict(torch.load(model_path))
    print("Loaded pre-trained model.")

epochs = 1000
Region = np.array([[-180, 180], [-180, 180]])
criterion = nn.MSELoss()
optimizer = optim.Adam(net.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2000, gamma=0.7)

data, target = create_dataset()
data, target = data.to(device), target.to(device)
dataset = torch.utils.data.TensorDataset(data, target)
batch_size = 500
train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

for epoch in range(epochs):
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs.view(-1), labels)
        loss.backward()
        optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f'Epoch {epoch + 1}, Loss: {loss.item()}')

    if (epoch + 1) % 1000 == 0:
        net.to('cpu')
        torch.save(net.state_dict(), model_path)
        print(f"Model parameters saved to {model_path}.")
        net.to(device)

net.to('cpu')

with torch.no_grad():
    net.eval()
    grid, true_values = create_dataset()
    X = grid[:, 0]
    Y = grid[:, 1]
    n = int(np.sqrt(len(X)))
    X = X.reshape((n, n))
    Y = Y.reshape((n, n))
    predicted_values = net(grid).view(-1)
    error = true_values - predicted_values
    X, Y = X.numpy(), Y.numpy()
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title('True Potential')
    plt.contour(X, Y, true_values.numpy().reshape(n, n), cmap='viridis', levels=30)
    plt.colorbar()

    plt.subplot(1, 3, 2)
    plt.title('Learned Potential')
    plt.contour(X, Y, predicted_values.numpy().reshape(n, n), cmap='viridis', levels=30)
    plt.colorbar()

    plt.subplot(1, 3, 3)
    plt.title('Error Heatmap')
    plt.contourf(X, Y, error.numpy().reshape(n, n), cmap='viridis',
                 levels=np.arange(-1, 1, 0.2) * 0.05)
    plt.colorbar()

    plt.show()