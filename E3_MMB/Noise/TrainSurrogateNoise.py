import os
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim

from Functions import Potential
from NetStructure import CustomNet
from CreateData import create_random_dataset_Noise

def TrainSurrogateNoise(dir, Region, num_points, layer,
                        learning_rate=1e-3, epochs=30000, batch_size=10):
    torch.manual_seed(41)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    dimension = np.shape(Region)[0]
    net = CustomNet(input_size=dimension, layer_sizes=layer, output_size=1)
    net.double()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(net.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2000, gamma=0.7)

    model_filename = 'Parameters.pth'
    model_path = os.path.join(dir, model_filename)
    if os.path.exists(model_path):
        net.load_state_dict(torch.load(model_path))
        print("Loaded pre-trained model.")

    net.to(device)
    data, target = create_random_dataset_Noise(Potential, Region, num_points=num_points)
    data, target = data.to(device), target.to(device)
    dataset = torch.utils.data.TensorDataset(data, target)
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    TrainingLoss = []

    for epoch in range(epochs):
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if epoch % 10 == 0:
            error_estimate = nn.MSELoss()
            loss = error_estimate(net(data), target)
            loss = loss.to('cpu')
            TrainingLoss.append(loss.detach().numpy())
            print(f'Epoch {epoch}, Loss: {loss.item()}')

    net.to('cpu')
    torch.save(net.state_dict(), model_path)
    return TrainingLoss
