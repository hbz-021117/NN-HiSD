import torch
import torch.nn as nn

class CustomNet(nn.Module):
    def __init__(self, input_size, layer_sizes, output_size):
        super(CustomNet, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_size, layer_sizes[0]))
        for i in range(1, len(layer_sizes)):
            self.layers.append(nn.Linear(layer_sizes[i - 1], layer_sizes[i]))
        self.layers.append(nn.Linear(layer_sizes[-1], output_size))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        x = self.layers[-1](x)
        return x

def custom_loss(outputs, labels, outputs_grad, actual_grad, k=1):
    base_loss = torch.nn.functional.mse_loss(outputs, labels)
    if len(actual_grad) == 0:
        return base_loss
    grad_diff = torch.nn.functional.mse_loss(outputs_grad, actual_grad)
    print(outputs_grad, actual_grad, grad_diff)
    total_loss = base_loss + k * grad_diff

    return total_loss