import torch

def Potential(w, add=True):
    A = torch.tensor([-200.0, -100.0, -170.0, 15.0], dtype=torch.float64, requires_grad=False)
    a = torch.tensor([-1.0, -1.0, -6.5, 0.7], dtype=torch.float64, requires_grad=False)
    b = torch.tensor([0.0, 0.0, 11.0, 0.6], dtype=torch.float64, requires_grad=False)
    c = torch.tensor([-10.0, -10.0, -6.5, 0.7], dtype=torch.float64, requires_grad=False)
    x_bar = torch.tensor([1.0, 0.0, -0.5, -1.0], dtype=torch.float64, requires_grad=False)
    y_bar = torch.tensor([0.0, 0.5, 1.5, 1.0], dtype=torch.float64, requires_grad=False)

    dx = w[:, 0].unsqueeze(-1) - x_bar
    dy = w[:, 1].unsqueeze(-1) - y_bar
    values = A * torch.exp(a * (dx ** 2) + b * dx * dy + c * (dy ** 2))

    if not add:
        return torch.sum(values, dim=1, keepdim=True)
    else:
        A_5, a_5, c_5 = 500.0, -0.1, -0.1
        x_bar_5, y_bar_5 = -0.5582, 1.4417
        additional_term = A_5 * torch.sin(w[:, 0] * w[:, 1]) * torch.exp(
            a_5 * (w[:, 0] - x_bar_5) ** 2 + c_5 * (w[:, 1] - y_bar_5) ** 2)
        additional_term = additional_term.unsqueeze(-1)
        return torch.sum(values, dim=1, keepdim=True) + additional_term


def Potential_grad(w, add=True):
    A = torch.tensor([-200.0, -100.0, -170.0, 15.0], dtype=torch.float64, requires_grad=False)
    a = torch.tensor([-1.0, -1.0, -6.5, 0.7], dtype=torch.float64, requires_grad=False)
    b = torch.tensor([0.0, 0.0, 11.0, 0.6], dtype=torch.float64, requires_grad=False)
    c = torch.tensor([-10.0, -10.0, -6.5, 0.7], dtype=torch.float64, requires_grad=False)
    x_bar = torch.tensor([1.0, 0.0, -0.5, -1.0], dtype=torch.float64, requires_grad=False)
    y_bar = torch.tensor([0.0, 0.5, 1.5, 1.0], dtype=torch.float64, requires_grad=False)
    dx = w[:, 0].unsqueeze(-1) - x_bar
    dy = w[:, 1].unsqueeze(-1) - y_bar
    kernel = torch.exp(a * (dx ** 2) + b * dx * dy + c * (dy ** 2))
    g1 = (A * kernel * (2.0 * a * dx + b * dy)).sum(dim=-1)
    g2 = (A * kernel * (2.0 * c * dy + b * dx)).sum(dim=-1)
    if not add:
        return torch.stack((g1, g2), dim=-1)
    else:
        A_5, a_5, c_5 = 500.0, -0.1, -0.1
        x_bar_5, y_bar_5 = -0.5582, 1.4417

        dx_5, dy_5 = w[:, 0] - x_bar_5, w[:, 1] - y_bar_5
        kernel_5 = a_5 * dx_5 ** 2 + c_5 * dy_5 ** 2
        w_product = w[:, 0] * w[:, 1]
        delta_g1 = A_5 * torch.cos(w_product) * w[:, 1] * torch.exp(kernel_5) + A_5 * torch.sin(w_product) * torch.exp(
            kernel_5) * 2.0 * a_5 * dx_5
        delta_g2 = A_5 * torch.cos(w_product) * w[:, 0] * torch.exp(kernel_5) + A_5 * torch.sin(w_product) * torch.exp(
            kernel_5) * 2.0 * c_5 * dy_5
        return torch.stack((g1 + delta_g1, g2 + delta_g2), dim=-1)