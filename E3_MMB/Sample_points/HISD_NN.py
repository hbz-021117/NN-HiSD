import numpy as np
import scipy.sparse.linalg as linalg
import copy
import torch

def HISDNes(model, w0, v0=None, dt=1e-7, momentum=0.0, max_iter=10, ADAD=True,
           k=0, step_interval=1, method='sirqit', restart=500, **kwargs):
    w = copy.deepcopy(w0)
    w_pre = copy.deepcopy(w0)
    D = w.shape[0]
    tau = 0.5
    if k > 0:
        if v0 is not None:
            v = copy.deepcopy(v0)
        else:
            v = given_eigenvector(model, w, D, k)
        if v.ndim == 1:
            v = v.reshape(-1, 1)

    w_record = []
    for j in range(1, max_iter + 1):
        j0 = j % restart
        gamma_j = j0 / (j0 + 3)
        w_temp = w + gamma_j * (w - w_pre)
        x = torch.tensor(w_temp, dtype=torch.float64, requires_grad=True)
        model(x).backward()
        g = x.grad.numpy()

        if k > 0:
            dw = dt * (g - 2.0 * np.matmul(v, np.matmul(v.T, g)))
        else:
            dw = dt * g
        w_temp = w_temp - dw
        w_pre = w
        w = w_temp

        if k > 0:
            if method == 'sirqit':
                v = sirqit(model=model, w=w, v=v, maxiter=kwargs['sub_iter'], ds=kwargs['ds'], ADAD=ADAD)
            elif method == 'lobpcg':
                _, v = lobpcg(model=model, w=w, v0=v, max_iter=kwargs['sub_iter'])

        if j % step_interval == 0:
            print('Iteration: ' + str(j) + f'|| Norm of gradient: {np.linalg.norm(g):.8f}')
        w_record.append(w.reshape(-1, ))

    return w, w_record


def HISDNN(model, w0, v0=None, dt=1e-7, momentum=0.0, max_iter=10, ADAD=True,
           k=0, step_interval=1, method='sirqit', bb_step_size=False, **kwargs):
    w = copy.deepcopy(w0)
    w_pre = copy.deepcopy(w0)
    D = w.shape[0]
    tau = 0.5

    # Use Saddle Dynamics
    if k > 0:
        if v0 is not None:
            v = copy.deepcopy(v0)
        else:
            v = given_eigenvector(model, w, D, k)
        if v.ndim == 1:
            v = v.reshape(-1, 1)

    w_record = []
    for j in range(1, max_iter + 1):
        x = torch.tensor(w, dtype=torch.float64, requires_grad=True)
        model(x).backward()
        g = x.grad.numpy()

        if bb_step_size:
            if j > 1:
                dx = w - w_pre
                dg = g - g_pre
                d = (dg * dg).sum()
                if d == 0:
                    dt = 0
                else:
                    bb_2 = np.abs((dx * dg).sum() / d)
                    dt = np.min(np.array([bb_2, tau / np.sqrt(d)]))

        if k > 0:
            dw = dt * (g - 2.0 * np.matmul(v, np.matmul(v.T, g)))
        else:
            dw = dt * g
        w_temp = w - dw + momentum * (w - w_pre)
        w_pre = w
        w = w_temp

        if bb_step_size: g_pre = g

        if k > 0:
            if method == 'sirqit':
                v = sirqit(model=model, w=w, v=v, maxiter=kwargs['sub_iter'], ds=kwargs['ds'], ADAD=ADAD)
            elif method == 'lobpcg':
                _, v = lobpcg(model=model, w=w, v0=v, max_iter=kwargs['sub_iter'])

        if j % step_interval == 0:
            print('Iteration: ' + str(j) + f'|| Norm of gradient: {np.linalg.norm(g):.8f}')
        w_record.append(w.reshape(-1, ))

    return w, w_record
###############################################################################################
def single_hessian_vector_product(model, w, v, L=1e-3, ADAD=True):
    if ADAD:
        w0 = torch.tensor(w, dtype=torch.float64, requires_grad=True)
        output = model(w0)
        grad_output = torch.autograd.grad(output, w0, create_graph=True)[0]
        Hessian = torch.zeros((len(w), len(w)))
        for i in range(len(w)):
            grad_grad = torch.autograd.grad(grad_output[i], w0, create_graph=True)[0]
            Hessian[i] = grad_grad.view(-1)
        Direction = np.matmul(Hessian.detach().numpy(), v)
        return Direction
    else:
        w1 = torch.tensor(w + L * v, dtype=torch.float32, requires_grad=True)
        w2 = torch.tensor(w - L * v, dtype=torch.float32, requires_grad=True)
        model(w1).backward()
        model(w2).backward()
        grad1 = w1.grad.numpy()
        grad2 = w2.grad.numpy()
        return (grad1 - grad2) / (2 * L)


def batch_hessian_vector_product(model, w, v, ADAD=True):
    hvp = lambda x: single_hessian_vector_product(model, w, x, ADAD=ADAD)
    hvpmat = map(hvp, list(np.transpose(v)))
    result = []
    for item in hvpmat:
        result.append(item)
    return np.transpose(np.stack(result))


def hessian(model, w, L=1e-3):
    '''
    Compute the Jacobi matrix.
    '''
    dimension = w.shape[0]
    return batch_hessian_vector_product(model, w, np.eye(dimension))


###############################################################################################
def given_eigenvector(model, w, D, k):
    H = hessian(model, w)
    eigenvalue, eigenvector = np.linalg.eig((H + np.transpose(H)) / 2.0)
    order = np.argsort(eigenvalue)
    eigenvector = eigenvector[:, order]
    return eigenvector[:, 0:k]


def lobpcg(model, w, v0, max_iter=10, L=1e-3):
    matvec_fun = lambda z: single_hessian_vector_product(model, w, z)
    matmat_fun = lambda z: batch_hessian_vector_product(model, w, z)
    H = linalg.LinearOperator(shape=(len(v0), len(v0)), matvec=matvec_fun, matmat=matmat_fun)
    values, vectors = linalg.lobpcg(A=H, X=v0, maxiter=max_iter, largest=False)
    return values, vectors

def sirqit(model, w, v, maxiter=10, ds=1e-7, L=1e-3, ADAD=True):
    for _ in range(maxiter):
        hv = batch_hessian_vector_product(model, w, v, ADAD=ADAD)
        coef = np.triu(v.T @ hv)
        v -= (hv - v * np.diag(coef) - 2.0 * v @ np.triu(coef, k=1)) * ds
        v, _ = np.linalg.qr(v)
    return v