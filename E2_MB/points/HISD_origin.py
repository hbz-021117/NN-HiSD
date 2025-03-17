import numpy as np
import scipy.sparse.linalg as linalg
import copy
import warnings

warnings.filterwarnings('ignore')


def hisd(grad, w0, v0=None, method='sirqit', dt=1e-7, momentum=0.0,
         bb_step_size=False, max_iter=10, k=0, L=1e-3, report=True,
         initial_hessian='full_hessian', step_interval=1, **kwargs):
    w = copy.deepcopy(w0)
    w_pre = copy.deepcopy(w0)
    D = w.shape[0]
    tau = 0.5

    if k > 0:
        if v0 is not None:
            v = copy.deepcopy(v0)
        else:
            if initial_hessian == 'full_hessian': v = given_eigenvector(grad, w, L, D, k)
        if v.ndim == 1:
            v = v.reshape(-1, 1)

    for j in range(1, max_iter + 1):
        g = grad(w)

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
                v = sirqit(grad=grad,
                           w=w,
                           v=v,
                           maxiter=kwargs['sub_iter'],
                           ds=kwargs['ds'],
                           L=L)
            elif method == 'lobpcg':
                _, v = lobpcg(grad=grad,
                              w=w,
                              v0=v,
                              max_iter=kwargs['sub_iter'],
                              L=L)

        if report:
            if j % step_interval == 0:
                print('Iteration: ' + str(j) + f'|| Norm of gradient: {np.linalg.norm(g):.8f}')
            if j == 1: w_record = []
            w_record.append(w.reshape(-1, ))

    if report:
        return w, w_record
    else:
        return w


def hisdNes(grad, w0, v0=None, method='sirqit', dt=1e-7, momentum=0.0,
         bb_step_size=False, max_iter=10, k=0, L=1e-3, report=True, restart=500,
         initial_hessian='full_hessian', step_interval=1, style=0, **kwargs):
    w = copy.deepcopy(w0)
    w_pre = copy.deepcopy(w0)
    D = w.shape[0]
    tau = 0.5

    if k > 0:
        if v0 is not None:
            v = copy.deepcopy(v0)
        else:
            if initial_hessian == 'full_hessian': v = given_eigenvector(grad, w, L, D, k)
        if v.ndim == 1:
            v = v.reshape(-1, 1)
    theta_j_pre = 1

    for j in range(1, max_iter + 1):
        gamma_j = 0
        if style == 1:
            j0 = j % restart
            gamma_j = j0 / (j0+3) # if j <500 else 0.5
        else:
            if style == 2:
                if j % 500 == 0:
                    theta_j_pre = 0
                theta_j = (1 + np.sqrt(1 + 4 * theta_j_pre ** 2)) * 0.5
                gamma_j = (theta_j_pre - 1) / theta_j
                theta_j_pre = theta_j
        w_temp = w + gamma_j * (w - w_pre)
        g = grad(w_temp)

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

        w_temp = w_temp - dw + momentum * (w - w_pre)
        w_pre = w
        w = w_temp

        if bb_step_size: g_pre = g

        if k > 0:
            if method == 'sirqit':
                v = sirqit(grad=grad,
                           w=w,
                           v=v,
                           maxiter=kwargs['sub_iter'],
                           ds=kwargs['ds'],
                           L=L)
            elif method == 'lobpcg':
                _, v = lobpcg(grad=grad,
                              w=w,
                              v0=v,
                              max_iter=kwargs['sub_iter'],
                              L=L)

        if report:
            if j % step_interval == 0:
                print('Iteration: ' + str(j) + f'|| Norm of gradient: {np.linalg.norm(g):.8f}')
            if j == 1: w_record = []
            w_record.append(w.reshape(-1, ))

    if report:
        return w, w_record
    else:
        return w


###############################################################################################
def single_hessian_vector_product(grad, w, v, L=1e-3):
    '''
    Compute the Jacobi-Vector Product by central finite difference method.
    Mathematical theory sketch:
       \nabla F(x)v \approx [F(x+lv) - F(x-lv)]/(2*L)
    Here L is the Dimer length, which helps to approximate the Jacobi-Vector Product.
    One can adjsut L to obtain the desired accuracy.
    '''
    return (grad(w + L * v) - grad(w - L * v)) / (2.0 * L)


def batch_hessian_vector_product(grad, w, v, L=1e-3):
    '''
    Compute the Jacobi-Vector Product in the batch, i.e.
    this function calculate
       \nabla F(x)[v_1,...v_k] = [\nabla F(x)v_1,...,\nabla F(x)v_k]
    '''
    hvp = lambda x: single_hessian_vector_product(grad, w, x, L)
    hvpmat = map(hvp, list(np.transpose(v)))
    result = []
    for item in hvpmat:
        result.append(item)
    return np.transpose(np.stack(result))


def hessian(grad, w, L=1e-3):
    '''
    Compute the Jacobi matrix.
    '''
    dimension = w.shape[0]
    return batch_hessian_vector_product(grad, w, np.eye(dimension), L)


###############################################################################################
def given_eigenvector(grad, w, L, D, k):
    H = hessian(grad, w, L)
    eigenvalue, eigenvector = np.linalg.eig((H + np.transpose(H)) / 2.0)
    order = np.argsort(eigenvalue)
    eigenvector = eigenvector[:, order]
    return eigenvector[:, 0:k]


def sirqit(grad, w, v, maxiter=10, ds=1e-7, L=1e-3):
    for _ in range(maxiter):
        hv = batch_hessian_vector_product(grad, w, v, L)
        coef = np.triu(v.T @ hv)
        v -= (hv - v * np.diag(coef) - 2.0 * v @ np.triu(coef, k=1)) * ds
        v, _ = np.linalg.qr(v)
    return v


def lobpcg(grad, w, v0, max_iter=10, L=1e-3):
    n = v0.shape[0]
    matvec_fun = lambda z: single_hessian_vector_product(grad, w, z, L)
    matmat_fun = lambda z: batch_hessian_vector_product(grad, w, z, L)
    H = linalg.LinearOperator(shape=(n, n),
                              matvec=matvec_fun,
                              matmat=matmat_fun)
    values, vectors = linalg.lobpcg(A=H, X=v0, maxiter=max_iter, largest=False)
    return values, vectors


def atiken(w_list):
    n = len(w_list)
    w_new = []
    for i in range(n - 2):
        delta2_w = w_list[i] - 2.0 * w_list[i + 1] + w_list[i + 2]
        t = w_list[i] - delta2_w / (delta2_w ** 2).sum() * ((w_list[i + 1] - w_list[i]) ** 2).sum()
        w_new.append(t)
    return w_new