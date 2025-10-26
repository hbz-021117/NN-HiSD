import numpy as np
import scipy.sparse.linalg as linalg
import copy

__all__ = ['given_eigenvector', 'sirqit', 'lobpcg', 'atiken']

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