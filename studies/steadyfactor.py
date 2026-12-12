import sys, numpy as np
from model.boundary import Exterior
from scipy.special import i0, k0
def factor(pe, lam, M=26, radial=52, padding=14):
    m = np.arange(-M, M+1)
    L = Exterior(pe, m, radial, padding).response(0.0, False)[0]
    A = L + lam*np.diag(np.abs(m))
    rhs = (m == 0).astype(complex)
    b = np.linalg.solve(A, rhs)
    k = pe/2
    return (b[M]/(i0(k)*k0(k))).real
if __name__ == '__main__':
    for pe in (0.5, 1, 3, 9):
        print(pe, factor(pe, 1.0), factor(pe, 1.0, radial=80))
