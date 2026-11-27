import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import scipy.linalg
from BC import Dirichlet
from BC import Neumann

def FDMSturmLiouville(L, BCleft, BCright, N = 100, q = lambda x: 0*x):
    # Assume BCleft Dirichlet, check BCright
    dx = None
    grid = None
    A = None
    BCcorr = None
    if isinstance(BCright, Neumann):
        dx = L/(N + 1/2)
        grid = np.linspace(dx, L - dx/2, N)
        q = q(grid)
        sub = np.ones(N-1)
        main = -2*np.ones(N)
        sup = np.ones(N-1)
        A = np.diag(main, 0) + np.diag(sub, -1) + np.diag(sup, 1)
        A[-1,-1] = -1
        A = A/dx**2 - np.diag(q)
        BCcorr = np.array([BCleft.value/dx**2] + [0]*(N-2) + [BCright.value/dx])
        
    else:
        dx = L/(N+1)
        grid = np.linspace(dx, L-dx, N)
        q = q(grid)
        sub = np.ones(N-1)
        main = -2*np.ones(N)
        sup = np.ones(N-1)
        A = np.diag(main, 0) + np.diag(sub, -1) + np.diag(sup, 1)
        A = A/dx**2 - np.diag(q)
        BCcorr = np.array([BCleft.value/dx**2] + [0]*(N-2) + [BCright.value/dx**2])

        
    return dx, grid, A, BCcorr

if __name__ == "__main__":
    L = 1
    BCleft = Dirichlet(0)
    BCright = Neumann(0)
    N = 499
    q = lambda x: 0*x

    dx, grid, A, BCcorr = FDMSturmLiouville(L, BCleft, BCright, N, q)

    E, V = scipy.linalg.eigh(A)
    ind = np.argsort(np.abs(E))
    E, V = E[ind], V[:, ind]

    x_full = np.concatenate(([0], grid, [L]))
    for k in range(3):
        u_full = np.concatenate(([0], V[:, k], [V[-1, k]]))
        plt.plot(x_full, u_full, label=f"$\\lambda_{k+1}$ = {E[k]:.8g}")
    plt.xlabel("x"); plt.ylabel("u(x)"); plt.legend()
    plt.show()

    # Error vs N
    exact = -((np.arange(1, 4) - 0.5)*np.pi)**2
    Ns = np.array([25, 50, 100, 200, 400, 800, 1600])
    errs = np.zeros((len(Ns), 3))
    for i, n in enumerate(Ns):
        _, _, A_n, _ = FDMSturmLiouville(L, BCleft, BCright, n, q)
        E_n = scipy.linalg.eigh(A_n, eigvals_only=True)
        E_n = E_n[np.argsort(np.abs(E_n))][:3]
        errs[i] = np.abs(E_n - exact)

    for k in range(3):
        plt.loglog(Ns, errs[:, k], 'o-', label=f"$|\\lambda_{{\\Delta x,{k+1}}} - \\lambda_{k+1}|$")
        print(f"lambda_{k+1}: observed order = {np.polyfit(np.log(Ns), np.log(errs[:, k]), 1)[0]:.3f}")
    plt.loglog(Ns, errs[0, 2]*(Ns/Ns[0])**-2.0, 'k--', label="$O(N^{-2})$")
    plt.xlabel("N (interior points)"); plt.ylabel("eigenvalue error"); plt.legend()
    plt.show()

    