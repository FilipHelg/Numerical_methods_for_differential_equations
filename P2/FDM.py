import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import scipy.linalg
from BC import Dirichlet
from BC import Neumann

def FDMd2dx2(L, BCleft, BCright, N = 100):
    # Assume BCleft Dirichlet, check BCright
    dx = None
    grid = None
    A = None
    BCcorr = None
    if isinstance(BCright, Neumann):
        print("BCright: Neumann")
        dx = L/(N + 1/2)
        grid = np.linspace(dx, L - dx/2, N)
        sub = np.ones(N-1)
        main = -2*np.ones(N)
        sup = np.ones(N-1)
        A = np.diag(main, 0) + np.diag(sub, -1) + np.diag(sup, 1)
        A[-1,-1] = -1
        BCcorr = np.array([BCleft.value/dx**2] + [0]*(N-2) + [BCright.value/dx])
        
    else:
        print("BCright: Dirichlet")
        dx = L/(N+1)
        grid = np.linspace(dx, L-dx, N)
        sub = np.ones(N-1)
        main = -2*np.ones(N)
        sup = np.ones(N-1)
        A = np.diag(main, 0) + np.diag(sub, -1) + np.diag(sup, 1)
        BCcorr = np.array([BCleft.value/dx**2] + [0]*(N-2) + [BCright.value/dx**2])

        
    return dx, grid, A, BCcorr

if __name__ == "__main__":
    L = 10
    BCleft = Dirichlet(np.sin(0))
    BCright = Neumann(np.cos(L))
    N = 100
    
    
    dx, grid, A, BCcorr = FDMd2dx2(L, BCleft, BCright, N)
    u = np.sin(grid)
    d2udx2 = A@u/dx**2 + BCcorr
    plt.plot(grid, u)
    plt.plot(grid, d2udx2)
    plt.show()