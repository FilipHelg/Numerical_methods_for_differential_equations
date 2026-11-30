import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import scipy.linalg
from BC import Dirichlet
from BC import Neumann
from SturmLiouville import FDMSturmLiouville

if __name__ == "__main__":
    # Display parameters
    C = 1000
    D = 1000
    V0 = 0.1
    
    # Setup
    L = 1
    BCleft = Dirichlet(0)
    BCright = Dirichlet(0)
    N = 499

    #Harmonic potential
    V = lambda x: 100000*(x-0.5)**2

    dx, grid, A, BCcorr = FDMSturmLiouville(L, BCleft, BCright, N, V)

    Es, Vs = scipy.linalg.eigh(-A)
    ind = np.argsort(np.abs(Es))
    Es, Vs = Es[ind], Vs[:, ind]

    x_full = np.concatenate(([0], grid, [L]))
    for k in range(6):
        u_full = np.concatenate(([0], Vs[:, k], [Vs[-1, k]]))
        plt.plot(x_full, C*u_full + Es[k], label=f"$\\lambda_{{{k+1}}}$ = {Es[k]:.8g}")
        plt.plot(x_full, 0*u_full + Es[k], color="grey", linestyle="--")
    plt.plot(x_full, V0*V(x_full), "k")
    plt.xlabel("x"); plt.ylabel("u(x)"); plt.legend(); plt.title("Harmonic oscillator")
    plt.show()

    # Three wells
    V = lambda x: 100000*(np.heaviside(x - 0.2, 1) - np.heaviside(x - 0.4, 1) + np.heaviside(x - 0.6, 1) - np.heaviside(x - 0.8, 1))

    dx, grid, A, BCcorr = FDMSturmLiouville(L, BCleft, BCright, N, V)

    Es, Vs = scipy.linalg.eigh(-A)
    ind = np.argsort(np.abs(Es))
    Es, Vs = Es[ind], Vs[:, ind]

    x_full = np.concatenate(([0], grid, [L]))
    for k in range(18):
        u_full = np.concatenate(([0], Vs[:, k], [Vs[-1, k]]))
        plt.plot(x_full, C*u_full + Es[k], label=f"$\\lambda_{{{k+1}}}$ = {Es[k]:.8g}")
        plt.plot(x_full, 0*u_full + Es[k], color="grey", linestyle="--")
    plt.plot(x_full, V0*V(x_full), "k")
    plt.xlabel("x"); plt.ylabel("u(x)"); plt.legend(); plt.title("Three wells")
    plt.show()

    # First given example
    V = lambda x: 700*(0.5 - np.abs(x - 0.5))

    dx, grid, A, BCcorr = FDMSturmLiouville(L, BCleft, BCright, N, V)

    Es, Vs = scipy.linalg.eigh(-A)
    ind = np.argsort(np.abs(Es))
    Es, Vs = Es[ind], Vs[:, ind]

    x_full = np.concatenate(([0], grid, [L]))
    for k in range(3):
        u_full = np.concatenate(([0], Vs[:, k], [Vs[-1, k]]))
        plt.plot(x_full, C*u_full + Es[k], label=f"$\\lambda_{{{k+1}}}$ = {Es[k]:.8g}")
        plt.plot(x_full, 0*u_full + Es[k], color="grey", linestyle="--")
    plt.plot(x_full, V0*V(x_full), "k")
    plt.xlabel("x"); plt.ylabel("u(x)"); plt.legend(); plt.title("0.5 - $|x - 0.5|$ example")
    plt.show()

    # Second given example
    V = lambda x: 800 * np.sin(np.pi*x)**2

    dx, grid, A, BCcorr = FDMSturmLiouville(L, BCleft, BCright, N, V)

    Es, Vs = scipy.linalg.eigh(-A)
    ind = np.argsort(np.abs(Es))
    Es, Vs = Es[ind], Vs[:, ind]

    x_full = np.concatenate(([0], grid, [L]))
    for k in range(3):
        u_full = np.concatenate(([0], Vs[:, k], [Vs[-1, k]]))
        plt.plot(x_full, C*u_full + Es[k], label=f"$\\lambda_{{{k+1}}}$ = {Es[k]:.8g}")
        plt.plot(x_full, 0*u_full + Es[k], color="grey", linestyle="--")
    plt.plot(x_full, V0*V(x_full), "k")
    plt.xlabel("x"); plt.ylabel("u(x)"); plt.legend(); plt.title(f"sin$^2(\pi x)$ example")
    plt.show()

    # Flat well
    V = lambda x: 0*x
    C = 100

    dx, grid, A, BCcorr = FDMSturmLiouville(L, BCleft, BCright, N, V)

    Es, Vs = scipy.linalg.eigh(-A)
    ind = np.argsort(np.abs(Es))
    Es, Vs = Es[ind], Vs[:, ind]

    x_full = np.concatenate(([0], grid, [L]))
    for k in range(3):
        u_full = np.concatenate(([0], Vs[:, k], [Vs[-1, k]]))
        plt.plot(x_full, C*u_full + Es[k], label=f"$\\lambda_{{{k+1}}}$ = {Es[k]:.8g}")
        plt.plot(x_full, 0*u_full + Es[k], color="grey", linestyle="--")
    plt.plot(x_full, V0*V(x_full), "k")
    plt.xlabel("x"); plt.ylabel("u(x)"); plt.legend(); plt.title("Normal potential well")
    plt.show()