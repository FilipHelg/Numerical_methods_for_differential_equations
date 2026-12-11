import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

def step(Un, a, dx, dt):
    mu = dt/dx
    return (a*mu/2)*(1+a*mu)*np.roll(Un, 1) + (1 - (a**2)*(mu**2))*Un - (a*mu/2)*(1-a*mu)*np.roll(Un, -1)


def LaxWendroff(U0, a, L, T, Nx, Nt):
    U = np.zeros((Nt + 1, len(U0)))
    U[0] = U0
    dx = L/Nx
    dt = T/Nt
    t = np.linspace(0, T, Nt + 1)
    for i in range(Nt):
        U[i + 1] = step(U[i], a, dx, dt)
    return U, t

if __name__ == "__main__":
    # 4.4 test case
    L = 1
    T = 5
    Nx = 100
    Nt = 500
    a = 1

    x = np.linspace(0, L, Nx, endpoint=False)
    U0 = np.exp(-100*(x - 0.5)**2)
    U, t = LaxWendroff(U0, a, L, T, Nx, Nt)

    U_plot = np.hstack([U, U[:, :1]])
    x_plot = np.append(x, L)
    [XX, TT] = np.meshgrid(x_plot, t)
    fig = plt.figure()
    ax = fig.add_subplot(projection = '3d')
    ax.plot_surface(TT, XX, U_plot, cmap=plt.colormaps['viridis'])
    ax.view_init(90, 180, 0)
    plt.show()

    #Second example
    L = 1
    T = 5
    Nx = 100
    Nt = 500
    a = 0.9

    x = np.linspace(0, L, Nx, endpoint=False)
    U0 = np.exp(-100*(x - 0.5)**2)
    U, t = LaxWendroff(U0, a, L, T, Nx, Nt)

    U_plot = np.hstack([U, U[:, :1]])
    x_plot = np.append(x, L)
    [XX, TT] = np.meshgrid(x_plot, t)
    fig = plt.figure()
    ax = fig.add_subplot(projection = '3d')
    ax.plot_surface(TT, XX, U_plot, cmap=plt.colormaps['viridis'])
    ax.view_init(90, 180, 0)
    plt.show()

    #Third example
    L = 1
    T = 5
    Nx = 100
    Nt = 500
    a = 0.2

    x = np.linspace(0, L, Nx, endpoint=False)
    U0 = np.exp(-100*(x - 0.5)**2)
    U, t = LaxWendroff(U0, a, L, T, Nx, Nt)

    U_plot = np.hstack([U, U[:, :1]])
    x_plot = np.append(x, L)
    [XX, TT] = np.meshgrid(x_plot, t)
    fig = plt.figure()
    ax = fig.add_subplot(projection = '3d')
    ax.plot_surface(TT, XX, U_plot, cmap=plt.colormaps['viridis'])
    ax.view_init(90, 180, 0)
    plt.show()

    # RMS norm for the three cases
    plt.figure()
    for a in [1, 0.9, 0.2]:
        U, t = LaxWendroff(U0, a, L, T, Nx, Nt)
        rms = np.sqrt(np.mean(U**2, axis=1))
        plt.plot(t, rms, label=f'CFL = {a*(T/Nt)/(L/Nx):.1f}')
    plt.xlabel('t')
    plt.ylabel('RMS norm')
    plt.title('RMS norm of the Lax-Wendroff solution')
    plt.legend()
    plt.show()