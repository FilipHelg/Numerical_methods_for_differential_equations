import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

def LWstep(Un, dx, dt):
    ux = (np.roll(Un, -1) - np.roll(Un, 1))/(2*dx)
    uxx = (np.roll(Un, -1) - 2*Un + np.roll(Un, 1))/dx**2
    return Un - dt*Un*ux + ((dt**2)/2)*(Un**2 * uxx + 2*Un*ux**2)

def LW(U0, L, T, Nx, Nt):
    dx = L/Nx
    dt = T/Nt
    tgrid = np.linspace(0, T, Nt+1)
    U = np.zeros((Nt+1, len(U0)))
    U[0] = U0

    for i in range(Nt):
        U[i+1] = LWstep(U[i], dx, dt)

    return U, tgrid

def ViscousSolver(U0, L, T, Nx, Nt, d):
    dx = 1/Nx
    dt = 1/Nt
    tgrid = np.linspace(0, T, Nt + 1)
    U = np.zeros((Nt+1, len(U0)))
    U[0] = U0

    I = np.eye(Nx)
    T = -2*I + np.roll(I, 1, axis=1) + np.roll(I, -1, axis=1)
    T /= dx**2
    A = I - d*dt/2 * T
    B = I + d*dt/2 * T
    lu = sp.linalg.lu_factor(A)

    for i in range(Nt):
        U[i+1] = sp.linalg.lu_solve(lu, B@LWstep(U[i], dx, dt))

    return U, tgrid

if __name__ == "__main__":
    # Basic example
    L = 1
    T = 0.1
    Nx = 300
    Nt = 1000

    x = np.linspace(0, L, Nx, endpoint=False)
    U0 = np.exp(-100*(x - 0.5)**2)
    U, t = ViscousSolver(U0, L, T, Nx, Nt, 0.01)

    U_plot = np.hstack([U, U[:, :1]])
    x_plot = np.append(x, L)
    [XX, TT] = np.meshgrid(x_plot, t)
    fig = plt.figure(figsize=(12, 5))
    views = [(90, 180, "Top view"), (30, -60, "Side view")]

    for k, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        ax.plot_surface(TT, XX, U_plot, cmap=plt.colormaps['viridis'])
        ax.view_init(elev, azim)
        ax.set_title(title)
        ax.set_xlabel('t')
        ax.set_ylabel('x')
        if elev == 90:
            ax.set_zticks([])   # z points at the viewer, so its ticks only clutter
        else:
            ax.set_zlabel('u')

    plt.tight_layout()
    plt.show()

    # Double pulse
    L = 1
    T = 0.1
    Nx = 300
    Nt = 1000
    
    x = np.linspace(0, L, Nx, endpoint=False)
    U0 = 3*np.exp(-100*(x - 0.67)**2) + np.exp(-100*(x - 0.33)**2)
    U, t = ViscousSolver(U0, L, T, Nx, Nt, 0.01)
    
    U_plot = np.hstack([U, U[:, :1]])
    x_plot = np.append(x, L)
    [XX, TT] = np.meshgrid(x_plot, t)
    fig = plt.figure(figsize=(12, 5))
    views = [(90, 180, "Top view"), (30, -60, "Side view")]
    
    for k, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        ax.plot_surface(TT, XX, U_plot, cmap=plt.colormaps['viridis'])
        ax.view_init(elev, azim)
        ax.set_title(title)
        ax.set_xlabel('t')
        ax.set_ylabel('x')
        if elev == 90:
            ax.set_zticks([])   # z points at the viewer, so its ticks only clutter
        else:
            ax.set_zlabel('u')
    
    plt.tight_layout()
    plt.show()

    

