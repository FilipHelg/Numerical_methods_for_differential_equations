import numpy as np
import matplotlib.pyplot as plt
from oldclasses import LTE, ExplicitEuler, TrapezoidalRule, Dirichlet, FDMd2dx2, add_boundaries


#2.1
class DiffusionSolver(ExplicitEuler):
    def __init__(self, g, T, N, M, L=1):
        self.L = L
        self.BCleft = Dirichlet(0)
        self.BCright = Dirichlet(0)
        self.dx, self.xgrid, self.A, self.BCcorr = FDMd2dx2(L, self.BCleft, self.BCright, N)
        
        u0 = g(self.xgrid)
        ivp = LTE(0, T, u0, self.A)
        super().__init__(ivp, M)

#2.5
class CrankNicolson(TrapezoidalRule):
    def __init__(self, g, T, N, M, L=1):
        self.L = L
        self.BCleft = Dirichlet(0)
        self.BCright = Dirichlet(0)
        self.dx, self.xgrid, self.A, self.BCcorr = FDMd2dx2(L, self.BCleft, self.BCright, N)
        
        u0 = g(self.xgrid)
        ivp = LTE(0, T, u0, self.A)
        super().__init__(ivp, M)
        
        
def plot_solution(solver, title="", top_down=False):
    U_list = []
    for i in range(solver.us.shape[0]):
        xx, uu = add_boundaries(solver.xgrid, solver.us[i], solver.L, solver.dx, solver.BCleft, solver.BCright)
        U_list.append(uu)
        
    U = np.array(U_list).T
    tt = solver.grid

    TT, XX = np.meshgrid(tt, xx)
    
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis']) # cmap enl instruktion
    ax.set_xlabel('t')
    ax.set_ylabel('x')
    ax.set_zlabel('u(t,x)')
    ax.set_title(title)

    if top_down:
        ax.view_init(90, 180, 0)
    plt.show()
    
    
# tre olika testfunktioner
#g(0) = g(1) = 0 för samtliga enl. uppgift

def g1(x):
    return x * (1 - x)

def g2(x):
    return x**2 * (1 - x)

def g3(x):
    return np.sin(np.pi * x)**2

if __name__ == "__main__":
    # 2.2 
    T = 0.2
    for N in [20, 40]:
        print("N =", N)
        M_test = [
            int(0.9 * 2 * T * (N + 1)**2),
            int(0.97 * 2 * T * (N + 1)**2),
            int(2 * T * (N + 1)**2),
            int(1.05 * 2 * T * (N + 1)**2),
        ]
        for M in M_test:
            solver = DiffusionSolver(g1, T, N, M)
            solver.integrate()
            cfl = solver.h / solver.dx**2
            print("M =", M, "dt/dx^2 =", round(cfl, 4), "max|U| =", np.max(np.abs(solver.us)))

    #2.3
    N = 30
    T = 0.1

    # (dt/dx^2 < 0.5)
    M_stable = 200
    ee_stable = DiffusionSolver(g1, T, N, M_stable)
    ee_stable.integrate()
    plot_solution(ee_stable, title=f"Explicit Euler stable (dt/dx^2 = {ee_stable.h / ee_stable.dx**2:.1f})")

    # (dt/dx^2 > 0.5) veeery slightly
    M_unstable = 185
    ee_unstable = DiffusionSolver(g1, T, N, M_unstable)
    ee_unstable.integrate()
    plot_solution(ee_unstable, title=f"Explicit Euler unstable (dt/dx^2 = {ee_unstable.h / ee_unstable.dx**2:.1f})")


    #2.6
    cn1 = CrankNicolson(g1, T, N, M_unstable)
    cn1.integrate()
    plot_solution(cn1, title=f"Crank-Nicolson (dt/dx^2 = {cn1.h / cn1.dx**2:.1f})")

    # larger time step 
    M_small = 10
    cn2 = CrankNicolson(g1, T, N, M_small)
    cn2.integrate()
    plot_solution(cn2, title=f"Crank-Nicolson large dt (dt/dx^2 = {cn2.h / cn2.dx**2:.1f})")

    # stability verification
    cn_g2 = CrankNicolson(g2, 0.2, 40, 25)
    cn_g2.integrate()
    plot_solution(cn_g2, title="Crank-Nicolson, g2(x) = x^2(1-x)")

    cn_g3 = CrankNicolson(g3, 0.2, 40, 25)
    cn_g3.integrate()
    plot_solution(cn_g3, title="Crank-Nicolson, g3(x) = sin^2(pi*x)")