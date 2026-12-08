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
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])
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
    exit