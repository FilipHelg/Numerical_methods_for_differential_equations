import numpy as np
import matplotlib.pyplot as plt
from oldclasses import LTE, TrapezoidalRule, Dirichlet, Neumann, FDMd2dx2, add_boundaries
from task2 import plot_solution

# 3.1

def FDMddx(L, BCleft, BCright, N=100):
    dx = L / (N + 1)
    grid = (np.arange(N) + 1) * dx

    sub = -1 * np.ones(N - 1)
    sup = np.ones(N - 1)
    BCcorr = np.zeros(N)

    BCcorr[0] = -BCleft.value / (2 * dx)
    BCcorr[-1] = BCright.value / (2 * dx)

    S = (np.diag(sub, -1) + np.diag(sup, 1)) / (2 * dx)

    return dx, grid, S, BCcorr


# 3.2 

class ConvDiffSolver(TrapezoidalRule):
    def __init__(self, g, a, d, T, N, M, L=1):
        self.L = L
        self.a = a
        self.d = d
        self.BCleft = Dirichlet(0)
        self.BCright = Dirichlet(0)

        self.dx, self.xgrid, self.T_dx, _ = FDMd2dx2(L, self.BCleft, self.BCright, N)
        _, _, self.S_dx, _ = FDMddx(L, self.BCleft, self.BCright, N)

        self.A = d * self.T_dx - a * self.S_dx

        u0 = g(self.xgrid)
        ivp = LTE(0, T, u0, self.A)
        super().__init__(ivp, M)


# from instructions
def g_pulse(x):
    return np.exp(-100 * (x - 0.5)**2)

# assymetric initial cond.
def g_asym(x):
    return np.exp(-100 * (x - 0.3)**2) + 0.5 * np.exp(-100 * (x - 0.6)**2)


if __name__ == "__main__":
    # 3.3
    T = 1.0
    N = 60
    M = 60  # dt ~ dx

    # a = 1 d = 0.1
    s1 = ConvDiffSolver(g_asym, a=1.0, d=0.1, T=T, N=N, M=M)
    s1.integrate()
    plot_solution(s1, title="Conv-Diff: a=1, d=0.1, N=60 ")

    #  a = -1, d = 0.1 
    s2 = ConvDiffSolver(g_asym, a=-1.0, d=0.1, T=T, N=N, M=M)
    s2.integrate()
    plot_solution(s2, title="Conv-Diff: a=-1, d=0.1, N=60 ")

    # oscillations
    s3_osc = ConvDiffSolver(g_pulse, a=1.0, d=0.005, T=1.0, N=30, M=30)
    s3_osc.integrate()
    pe_mesh = abs(s3_osc.a) * s3_osc.dx / s3_osc.d
    plot_solution(s3_osc, title=f"Oscillations: a=1, d=0.005, N=30 (Pe_dx={pe_mesh:.1f} > 2)")

    # smooth
    s3_smooth = ConvDiffSolver(g_pulse, a=1.0, d=0.005, T=1.0, N=120, M=120)
    s3_smooth.integrate()
    pe_mesh = abs(s3_smooth.a) * s3_smooth.dx / s3_smooth.d
    plot_solution(s3_smooth, title=f"Resolved: a=1, d=0.005, N=120 (Pe_dx={pe_mesh:.1f} <= 2)")

    #3.4 d = 0
    s4 = ConvDiffSolver(g_pulse, a=1.0, d=0.0, T=1.0, N=60, M=60)
    s4.integrate()
    plot_solution(s4, title="Conv-Diff with d=0 (pure advection)")
