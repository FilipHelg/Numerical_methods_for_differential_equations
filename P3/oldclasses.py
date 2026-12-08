import numpy as np
import scipy as sp
import scipy.linalg as spl
import matplotlib . pyplot as plt

# All the old classes from P0 and P2

class IVP():
    def __init__(self, t0, T, y0):
        self.t0 = t0
        self.T = T
        self.y0 = y0
    
    def f(t, y):
        raise NotImplementedError

class LTE(IVP):
    def __init__(self, t0, T, y0, A):
        super().__init__(t0, T, y0)
        self.A = A

    def f(self, t, y):
        return self.A @ y
    
    def exact(self, t):
        return spl.expm(self.A * (t - self.t0)) @ self.y0

class Solver():
    def __init__(self, ivp, N):
        self.ivp = ivp
        self.u = ivp.y0.copy()
        self.N = N
        self.h = (( ivp.T - ivp.t0) / N)
        self.grid = np. linspace ( ivp.t0 , ivp.T, N + 1)
        
        
    def step(tn, un):
            raise NotImplementedError
        
    
class ExplicitEuler(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)
    
    def step (self , tn , un):
        return un + self .h * self . ivp .f(tn , un)
    
    def integrate(self):
        #self.us = [0]*(self.N+1)
        self.us = np.zeros((self.N + 1, *self.ivp.y0.shape))
        self.us[0] = self.u
        for i in range (self.N):
            self.u = self.step(self.grid[i], self.u)
            self.us[i+1] = self.u
            
class ImplicitEuler(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)
        dim = self.ivp.y0.shape[0] if self.ivp.y0.ndim > 0 else 1
        self.I = np.eye(dim)
        
    def step (self , tn , un):
        lhs = self.I - self.h * self.ivp.A
        rhs = un
        return spl.solve(lhs, rhs)
    
    def integrate(self):
        self.us = np.zeros((self.N + 1, *self.ivp.y0.shape))
        self.us[0] = self.u
        for i in range (self.N):
            self.u = self.step(self.grid[i], self.u)
            self.us[i+1] = self.u
            
            
class TrapezoidalRule(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)
        dim = self.ivp.y0.shape[0] if self.ivp.y0.ndim > 0 else 1
        self.I = np.eye(dim)
        
    def step(self, tn, un):
        lhs = self.I - (self.h / 2.0) * self.ivp.A
        rhs = (self.I + (self.h / 2.0) * self.ivp.A) @ un
        return spl.solve(lhs, rhs)

    def integrate(self):
        self.us = np.zeros((self.N + 1, *self.ivp.y0.shape))
        self.us[0] = self.u
        for i in range(self.N):
            self.u = self.step(self.grid[i], self.u)
            self.us[i+1] = self.u


## BCs ####

class BC( object ):
    def __init__ (self , value ):
        self.value = value
        
        
class Dirichlet(BC):
    def __init__ (self , value):
        BC.__init__(self, value)
        self.type = "Dirichlet"

class Neumann(BC):
    def __init__(self, value):
        BC.__init__(self, value)
        self.type = "Neumann"

#### FDMd2dx2 ####

def FDMd2dx2(L, BCleft , BCright , N = 100):
    
    if BCleft.type == "Dirichlet":
        left_offset = 1
    else:
        left_offset = 0.5
        
    if BCright.type == "Dirichlet":
        right_offset = 1
    else:
        right_offset = 0.5        

    dx = L /((N-1) + left_offset + right_offset)
    grid = (np.arange(N) + left_offset) * dx
    
    main = -2 * np.ones(N)
    sub = np.ones(N-1)
    sup = np.ones(N-1)
    BCcorr = np.zeros(N)

    if BCleft.type == "Dirichlet":
            BCcorr[0] = BCleft.value / dx**2
    elif BCleft.type == "Neumann":
            main[0] = -1
            BCcorr[0] = -BCleft.value / dx
            
    if BCright.type == "Dirichlet":
        BCcorr[-1] = BCright.value / dx**2
    elif BCright.type == "Neumann":
        main[-1] = -1
        BCcorr[-1] = BCright.value / dx
        
    A = (np.diag(sub, -1) + np.diag(main, 0) + np.diag(sup, 1)) / dx**2
    
    return dx, grid, A, BCcorr

def add_boundaries(grid, u, L, dx, BCleft, BCright):
    if BCleft.type == "Dirichlet":
        u_left = BCleft.value
    else:
        u_left = u[0] - 0.5 * dx * BCleft.value
    
    if BCright.type == "Dirichlet":
        u_right = BCright.value
    else:
        u_right = u[-1] + 0.5 * dx* BCright.value
    
    xx = np.concatenate(([0], grid, [L]))
    uu = np.concatenate(([u_left], u, [u_right]))
    return xx, uu

