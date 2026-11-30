import numpy as np
import scipy as sp
import scipy.linalg as spl
import scipy.sparse as sparse
import scipy.sparse.linalg
import matplotlib.pyplot as plt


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


###### TESTS #####

#hom y(x) = sin(pi*x)
def y_hom(x):
    return np.sin(np.pi * x)

def f_hom(x):
    return -(np.pi**2) * np.sin(np.pi * x)

#nonhom y(x) = e^x * cos(2x)
def y_nonhom(x):
    return np.exp(x) * np.cos(2 * x)

def dy_nonhom(x):
    return np.exp(x) * (np.cos(2 * x) - 2 * np.sin(2 * x))

def f_nonhom(x):
    return np.exp(x) * (-3 * np.cos(2 * x) - 4 * np.sin(2 * x))


# hom D+D
L1 = 1.0
bc_l1 = Dirichlet(0)
bc_r1 = Dirichlet(0)
dx1, grid1, A1, BCcorr1 = FDMd2dx2(L1, bc_l1, bc_r1, N=40)
u1 = np.linalg.solve(A1, f_hom(grid1) - BCcorr1)
xx1, uu1 = add_boundaries(grid1, u1, L1, dx1, bc_l1, bc_r1)

plt.figure()
x_plot = np.linspace(0, L1, 200)
plt.plot(x_plot, y_hom(x_plot))
plt.plot(xx1, uu1, "o")
plt.xlabel("x")
plt.ylabel("y(x)")
plt.title("hom dirichlet + dirichlet y(x) =sin(pi*x)")
plt.grid(True)
plt.show()

# nonhom D+N
L2 = 2.0
bc_l2 = Dirichlet(y_nonhom(0.0))
bc_r2 = Neumann(dy_nonhom(L2))
dx2, grid2, A2, BCcorr2 = FDMd2dx2(L2, bc_l2, bc_r2, N=40)
u2 = np.linalg.solve(A2, f_nonhom(grid2) - BCcorr2)
xx2, uu2 = add_boundaries(grid2, u2, L2, dx2, bc_l2, bc_r2)

plt.figure()
x_plot = np.linspace(0, L2, 200)
plt.plot(x_plot, y_nonhom(x_plot))
plt.plot(xx2, uu2, "o")
plt.xlabel("x")
plt.ylabel("y(x)")
plt.title("nonhom dirichlet + neumanny y(x) =e^x * cos(2x)")
plt.grid(True)
plt.show()

### 2.3 conv ###

N_list = [20, 40, 80, 160, 320, 640, 1280]
dx_hom = []
err_hom = []
dx_dd = []
err_dd = []
dx_dn = []
err_dn = []

for N in N_list:
    #hom d+d
    dx, grid, A, BCcorr = FDMd2dx2(1, Dirichlet(0), Dirichlet(0), N)
    u = np.linalg.solve(A, f_hom(grid) - BCcorr)
    err = np.sqrt(np.mean((u - y_hom(grid))**2))
    dx_hom.append(dx)
    err_hom.append(err)

    #nonhom d+d
    dx, grid, A, BCcorr = FDMd2dx2(2, Dirichlet(y_nonhom(0)), Dirichlet(y_nonhom(2)), N)
    u = np.linalg.solve(A, f_nonhom(grid) - BCcorr)
    err = np.sqrt(np.mean((u - y_nonhom(grid))**2))
    dx_dd.append(dx)
    err_dd.append(err)

    #nonhom d+n
    dx, grid, A, BCcorr = FDMd2dx2(2, Dirichlet(y_nonhom(0)), Neumann(dy_nonhom(2)), N)
    u = np.linalg.solve(A, f_nonhom(grid) - BCcorr)
    err = np.sqrt(np.mean((u - y_nonhom(grid))**2))
    dx_dn.append(dx)
    err_dn.append(err)

dx_hom = np.array(dx_hom)
dx_dd = np.array(dx_dd)
dx_dn = np.array(dx_dn)

plt.figure()
plt.loglog(dx_hom, err_hom, "o-", label="hom d+d")
plt.loglog(dx_dd, err_dd, "o-", label = "nonhom d+d")
plt.loglog(dx_dn, err_dn, "o-", label = "nonhom d+n")
plt.loglog(dx_hom, dx_hom**2, label="ref")
plt.xlabel("dx")
plt.ylabel("error")
plt.title("konvergens av lösare")
plt.legend()
plt.grid(True)

plt.show()