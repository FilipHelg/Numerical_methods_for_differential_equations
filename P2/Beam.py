import numpy as np
import matplotlib.pyplot as plt
from FDMd2dx2 import FDMd2dx2, Dirichlet, add_boundaries



L = 10    
E = 1.9* 10**11             
q_val = -50 * 10**3          
N = 999                 

def I_func(x):
    return 10**-3 * (3 - 2 * np.cos(np.pi * x / L)**12) # given

bc_left = Dirichlet(0)
bc_right = Dirichlet(0)

dx, grid, A, BCcorr = FDMd2dx2(L, bc_left, bc_right, N)

q = q_val * np.ones(N)
M = np.linalg.solve(A, q - BCcorr)

rhs_u = M / (E * I_func(grid))
u = np.linalg.solve(A, rhs_u - BCcorr)

mid_index = N // 2
print("Midpoint x =", grid[mid_index], "m")
print(f"Midpoint deflection u(L/2) = {u[mid_index]:.8g} m")
print(f"Midpoint deflection u(L/2) = {u[mid_index] * 1000:.8g} mm")

xx, uu = add_boundaries(grid, u, L, dx, bc_left, bc_right)

# plotten
plt.figure()
plt.plot(xx, uu * 1000)
plt.xlabel("x")
plt.ylabel("deflection u (mm)")
plt.title(f"beam deflection N ={N}")
plt.grid(True)
plt.show()