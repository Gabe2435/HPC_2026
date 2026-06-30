import numpy as np
import time

nx, ny = 100, 100
dx = 2.0 / (nx - 1)
dy = 2.0 / (ny - 1)
nu = 0.05
c = 0.5

dt = 0.25 * min(dx**2 / (4 * nu), dx / c)

nt=500

x = np.linspace(0, 2, nx)
y = np.linspace(0, 2, ny)
X, Y = np.meshgrid(x, y)

x0, y0 = 0.5, 0.5
sigma = 0.1
u = np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2))

for n in range(nt):
    un = u.copy()
    u[1:-1, 1:-1] = (un[1:-1, 1:-1] -
                     c * dt / dx * (un[1:-1, 1:-1] - un[1:-1, 0:-2]) -
                     c * dt / dy * (un[1:-1, 1:-1] - un[0:-2, 1:-1]) +
                     nu * dt / dx**2 * (un[1:-1, 2:] - 2 * un[1:-1, 1:-1] + un[1:-1, 0:-2]) +
                     nu * dt / dy**2 * (un[2:, 1:-1] - 2 * un[1:-1, 1:-1] + un[0:-2, 1:-1]))
    
    u[0, :], u[-1, :], u[:, 0], u[:, -1] = 0, 0, 0, 0

t_final = nt * dt
xf, yf = x0 + c * t_final, y0 + c * t_final
sigma_f = np.sqrt(sigma**2 + 2 * nu * t_final)
u_ana = (sigma**2 / sigma_f**2) * np.exp(-((X - xf)**2 + (Y - yf)**2) / (2 * sigma_f**2))

error_l2 = np.sqrt(np.sum((u - u_ana)**2) / np.sum(u_ana**2))
print(f"Errore relativo L2 dopo {nt} step: {error_l2:.6e}")