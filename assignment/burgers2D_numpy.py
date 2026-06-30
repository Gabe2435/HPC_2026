import numpy as np
import matplotlib.pyplot as plt
import os
import time
import shutil

nx, ny = 128, 128          
nu = 0.01
sigma_cfl = 0.1 
nt = 2000
nit = 500        
dx = 2.0 / (nx - 1)
dy = 2.0 / (ny - 1)
dt = sigma_cfl * min(dx**2 / (4 * nu), dx / 2.0)

output_dir = "frames_burgers"
data_dir = "data_burgers"

for d in [output_dir, data_dir]:
    if not os.path.exists(d):
        os.makedirs(d)
    else:
        shutil.rmtree(d)
        os.makedirs(d)

# IC
u = np.ones((ny, nx))
u[int(0.5/dy):int(1.0/dy + 1), int(0.5/dx):int(1.0/dx + 1)] = 2.0

print(f"Inizio simulazione su griglia {nx}x{ny}...")
start_time = time.time()

for n in range(nt):
    un = u.copy()
    
    u[1:-1, 1:-1] = (un[1:-1, 1:-1] -
                     un[1:-1, 1:-1] * dt / dx * (un[1:-1, 1:-1] - un[1:-1, 0:-2]) -
                     un[1:-1, 1:-1] * dt / dy * (un[1:-1, 1:-1] - un[0:-2, 1:-1]) +
                     nu * dt / dx**2 * (un[1:-1, 2:] - 2 * un[1:-1, 1:-1] + un[1:-1, 0:-2]) +
                     nu * dt / dy**2 * (un[2:, 1:-1] - 2 * un[1:-1, 1:-1] + un[0:-2, 1:-1]))

    u[0, :] = 1; u[-1, :] = 1; u[:, 0] = 1; u[:, -1] = 1

    if n % nit == 0:

        plt.figure(figsize=(8, 6))
        plt.imshow(u, extent=[0, 2, 0, 2], origin='lower', cmap='viridis', vmin=1, vmax=2)
        plt.savefig(f"{output_dir}/frame_{n:04d}.png")
        plt.close()
        
        np.save(f"{data_dir}/u_matrix_{n:04d}.npy", u)
        print(f"Step {n}: Frame e Matrice salvati.")

end_time = time.time()
print(f"Completata in {end_time - start_time:.2f} secondi.")