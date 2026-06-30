import pyopencl as cl
import numpy as np
import matplotlib.pyplot as plt

import os
os.environ['PYOPENCL_CTX'] = '0'

import shutil
import time
start = time.time()
# Parametri
nx, ny = 128, 128
nu = np.float32(0.01)
sigma_cfl = 0.1
nt = 2000
nit = 500

dx = np.float32(2.0 / (nx - 1))
dy = np.float32(2.0 / (ny - 1))
dt = np.float32(sigma_cfl * min(dx**2 / (4 * nu), dx / 2.0))

# IC
u_host = np.ones((ny, nx), dtype=np.float32)
u_host[int(0.5/dy):int(1.0/dy + 1), int(0.5/dx):int(1.0/dx + 1)] = 2.0

ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)

mf = cl.mem_flags
u_buf  = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=u_host)
un_buf = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=u_host)

kernel_code = """
__kernel void burgers(
    __global const float *u,
    __global float *un,
    const float dx, const float dy, const float dt, const float nu,
    const int nx, const int ny)
{
    int j = get_global_id(0); 
    int i = get_global_id(1); 

    if (i > 0 && i < ny-1 && j > 0 && j < nx-1) {
        int idx = i * nx + j;
        
        float uij = u[idx];
        float u_left = u[idx - 1];
        float u_right = u[idx + 1];
        float u_up = u[idx - nx];
        float u_down = u[idx + nx];

        un[idx] = uij 
            - uij * (dt / dx) * (uij - u_left) 
            - uij * (dt / dy) * (uij - u_up)
            + nu * (dt / (dx * dx)) * (u_right - 2 * uij + u_left)
            + nu * (dt / (dy * dy)) * (u_down - 2 * uij + u_up);
    } 
    // Condizioni al contorno (dirichlet u=1)
    else if (i < ny && j < nx) {
        un[i * nx + j] = 1.0f;
    }
}
"""

prg = cl.Program(ctx, kernel_code).build()

output_dir = "frames_opencl_burgers"
data_dir = "data_opencl_burgers"

for d in [output_dir, data_dir]:
    if not os.path.exists(d):
        os.makedirs(d)
    else:
        shutil.rmtree(d)
        os.makedirs(d)

local_size = (8, 8)
global_size = (
    int(np.ceil(nx / local_size[0]) * local_size[0]),
    int(np.ceil(ny / local_size[1]) * local_size[1])
)

print(f"Inizio simulazione su {ctx.devices[0].name}...")

j=0

for n in range(nt):
    
    prg.burgers(queue, global_size, local_size, 
                u_buf, un_buf, 
                dx, dy, dt, nu, np.int32(nx), np.int32(ny))
    
    # SWAP dei buffer
    u_buf, un_buf = un_buf, u_buf

    if n % nit == 0:
        cl.enqueue_copy(queue, u_host, u_buf)
        plt.imshow(u_host, extent=[0,2,0,2], origin='lower', cmap='viridis', vmin=1, vmax=2)
        plt.colorbar()
        plt.title(f"Step {n}")
        plt.savefig(f"frames_opencl_burgers/frame_{j}.png")
        plt.close()
        j+=1
        np.save(f"data_opencl_burgers/u_matrix_{n:04d}.npy", u_host)
        print(f"Step {n} completato")

queue.finish()
print(f"Completata in {time.time() - start:.2f} s")