import pyopencl as cl
import numpy as np
import matplotlib.pyplot as plt
import os
import shutil
import time

os.environ['PYOPENCL_CTX'] = '0'

# Parametri
nx, ny = 512, 512
nu = np.float32(0.01)
sigma_cfl = 0.1
nt = 20000
nit = 500

dx = np.float32(2.0 / (nx - 1))
dy = np.float32(2.0 / (ny - 1))
dt = np.float32(sigma_cfl * min(dx**2 / (4 * nu), dx / 2.0))

# Inizializzazione
u_host = np.ones((ny, nx), dtype=np.float32)
u_host[int(0.5/dy):int(1.0/dy + 1), int(0.5/dx):int(1.0/dx + 1)] = 2.0

ctx = cl.create_some_context()
queue = cl.CommandQueue(ctx)

mf = cl.mem_flags
u_buf  = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=u_host)
un_buf = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=u_host)

kernel_code = """
__kernel void burgers_lmem(
    __global const float *u,
    __global float *un,
    const float dx, const float dy, const float dt, const float nu,
    const int nx, const int ny)
{
    // Dimensioni del tile locale (definite dal comando di lancio)
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int lw = get_local_size(0);
    int lh = get_local_size(1);

    // Indici globali
    int j = get_global_id(0); 
    int i = get_global_id(1);

    // Definizione memoria locale con bordo
    // Dimensione: (lw + 2) * (lh + 2)
    __local float tile[(8 + 2) * (8 + 2)]; 

    #define TILE(Y, X) tile[((Y) + 1) * (lw + 2) + ((X) + 1)]

    if (i < ny && j < nx) {
        TILE(ly, lx) = u[i * nx + j];
    } else {
        TILE(ly, lx) = 1.0f;
    }

    // 2. Caricamento dei bordi 
    if (lx == 0)          TILE(ly, -1) = (j > 0) ? u[i * nx + (j - 1)] : 1.0f;
    if (lx == lw - 1)     TILE(ly, lw) = (j < nx - 1) ? u[i * nx + (j + 1)] : 1.0f;
    
    if (ly == 0)          TILE(-1, lx) = (i > 0) ? u[(i - 1) * nx + j] : 1.0f;
    if (ly == lh - 1)     TILE(lh, lx) = (i < ny - 1) ? u[(i + 1) * nx + j] : 1.0f;

    barrier(CLK_LOCAL_MEM_FENCE);

    // 3. Calcolo (solo per i punti interni del dominio globale)
    if (i > 0 && i < ny - 1 && j > 0 && j < nx - 1) {
        float uij = TILE(ly, lx);
        float u_left  = TILE(ly, lx - 1);
        float u_right = TILE(ly, lx + 1);
        float u_up    = TILE(ly - 1, lx);
        float u_down  = TILE(ly + 1, lx);

        un[i * nx + j] = uij 
            - uij * (dt / dx) * (uij - u_left) 
            - uij * (dt / dy) * (uij - u_up)
            + nu * (dt / (dx * dx)) * (u_right - 2 * uij + u_left)
            + nu * (dt / (dy * dy)) * (u_down - 2 * uij + u_up);
    } 
    else if (i < ny && j < nx) {
        un[i * nx + j] = 1.0f;
    }
}
"""

prg = cl.Program(ctx, kernel_code).build()

# Cartelle output
output_dir = "frames_opencl_burgers_lmem"
if os.path.exists(output_dir): shutil.rmtree(output_dir)
os.makedirs(output_dir)

local_size = (8, 8)
global_size = (
    int(np.ceil(nx / local_size[0]) * local_size[0]),
    int(np.ceil(ny / local_size[1]) * local_size[1])
)

print(f"Simulazione con Local Memory su {ctx.devices[0].name}...")
start = time.time()

j_frame = 0
for n in range(nt):
    prg.burgers_lmem(queue, global_size, local_size, 
                    u_buf, un_buf, 
                    dx, dy, dt, nu, np.int32(nx), np.int32(ny))
    
    u_buf, un_buf = un_buf, u_buf

    if n % nit == 0:
        cl.enqueue_copy(queue, u_host, u_buf)
        plt.imshow(u_host, extent=[0,2,0,2], origin='lower', cmap='viridis', vmin=1, vmax=2)
        plt.title(f"Step {n}")
        plt.savefig(f"{output_dir}/frame_{j_frame}.png")
        plt.close()
        j_frame += 1
        print(f"Step {n} salvato")

queue.finish()
print(f"Completata in {time.time() - start:.2f} s")