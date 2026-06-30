import time
from mpi4py import MPI
import numpy as np
import matplotlib.pyplot as plt
import shutil
import os

t0 = time.time()
def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    Nx, Ny = 480, 480
    nu = 0.01
    sigma_cfl = 0.1 
    Nt = 2000
    nit = 50000 

    dx = 2.0 / (Nx - 1)
    dy = 2.0 / (Ny - 1)
    dt = sigma_cfl * min(dx**2 / (4 * nu), dx / 2.0)

    # Solo Rank 0 crea le cartelle
    output_dir = "frames_mpi_burgers"
    data_dir = "data_mpi_burgers"
    if rank == 0:
        for d in [output_dir, data_dir]:
            if not os.path.exists(d):
                os.makedirs(d)
            else:
                shutil.rmtree(d)
                os.makedirs(d)

# --- INITIAL CONDITION ---
    if rank == 0:
        u_global = np.ones((Ny, Nx))
        u_global[int(0.5/dy):int(1.0/dy + 1), int(0.5/dx):int(1.0/dx + 1)] = 2.0
        chunks = np.array_split(u_global, size, axis=0)  # suddivide lungo y
    else:
        chunks = None

    local_inner = comm.scatter(chunks, root=0)
    rows_loc, cols = local_inner.shape
    u = np.ones((rows_loc + 2, cols))
    u[1:-1,:] = local_inner
    u_new = np.ones_like(u)

    cx, cy = dt / dx, dt / dy
    cdx, cdy = nu * dt / dx**2, nu * dt / dy**2

    comm.Barrier()

    for n in range(Nt):
        '''
        if rank > 0:
            comm.Sendrecv(u[1, 1:-1], dest=rank-1, sendtag=0, recvbuf=u[0, 1:-1], source=rank-1, recvtag=1)
        if rank < size - 1:
            comm.Sendrecv(u[-2, 1:-1], dest=rank+1, sendtag=1, recvbuf=u[-1, 1:-1], source=rank+1, recvtag=0)
        '''

        if rank % 2 == 0:
            if rank > 0:
                comm.Send(u[1,:], dest=rank-1, tag=10)
                comm.Recv(u[0,:], source=rank-1, tag=11)
        else:
            if rank < size - 1:
                comm.Recv(u[-1,:], source=rank+1, tag=10)
                comm.Send(u[-2,:], dest=rank+1, tag=11)

        if rank % 2 == 0:
            if rank < size - 1:
                comm.Send(u[-2,:], dest=rank+1, tag=20)
                comm.Recv(u[-1,:], source=rank+1, tag=21)
        else:
            if rank > 0:
                comm.Recv(u[0,:], source=rank-1, tag=20)
                comm.Send(u[1,:], dest=rank-1, tag=21)

        uc = u[1:-1,1:-1]
        uw, ue = u[1:-1, :-2], u[1:-1, 2:]
        un, us = u[:-2, 1:-1], u[2:, 1:-1]

        u_new[1:-1, 1:-1] = (uc - uc * cx * (uc - uw) - uc * cy * (uc - un) + 
                             cdx * (ue - 2*uc + uw) + cdy * (us - 2*uc + un))
        
        u_new[:, 0] = 1.0
        u_new[:, -1] = 1.0

        if rank == 0: u_new[1, :] = 1.0
        if rank == size - 1: u_new[-2, :] = 1.0
        
        u[:] = u_new[:]

        if n % nit == 0:
            res = comm.gather(u[1:-1,:], root=0)
            if rank == 0:
                full_u = np.vstack(res)
                plt.figure(figsize=(6, 5))
                plt.imshow(full_u, extent=[0, 2, 0, 2], origin='lower', cmap='viridis', vmin=1, vmax=2)
                plt.savefig(f"{output_dir}/frame_{n:04d}.png")
                plt.close()
                np.save(f"{data_dir}/u_matrix_{n:04d}.npy", full_u)

    comm.Barrier()
    t1 = time.time()
    if rank == 0: print(f"Completato in {t1-t0:.2f}s.")

if __name__ == "__main__":
    main()