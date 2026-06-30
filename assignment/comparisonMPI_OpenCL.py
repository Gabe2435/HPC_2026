import matplotlib.pyplot as plt
import numpy as np

grid_opencl = [64, 128, 256, 512, 1024]
grid_mpi = [60 , 120, 240, 540]

time_opencl = [0.91, 1.02, 1.09, 1.25, 1.56 ]
time_mpi = [0.56, 2.34, 10.78, 135.14 ]

plt.figure(figsize=(10, 6))

plt.title("Confronto prestazioni OpenCL vs MPI per Burgers 2D", fontsize=16)
plt.xlabel("Dimensione griglia (N x N)", fontsize=14)
plt.ylabel("Tempo di esecuzione (s)", fontsize=14)
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.plot(grid_opencl, time_opencl, 'o-', label='OpenCL', color='blue')
plt.plot(grid_mpi, time_mpi, 's--', label='MPI', color='orange')
plt.xlim(0,1024)
plt.xticks(np.arange(0, 1025, 64))
plt.legend(fontsize=12)

plt.savefig("confronto_opencl_mpi_burgers.png")

