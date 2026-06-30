import numpy as np
import matplotlib.pyplot as plt
import os

def compare():
    dir_serial = "data_burgers"
    dir_mpi    = "data_mpi_burgers"
    dir_opencl = "data_opencl_burgers"
    
    nt = 2000
    nit = 500
    timesteps = range(0, nt, nit)
    
    errors_mpi = []
    errors_ocl = []
    valid_steps = []
    
    print(f"{'Step':<10} | {'L2 Rel (MPI)':<18} | {'L2 Rel (OpenCL)':<18}")
    print("-" * 55)

    for t in timesteps:
        file_s = os.path.join(dir_serial, f"u_matrix_{t:04d}.npy")
        file_m = os.path.join(dir_mpi, f"u_matrix_{t:04d}.npy")
        file_o = os.path.join(dir_opencl, f"u_matrix_{t:04d}.npy")
        
        if not (os.path.exists(file_s) and os.path.exists(file_m) and os.path.exists(file_o)):
            print(f"Salto step {t}: uno o più file non trovati.")
            continue
            
        u_s = np.load(file_s)
        u_m = np.load(file_m)
        u_o = np.load(file_o)
        
        valid_steps.append(t)

        l2_mpi = np.linalg.norm(u_s - u_m) / np.linalg.norm(u_s)
        errors_mpi.append(l2_mpi)

        l2_ocl = np.linalg.norm(u_s - u_o) / np.linalg.norm(u_s)
        errors_ocl.append(l2_ocl)

        print(f"{t:<10} | {l2_mpi:.6e} | {l2_ocl:.6e}")

    if not valid_steps:
        print("Nessun dato trovato da confrontare.")
        return

    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 2)
    plt.plot(valid_steps, errors_mpi, 'o-', label='Serial vs MPI')
    plt.plot(valid_steps, errors_ocl, 's--', label='Serial vs OpenCL')
    plt.yscale('log')
    plt.xlabel('Timestep')
    plt.ylabel('Errore L2 Relativo')
    plt.title("Evoluzione dell'errore")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)

    # 2. Mappa spaziale dell'errore (ultimo step disponibile)
    plt.subplot(1, 2, 1)
    # Confrontiamo l'errore OpenCL come esempio spaziale
    diff_final = u_s - u_o
    plt.imshow(diff_final, origin='lower', cmap='seismic')
    plt.colorbar(label='Diff (Serial - OpenCL)')
    plt.title(f"Errore spaziale OpenCL al passo {valid_steps[-1]}")
    
    plt.tight_layout()
    plt.savefig("confronto_errore_hpc.png")
    print(f"\nAnalisi completata. Grafico salvato in 'confronto_errore_hpc.png'")

if __name__ == "__main__":
    compare()