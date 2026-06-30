import subprocess
import time
import matplotlib.pyplot as plt
import numpy as np


procs = [1, 2, 3, 4, 5, 6] 
times = [13.39,7.95,5.50,4,3.28,2.99]

times = np.array(times)
speedup = times[0] / times
efficiency = speedup / np.array(procs)

plt.figure(figsize=(10, 5))

'''
# Plot Speedup
#plt.subplot(1, 2, 1)
plt.plot(procs, speedup, 'o-', label='Speedup Misurato')
plt.plot(procs, procs, '--k', label='Speedup Ideale')
plt.xlabel('Numero di Processori')
plt.ylabel('Speedup')
plt.legend()
plt.grid(True)
'''
'''
# Plot Efficienza
#plt.subplot(1, 2, 2)
plt.plot(procs, efficiency, 's-g', label='Efficienza')
plt.axhline(y=1.0, color='k', linestyle='--')
plt.xlabel('Numero di Processori')
plt.ylabel('Efficienza')
plt.ylim(0, 1.1)
plt.grid(True)
'''

'''
#Plot tempi
plt.plot(procs, times, 'o-r', label='Tempo di Esecuzione')
plt.xlabel('Numero di Processori')
plt.ylabel('Tempo (s)')
plt.legend()
plt.grid(True)
plt.xlim(0.5, max(procs)+0.5)
plt.ylim(0, max(times)+1)
'''

plt.tight_layout()
plt.savefig("hpc_performance.png")
plt.show()
