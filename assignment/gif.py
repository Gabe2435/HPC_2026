import imageio.v2 as imageio
import glob
import os
import re

def natural_sort(l): 
    convert = lambda text: int(text) if text.isdigit() else text.lower() 
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)] 
    return sorted(l, key=alphanum_key)

cartella_immagini = 'C:/Users/gabri/Documents/Magistrale/HPC/codici/frames_opencl_burgers'
nome_output = 'simulazione_burgers.gif'
fps_desiderati = 10

files = glob.glob(os.path.join(cartella_immagini, "*.png"))
files = natural_sort(files) 

if not files:
    print("Nessuna immagine trovata!")
else:
    print("Inizio creazione GIF con ordinamento corretto...")
    with imageio.get_writer(nome_output, mode='I', fps=fps_desiderati) as writer:
        for filename in files:
            immagine = imageio.imread(filename)
            writer.append_data(immagine)
            print(f"Aggiunto correttamente: {os.path.basename(filename)}")

    print(f"\nSuccesso! GIF salvata come: {nome_output}")