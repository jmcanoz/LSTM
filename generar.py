# genera texto con el modelo ya entrenado
# uso: python generar.py 0.7 "Holmes "
import sys
import torch
from modelo import cargar_modelo

temp = float(sys.argv[1]) if len(sys.argv) > 1 else 0.7
frase = sys.argv[2] if len(sys.argv) > 2 else "Sherlock Holmes "

red, texto, letras, a_num, datos, corte = cargar_modelo()
torch.manual_seed(3)
with torch.no_grad():
    salida, estado = red(torch.tensor([[a_num[c] for c in frase]]))
    for _ in range(400):
        p = torch.softmax(salida[0, -1] / temp, 0)   # temperatura baja = va a lo seguro
        i = torch.multinomial(p, 1).item()
        frase += letras[i]
        salida, estado = red(torch.tensor([[i]]), estado)
print(frase)
