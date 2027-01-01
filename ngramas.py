# para tener algo con que comparar: modelos de n-gramas de letras
# cuentan que letra viene despues de las n-1 anteriores, sin red ni nada
import math
from collections import Counter, defaultdict
from modelo import cargar_texto

texto, letras, a_num, datos, corte = cargar_texto()
V = len(letras)

for n in (1, 2, 3, 4):
    cuentas = defaultdict(Counter)
    for i in range(corte):
        cuentas[texto[max(0, i - n + 1):i]][texto[i]] += 1
    mejor = 99
    for k in (0.01, 0.05, 0.2, 1):   # suavizado, pruebo varios
        total = 0
        for i in range(corte, len(texto)):
            c = cuentas.get(texto[i - n + 1:i] if n > 1 else "", {})
            p = (c.get(texto[i], 0) + k) / (sum(c.values()) + k * V)
            total -= math.log2(p)
        mejor = min(mejor, total / (len(texto) - corte))
    print("%d-gramas: %.2f bits por letra" % (n, mejor))
