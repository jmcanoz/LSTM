# PCA de los pesos de la capa de salida: una fila de 160 numeros por letra
# a ver si la red junta las letras que se parecen
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from modelo import cargar_modelo

red, texto, letras, a_num, datos, corte = cargar_modelo()
veces = Counter(texto)
W = red.out.weight.detach().numpy()
W = W / (W ** 2).sum(1, keepdims=True) ** 0.5

# quito las que salen muy poco (no le ha dado tiempo a aprenderlas) y los numeros
usar = [i for i, c in enumerate(letras) if veces[c] >= 8 and c != "\n" and not c.isdigit()]
xy = PCA(2).fit_transform(W[usar])

plt.figure(figsize=(7, 5))
for (x, y), i in zip(xy, usar):
    c = letras[i]
    if c in "aeiouáéíóú":
        color = "tab:orange"
    elif c.islower():
        color = "tab:blue"
    elif c.isupper():
        color = "tab:red"
    else:
        color = "tab:green"
    plt.text(x, y, "_" if c == " " else c, color=color, fontsize=13, ha="center", va="center", family="monospace")
plt.xlim(xy[:, 0].min() - 0.1, xy[:, 0].max() + 0.1)
plt.ylim(xy[:, 1].min() - 0.1, xy[:, 1].max() + 0.1)
plt.title("naranja vocales, azul consonantes, rojo mayusculas, verde signos", fontsize=10)
plt.xticks([])
plt.yticks([])
plt.savefig("img/letras.png", dpi=120, bbox_inches="tight")
