# miro si alguna neurona de la LSTM ha aprendido algo reconocible
# paso el texto letra a letra, guardo el estado de las 320 celdas y busco
# la que mas correlaciona con cosas sencillas (posicion en la palabra, etc)
import math
import numpy as np
import torch
import matplotlib.pyplot as plt
from modelo import cargar_modelo

red, texto, letras, a_num, datos, corte = cargar_modelo()
N = len(datos)

celdas = np.zeros((N, 320), dtype=np.float32)
sorpresa = np.zeros(N)   # bits que le cuesta cada letra
with torch.no_grad():
    estado, antes = None, None
    for i in range(N):
        if antes is not None:
            sorpresa[i] = -torch.log_softmax(antes, 0)[datos[i]].item() / math.log(2)
        salida, estado = red(datos[i].view(1, 1), estado)
        antes = salida[0, 0]
        celdas[i] = estado[1].reshape(-1).numpy()
act = np.tanh(celdas)

# cosas del texto que podria estar siguiendo una neurona
es_letra = np.array([c.isalpha() for c in texto])
pos_palabra = np.zeros(N)
pos_frase = np.zeros(N)
en_raya = np.zeros(N)       # dentro de una acotacion —dijo Holmes—
en_pregunta = np.zeros(N)
k = s = r = q = 0
for i, c in enumerate(texto):
    k = k + 1 if c.isalpha() else 0
    pos_palabra[i] = min(k, 8)
    s = 0 if c in ".!?\n" else s + 1
    pos_frase[i] = np.log1p(s)
    if c == "\n":
        r = q = 0
    if c == "—":
        r = 1 - r
    en_raya[i] = r
    if c == "¿":
        q = 1
    en_pregunta[i] = q
    if c == "?":
        q = 0
fin_palabra = np.r_[es_letra[:-1] & ~es_letra[1:], False].astype(float)

cosas = {"posicion en la palabra": pos_palabra, "ultima letra de la palabra": fin_palabra,
         "avance en la frase": pos_frase, "acotacion entre rayas": en_raya, "pregunta": en_pregunta}


def corr(f, a, b):
    x = act[a:b] - act[a:b].mean(0)
    y = f[a:b] - f[a:b].mean()
    return (x * y[:, None]).sum(0) / (np.sqrt((x ** 2).sum(0) * (y ** 2).sum()) + 1e-9)


# elijo la neurona con el trozo de train y miro si aguanta en validacion
buenas = []
for nombre, f in cosas.items():
    r_train = corr(f, 0, corte)
    j = int(np.argmax(np.abs(r_train)))
    signo = np.sign(r_train[j])
    r_val = corr(f, corte, N)[j] * signo
    print("%-28s neurona %3d   train %.2f   val %.2f" % (nombre, j, abs(r_train[j]), r_val))
    if r_val > 0.4:
        buenas.append((nombre, j, signo, r_val))

pal1 = np.array([es_letra[i] and not es_letra[i - 1] for i in range(corte, N)])
pal2 = np.array([es_letra[i] and es_letra[i - 1] for i in range(corte, N)])
print("sorpresa primera letra de palabra: %.1f bits, resto: %.1f bits" % (sorpresa[corte:][pal1].mean(), sorpresa[corte:][pal2].mean()))

# dibujo un trozo de validacion coloreado por cada neurona buena y por la sorpresa
ini = texto.index("\n", corte) + 1
ANCHO, FILAS = 70, 4
trozo = texto[ini:ini + ANCHO * FILAS].replace("\n", "↵")
paneles = [("neurona %d: %s (r=%.2f)" % (j, nombre, rv), act[ini:ini + ANCHO * FILAS, j] * sg, "BrBG_r", -1, 1)
           for nombre, j, sg, rv in buenas]
paneles.append(("sorpresa (bits)", sorpresa[ini:ini + ANCHO * FILAS], "Oranges", 0, 8))

fig, ejes = plt.subplots(len(paneles), 1, figsize=(10, 1.6 * len(paneles)))
for ax, (titulo, vals, cmap, lo, hi) in zip(ejes, paneles):
    ax.imshow(vals.reshape(FILAS, ANCHO), cmap=cmap, vmin=lo, vmax=hi, aspect="auto", alpha=0.7)
    for i, c in enumerate(trozo):
        ax.text(i % ANCHO, i // ANCHO, c, ha="center", va="center", family="monospace", fontsize=8)
    ax.set_title(titulo, fontsize=10, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig("img/neuronas.png", dpi=120)
