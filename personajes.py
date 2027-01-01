# esto ya no usa la red: quien aparece cerca de quien en el relato
import re
from collections import Counter
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt

texto = open("sherlock_holmes.txt", encoding="utf-8").read().lower()

nombres = {
    "Holmes": r"\b(holmes|sherlock)\b",
    "Watson": r"\bwatson\b",
    "Irene Adler": r"\b(irene|adler)\b",
    "el rey": r"\b(rey|majestad|kramm)\b",
    "Godfrey Norton": r"\b(godfrey|norton)\b",
    "la fotografía": r"\b(fotografía|retrato)\b",
    "Briony Lodge": r"\bbri[oa]ny\b",   # en el txt viene escrito de las dos formas
    "Baker Street": r"\bbaker\b",
    "Bohemia": r"\bbohemia\b",
    "el cochero": r"\bcocheros?\b",
    "la iglesia": r"\b(iglesia|santa mónica)\b",
}
donde = {n: [m.start() for m in re.finditer(p, texto)] for n, p in nombres.items()}
for n in donde:
    print(n, len(donde[n]))

# cuento parejas que salen en la misma ventana de 400 caracteres
juntos = Counter()
for a in range(0, len(texto), 200):
    hay = sorted(n for n in donde if any(a <= p < a + 400 for p in donde[n]))
    juntos.update(combinations(hay, 2))
print(juntos.most_common(5))

# grafo: Holmes en el centro y el resto en circulo
resto = [n for n in nombres if n != "Holmes"]
pos = {"Holmes": (0, 0)}
for i, n in enumerate(resto):
    ang = 2 * np.pi * i / len(resto)
    pos[n] = (1.5 * np.cos(ang), np.sin(ang))

plt.figure(figsize=(8, 5.5))
for (a, b), w in juntos.items():
    if w >= 2:
        plt.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color="gray", lw=w / 3, alpha=0.5)
for n, (x, y) in pos.items():
    plt.scatter(x, y, s=30 * len(donde[n]), color="tab:orange", zorder=3)
    plt.text(x, y + 0.13, n, ha="center", zorder=4)
plt.axis("off")
plt.savefig("img/personajes.png", dpi=120, bbox_inches="tight")

# y en que parte del relato sale cada uno
plt.figure(figsize=(8, 3.5))
for i, n in enumerate(nombres):
    plt.plot(100 * np.array(donde[n]) / len(texto), [i] * len(donde[n]), "|", ms=12, color="tab:blue")
plt.yticks(range(len(nombres)), list(nombres))
plt.gca().invert_yaxis()
plt.xlabel("% del relato")
plt.savefig("img/menciones.png", dpi=120, bbox_inches="tight")
