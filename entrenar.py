# LSTM a nivel de caracter con el relato de Sherlock Holmes
# le doy 96 letras y tiene que predecir la siguiente de cada una
import json
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from modelo import CharLSTM, cargar_texto

torch.manual_seed(0)
torch.set_num_threads(2)

LARGO = 96
LOTE = 48
PASOS = 2400

texto, letras, a_num, datos, corte = cargar_texto()
ent, val = datos[:corte], datos[corte:]
print(len(texto), "caracteres,", len(letras), "letras distintas")

red = CharLSTM(len(letras))
opt = torch.optim.AdamW(red.parameters(), lr=3e-3, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, PASOS)
loss_fn = nn.CrossEntropyLoss()


def bits(d):
    # perdida en bits por letra (la cross entropy va en nats)
    red.eval()
    with torch.no_grad():
        salida, _ = red(d[:-1][None])
        b = loss_fn(salida[0], d[1:]).item() / math.log(2)
    red.train()
    return b


def escribir(n=200, temp=0.7):
    # genera n letras empezando por "Sherlock Holmes "
    g = torch.Generator().manual_seed(1)
    red.eval()
    frase = "Sherlock Holmes "
    with torch.no_grad():
        salida, estado = red(torch.tensor([[a_num[c] for c in frase]]))
        for _ in range(n):
            p = torch.softmax(salida[0, -1] / temp, 0)
            i = torch.multinomial(p, 1, generator=g).item()
            frase += letras[i]
            salida, estado = red(torch.tensor([[i]]), estado)
    red.train()
    return frase


historial = []
mejor = 99
muestras = open("muestras.txt", "w", encoding="utf-8")
for paso in range(PASOS + 1):
    if paso % 50 == 0:
        t, v = bits(ent[:6000]), bits(val)
        historial.append([paso, t, v])
        if v < mejor:   # me quedo con el que mejor va en validacion
            mejor = v
            torch.save(red.state_dict(), "modelo.pt")
    if paso in (50, 100, 200) or paso % 400 == 0:
        print(paso, "train %.3f" % t, "val %.3f" % v)
        muestras.write("--- paso %d ---\n%s\n\n" % (paso, escribir()))
    if paso == PASOS:
        break
    ix = torch.randint(0, len(ent) - LARGO - 1, (LOTE,))
    x = torch.stack([ent[i:i + LARGO] for i in ix])
    y = torch.stack([ent[i + 1:i + LARGO + 1] for i in ix])
    salida, _ = red(x)
    loss = loss_fn(salida.reshape(-1, len(letras)), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(red.parameters(), 1.0)
    opt.step()
    sched.step()
muestras.close()
print("mejor val: %.3f bits por letra" % mejor)
json.dump(historial, open("perdidas.json", "w"))

pasos = [h[0] for h in historial]
plt.figure(figsize=(7, 4))
plt.plot(pasos, [h[1] for h in historial], "--", label="train")
plt.plot(pasos, [h[2] for h in historial], label="validacion")
plt.ylim(1.5, 5)
plt.xlabel("paso")
plt.ylabel("bits por letra")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("img/curva.png", dpi=120, bbox_inches="tight")
