# LSTM a nivel de caracter con el relato de Sherlock Holmes
# le doy 96 letras y tiene que predecir la siguiente de cada una
import math
import torch
import torch.nn as nn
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


for paso in range(PASOS + 1):
    if paso % 200 == 0:
        print(paso, "train %.3f" % bits(ent[:6000]), "val %.3f" % bits(val))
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

torch.save(red.state_dict(), "modelo.pt")
