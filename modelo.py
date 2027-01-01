import torch
import torch.nn as nn


class CharLSTM(nn.Module):
    # embedding -> LSTM de 2 capas -> capa lineal que da la siguiente letra
    def __init__(self, n_letras, emb=48, ocultas=160, capas=2, dropout=0.35):
        super().__init__()
        self.emb = nn.Embedding(n_letras, emb)
        self.lstm = nn.LSTM(emb, ocultas, capas, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(ocultas, n_letras)

    def forward(self, x, estado=None):
        x = self.drop(self.emb(x))
        salida, estado = self.lstm(x, estado)
        return self.out(self.drop(salida)), estado


def cargar_texto():
    texto = open("sherlock_holmes.txt", encoding="utf-8").read()
    letras = sorted(set(texto))
    a_num = {c: i for i, c in enumerate(letras)}
    datos = torch.tensor([a_num[c] for c in texto])
    corte = int(len(datos) * 0.9)   # 90% para entrenar, el final para validar
    return texto, letras, a_num, datos, corte


def cargar_modelo():
    texto, letras, a_num, datos, corte = cargar_texto()
    red = CharLSTM(len(letras))
    red.load_state_dict(torch.load("modelo.pt"))
    red.eval()
    return red, texto, letras, a_num, datos, corte
