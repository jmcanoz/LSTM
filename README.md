# char-lstm-sherlock

LSTM a nivel de caracter entrenada con Un escándalo en Bohemia, el txt que tenía aquí desde hace años. Lee letra a letra y tiene que adivinar la siguiente, y con eso luego se le puede pedir que escriba.

Son unos 50.000 caracteres nada más, así que no esperaba gran cosa, pero algo aprende.

## entrenar

```
pip install -r requirements.txt
python entrenar.py
```

Unos 4 minutos en CPU. El 90% del texto es para entrenar y el final del relato para validar.

![curva](img/curva.png)

Se queda en 2,26 bits por letra en validación, empezando en 6,3 que es no saber nada con 78 símbolos. En train sigue bajando, así que a partir de cierto punto se lo está aprendiendo de memoria.

Para tener con qué comparar está ngramas.py, que solo cuenta qué letra viene después de las anteriores. Con 4-gramas salen 2,79 bits, la LSTM lo mejora.

## lo que escribe

En muestras.txt está lo que va generando mientras entrena, siempre empezando por Sherlock Holmes:

```
paso 0     !:VÁtc1SBQDéréLQfnDb2YñqUU8jríMwSyraTjbU(qFr52írUñni«aT8b0)?íEn2GG2
paso 50    arus ocelo eo én fn sa eltadar ao yra larcn raríre nieala lo uanle
paso 200   de se caro en misto de el selta estra de corra á canted este un la
paso 800   para casa y qué hon su fotogra me pracoba que estaba ella de una
paso 2400  para su lanto mi fotografía un alma al branda el carte la preute
```

Primero letras al azar, luego pilla los espacios y las sílabas, y al final casi todo son palabras de verdad aunque la frase no diga nada.

Con generar.py se puede cambiar la temperatura:

```
python generar.py 0.3
Sherlock Holmes se precipitado en la casa de la falle para estaba en el carte de la señora estaba en contentar en la cara de estaba en un carallero de la casa de la casa de la calle de la casa de la casa...

python generar.py 1.2
Sherlock Holmes se puede señura á no fuerte que fezo que hientro cara de la evericlemeste del ducumado, usted sin sillón. Halenas, cuando defanca...
```

Con 0.3 se queda en bucle con la casa de la casa y con 1.2 se inventa las palabras.
