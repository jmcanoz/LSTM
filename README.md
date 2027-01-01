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

## qué hay dentro

Esto era lo que más curiosidad me daba. neuronas.py pasa el texto letra a letra, guarda las 320 celdas de la LSTM y busca si alguna sigue algo reconocible. La neurona la elijo con la parte de train y luego miro si la correlación aguanta en validación:

```
posicion en la palabra       neurona 197   train 0.71   val 0.71
ultima letra de la palabra   neurona 207   train 0.59   val 0.59
avance en la frase           neurona 271   train 0.63   val 0.68
acotacion entre rayas        neurona  93   train 0.11   val 0.06
pregunta                     neurona 224   train 0.15   val 0.13
```

Las tres primeras sí. Hay una neurona que básicamente cuenta por qué letra de la palabra va, sin que nadie le haya dicho qué es una palabra. Las dos últimas no salen, no hay ninguna que se entere de los diálogos ni de las preguntas.

![neuronas](img/neuronas.png)

Marrón es activación positiva y verde negativa. El texto es de validación.

El último panel es la sorpresa, lo que le cuesta cada letra. La primera de cada palabra le cuesta 4,1 bits de media y el resto 2,0, que tiene sentido porque una vez empezada la palabra es más fácil seguir.

En letras.py hay un PCA de los pesos de la capa de salida. Separa sola las mayúsculas, los signos y las minúsculas:

![letras](img/letras.png)

## personajes

Esto ya no tiene que ver con la red. personajes.py cuenta quién aparece cerca de quién, en ventanas de 400 caracteres, y en qué parte del relato:

![personajes](img/personajes.png)

![menciones](img/menciones.png)

Lo más fuerte es Holmes con el rey. Watson casi no sale porque es el que narra.

## cosas pendientes

- probar con más texto, todas las aventuras. Con un solo relato memoriza enseguida
- un GRU o un transformer pequeño para comparar
- mirar más neuronas, solo he buscado cinco cosas
