# ¿Sabe el sistema cuándo no puede leer?

Leemos cada gráfico 9 veces (temperatura 0.7). Si las lecturas no coinciden, el modelo duda. En lugar
de dar un veredicto igual, el sistema puede decir "no estoy seguro, revísalo a mano" en las
verificaciones más dudosas (`src/abstain.py`). No cambia el modelo ni cuesta más: las 9 lecturas ya
existen.

Dos señales de duda por verificación del benchmark v2, más un control:

- **dispersión**: la mayor dispersión relativa (desvío de las 9 lecturas / valor) entre las celdas que
  usa la verificación;
- **desacuerdo**: la parte de las 9 lecturas cuyo propio veredicto difiere del veredicto de la mediana;
- **al azar**: dejar de lado verificaciones al azar. Una señal sirve solo si le gana a esto.

Se deja de lado el a % más dudoso (a = 0…50) y se mide sobre lo que sí se responde. Datos: 987 gráficos
de DaTikZ test, 11.060 verificaciones de tabla y 11.792 afirmaciones, tolerancia elegida en val.
Figura: `docs/figures/abstain_false_alarms` (nuestro modelo).

"Falsas alarmas" acá = verificaciones sin error marcadas como error. No incluye las respuestas "no
estoy seguro" que el sistema ya daba (por eso es menor que el 49 % / 25 % de `OPEN_MODELS.md`, que sí
las cuenta).

## Resultados (Qwen3-VL-4B + nuestro LoRA)

| Se deja de lado | Tablas, señal dispersión: falsas alarmas / errores detectados | Afirmaciones, señal desacuerdo: falsas alarmas / errores detectados |
|---|---|---|
| 0 % | 40 % / 86 % | 10 % / 82 % |
| 10 % | 35 % / 84 % | 8 % / 85 % |
| 20 % | **30 % / 83 %** | **6 % / 86 %** |
| 30 % | 22 % / 81 % | 5 % / 86 % |
| 50 % | 12 % / 79 % | 5 % / 86 % |
| Al azar, 20 % | 39 % / 86 % | 10 % / 82 % |

- **Dejando de lado el 20 % más dudoso, las falsas alarmas en tablas bajan de 40 % a 30 %** y casi no se
  pierden errores (86 → 83 %). Con 30 % bajan a 22 %. Al azar no cambia nada (39 %): la señal es real.
- **En afirmaciones, la señal que sirve es el desacuerdo**: con 20 % de lado, las falsas alarmas bajan de
  10 % a 6 % y además se detectan más errores (82 → 86 %).

## El hallazgo: en tablas, el modelo se equivoca con seguridad

En tablas, el **desacuerdo no sirve** (las falsas alarmas incluso suben: 40 → 41 %). Las 9 lecturas
dan el mismo veredicto equivocado: el error es **sistemático**, no ruido. Coincide con
`READING_ERRORS.md`: un tercio de las falsas alarmas son series confundidas o x corridos, y si el modelo
asigna mal la leyenda lo hace las 9 veces. Leer más veces no arregla eso; hay que cambiar cómo se lee.

Lo que sí delata el error es la **dispersión de los valores**: aunque el veredicto se repita, los
números leídos varían más en los puntos difíciles (líneas sin números escritos).

## La adaptación también mejora la duda

| Modelo | Tablas: balanceado con 0 % → 30 % de lado (dispersión) | Afirmaciones: balanceado con 0 % → 30 % de lado (desacuerdo) |
|---|---|---|
| **Qwen3-VL-4B + nuestro LoRA** | 0.682 → **0.732** | 0.788 → **0.838** |
| Qwen3-VL-8B | 0.620 → 0.657 | 0.727 → 0.743 |
| Qwen3-VL-4B base | 0.571 → 0.590 | 0.675 → 0.700 |

En los modelos base, abstenerse baja las falsas alarmas pero se pierden muchos errores (el 4B base pasa
de detectar 79 % a 70 % con 30 % de lado). En el nuestro la duda está mejor ubicada: se pierde poco.

## Qué significa en la práctica

Un revisor puede elegir: con el 20–30 % de los gráficos marcados como "revisar a mano", el resto sale
con muchas menos falsas alarmas. La duda sale gratis de leer varias veces con un modelo local; con un
modelo por API costaría 9 veces más.

## Límites

- Solo 9 lecturas por gráfico; la dispersión es ruidosa en gráficos con pocas celdas.
- Las dos señales se eligieron y se miden en el mismo test; no se ajustó nada en él (no hay umbral que
  elegir: se reporta la curva entera), pero una señal combinada habría que elegirla en val.

Resultados por modelo: `abstain_json/`.
