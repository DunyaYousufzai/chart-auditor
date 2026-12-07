# ¿Por qué falla la lectura?

El oráculo (`ORACLE.md`) mostró que el 96 % de los errores del sistema vienen de la lectura. Acá miramos
dentro de la lectura: para cada celda real de cada gráfico, qué hizo el lector con ella
(`src/reading_errors.py`). Mismos 987 gráficos de DaTikZ test (13.831 celdas), mismos lectores que en
`OPEN_MODELS.md`. Figuras: `docs/figures/` (PNG y PDF).

| Tipo | Qué es |
|---|---|
| correcto | dentro del 5 % |
| impreciso | el punto correcto, leído con 5–15 % de error |
| muy lejos | más de 15 % de error, sin otro patrón |
| serie equivocada | coincide con el valor de otra serie en el mismo x (leyenda o colores confundidos) |
| x corrido | coincide con el valor de la misma serie en otro x |
| potencia de diez | ×10, /1000…: multiplicador del eje o decimal mal leído |
| fila o serie no escrita | el lector no escribió ese x o esa serie |

Las diferencias usan la misma regla que el checker: |leído − real| / máx(|real|, 5 % del mayor valor).

## 1. Qué pasa con las celdas (`reading_errors_by_model`)

| Lector | Correcto | Impreciso | Muy lejos | Serie / x equivocados | Potencia de diez o ilegible | No escrito |
|---|---|---|---|---|---|---|
| **Qwen3-VL-4B + nuestro LoRA** | **65.4 %** | 3.6 % | 4.5 % | 6.6 % | 1.4 % | 18.5 % |
| Qwen3-VL-8B | 56.5 % | 4.5 % | 6.0 % | 8.0 % | 1.0 % | 24.0 % |
| Qwen3-VL-4B | 50.6 % | 4.5 % | 6.6 % | 9.1 % | 0.9 % | 28.4 % |
| Qwen3-VL-2B | 37.3 % | 5.0 % | 9.8 % | 11.6 % | 0.8 % | 35.5 % |
| DePlot | 40.0 % | 2.3 % | 5.5 % | 6.2 % | 1.6 % | 44.4 % |
| ChartGemma | 24.0 % | 3.7 % | 11.0 % | 10.3 % | 5.2 % | 45.7 % |
| UniChart | 20.4 % | 1.5 % | 9.0 % | 8.9 % | 26.3 % | 33.9 % |

- **La pérdida más grande no es leer mal un valor, es no escribirlo.** El 18.5 % de las celdas no
  aparecen en la lectura de nuestro modelo (28 % en el base). Pasa sobre todo en líneas con muchos
  puntos: con 11–20 puntos por serie, 26 % de las celdas no se escriben (35 % en el base). El modelo
  resume la curva en los x de los ticks en lugar de escribir cada punto. No genera falsas alarmas (el
  checker solo compara lo que encuentra) pero deja celdas sin verificar.
- **El LoRA mejoró sobre todo la estructura**: menos filas y series sin escribir (28.4 → 18.5 %), menos
  series o x equivocados (9.1 → 6.6 %), menos valores muy lejos (6.6 → 4.5 %). La precisión fina
  (impreciso) casi no cambió (4.5 → 3.6 %).
- El LoRA aumentó los errores de potencia de diez (0.4 → 1.3 %), probablemente por multiplicadores de
  eje (×10³) que en los datos de entrenamiento se escribían de otra forma. Son pocos pero fáciles de
  atacar.

## 2. Qué causa las falsas alarmas (`false_alarm_causes`)

Si la tabla del paper es exactamente la del gráfico, todo lo que el checker marca (tolerancia 5 %) es
falsa alarma. Cada una se atribuye al tipo de error más común entre sus celdas marcadas.

| Causa principal | Nuestro LoRA (384 falsas alarmas) | Qwen base (437) |
|---|---|---|
| Impreciso (5–15 %) | 33 % (128) | 29 % (126) |
| Muy lejos (> 15 %) | 26 % (98) | 32 % (140) |
| Serie equivocada | 23 % (88) | 18 % (79) |
| x corrido | 13 % (51) | 19 % (83) |
| Potencia de diez | 4 % (16) | 1 % (6) |

- **Dos tercios de las falsas alarmas no son de precisión**: un tercio son errores estructurales
  (serie equivocada o x corrido, 36 %) y un cuarto son valores muy lejos. Solo un tercio es leer el punto
  correcto con poca precisión.
- **El LoRA bajó los valores muy lejos (140 → 98) y los x corridos (83 → 51), pero no la imprecisión
  (126 → 128) ni las series confundidas (79 → 88).** Son las dos cosas que quedan por resolver, y piden
  soluciones distintas.

## 3. Dónde es difícil leer (`reading_by_chart_property`)

| | Nuestro LoRA | Qwen base |
|---|---|---|
| Números escritos en el gráfico | 85 % | 67 % |
| Sin números escritos | 61 % | 47 % |
| Barras verticales / horizontales | 78 % / 73 % | 62 % / 54 % |
| Líneas | 60 % | 46 % |
| 1–5 / 6–10 / 11–20 puntos por serie | 79 % / 65 % / 51 % | 61 % / 52 % / 35 % |

Lo difícil son las **líneas sin números escritos y con muchos puntos**. El LoRA sube todos los grupos en
14–18 puntos, pero no cierra la brecha entre fáciles y difíciles.

## Qué significa: tres problemas distintos, tres soluciones distintas

| Problema | Parte de las falsas alarmas | Solución propuesta (trabajo futuro) |
|---|---|---|
| **Estructura**: serie o x equivocados | 36 % | Leer primero la leyenda y los ticks del eje x, y después cada serie por separado, anclada a esos x |
| **Precisión**: el punto correcto, mal leído | 33 % | Calibrar el eje con los ticks y convertir píxeles a valores; ampliar la zona antes de leer |
| **Cobertura**: puntos no escritos | 0 % (pero deja celdas sin verificar) | Pedir los x exactos de la tabla del paper y leer solo esos puntos |

El 26 % restante (muy lejos) mezcla los tres. Es decir: **no alcanza con un modelo más grande o más
entrenamiento**; los errores tienen forma y cada forma pide un cambio distinto en cómo se lee.

## Límites

- Las categorías se asignan por regla. Un valor muy lejos podría ser una serie confundida que no coincide
  dentro del 5 %.
- Algunos "no escritos" pueden ser puntos que en la imagen casi no se ven (curvas densas sin marcadores);
  la tabla del LaTeX tiene todos los puntos aunque el gráfico no los muestre uno por uno.
- Claude todavía no está: falta subir sus lecturas para correr el mismo análisis.

Resultados por modelo: `errors_json/`.
