# Plan piloto: Cross-Modal Scientific Data Auditor

Borrador para el equipo (Dunya, Adriana, Bill). 9 nov 2026.
Se basa en el proposal del 20 oct y en el estado del repo en `cd2fa33`.

---

## 1. Dónde estamos

| Pieza | Estado | Comentario |
|---|---|---|
| Generador sintético (`src/generate_dataset.py`) | Funciona | Solo pares limpios ("match"). No genera mismatches todavía. |
| Backend FastAPI (`backend/app`) | Esqueleto | `reader.py` es falso (no mira la imagen). `checker.py` usa tolerancia fija 5 %. |
| Frontend React | Esqueleto | `handleCheck` devuelve un resultado falso; no llama al backend. |
| Modelos (lectores, mapper) | Nada | Ni DePlot, ni Qwen3-VL, ni scripts de Slurm. |
| Extracción desde PDF | Nada | Es el riesgo más grande según el propio proposal. |
| Evaluación / métricas | Nada | |

### Problemas encontrados al correr el generador

1. **Bug de la grilla**: `ax.grid(style["grid"], axis="y", alpha=0.4)` activa la grilla aunque
   `style["grid"]` sea `False`, porque matplotlib la enciende cuando recibe kwargs
   (sale un `UserWarning` en cada gráfico). Hoy todos los gráficos tienen grilla.
   Arreglo: `if style["grid"]: ax.grid(True, axis="y", alpha=0.4)` y si no, `ax.grid(False)`.
2. **Los estilos "unseen" no son realmente nuevos**: todas las propiedades salen de `i % 2`,
   `i % 3`, `i % 4`, `i % 5`, así que los estilos 8–11 reutilizan las mismas fuentes, tamaños,
   fondos y dpi que 0–7; solo cambia el color y la combinación. Para medir generalización de
   verdad hace falta otra *librería* de gráficos (Plotly o Vega-Altair) o, mejor, gráficos reales.
3. **Solo una serie por gráfico**. En papers casi todo son barras agrupadas o varias líneas
   (método × dataset). Sin multi-serie, el mapeo de etiquetas (paso 3) es trivial y no se puede evaluar.
4. **Tablas aleatorias**, no de papers reales (el proposal dice PubMed Central). Para el piloto
   está bien; se puede mejorar después.

---

## 2. Los dos enfoques

| | A. Pipeline modular (el del proposal) | B. Extremo a extremo |
|---|---|---|
| Idea | VLM lee el gráfico → tabla; LLM mapea etiquetas; Python compara | Un VLM ve gráfico + tabla y responde "match / mismatch" |
| Ventajas | Explicable (dice qué número difiere), aritmética exacta, permite el umbral con incertidumbre | Simple, un solo modelo |
| Desventajas | Más piezas, errores se acumulan | Los modelos pequeños son malos en esto (Ho et al., PRISMM-Bench); no explica |
| Uso en el proyecto | **Sistema principal** | **Baseline B0** |

Recomendación: A como sistema, B como baseline. Así ambas propuestas quedan en el informe y
la comparación A vs. B es en sí un resultado.

---

## 3. Las bases de datos

| Dataset | Para qué sirve de verdad | Veredicto |
|---|---|---|
| **ChartQA** | Gráficos reales (Statista, Pew, OWID) **con su tabla original**. Sirve para LoRA y para evaluar lectura gráfico→tabla. | **Imprescindible.** Es nuestro "real" principal en volumen. |
| **CharXiv** | Gráficos de arXiv (estilo paper real), pero solo pregunta-respuesta, no tablas completas. | **Útil para evaluar lectura de números sueltos** en estilo científico. No sirve para entrenar. |
| **PRISMM-Bench** | Inconsistencias reales marcadas por revisores (384 en 353 papers ICLR). Multiple choice. | **Solo evaluación final, y pequeña.** Hay que filtrar los casos gráfico-vs-tabla; probablemente queden decenas. Revisar pronto cuántos son. |

Propuesta extra que resuelve la falta de datos reales con etiqueta:
**"semi-sintético real"**: tomar gráficos *reales* de ChartQA (y unos 30–50 de papers arXiv
con gráfico + tabla de los mismos datos, pareados a mano) y **perturbar la tabla**, no el
gráfico (cambiar un valor 2/5/10/25/50 %, cambiar escala ×1000, intercambiar dos etiquetas,
quitar una fila). Así tenemos imágenes reales con verdad conocida y miles de ejemplos
de mismatch, sin dibujar nada.

---

## 3b. Qué tomamos de otros trabajos y qué hacemos distinto

| Tomamos | De | Lo que cambiamos / añadimos |
|---|---|---|
| Leer el gráfico N veces, mediana por celda, parar cuando es estable | Self-ensembling (Berkane et al. 2026) | Ellos solo extraen datos. Nosotros usamos la **dispersión como tolerancia** del chequeo (`max(τ, k·s)`) y como criterio de "no sé". |
| DePlot como lector gráfico → tabla, métrica RNSS | DePlot / Pix2Struct / ChartQA | Lo usamos como baseline, con el mismo chequeo encima. |
| Gráficos reales con su tabla | ChartQA | **Alteramos la tabla, no el gráfico**: imágenes reales con verdad conocida y mismatches de tamaño controlado (2–50 %, swap, coma decimal, cambio de unidad). No existe ese set. |
| Inconsistencias reales de revisores | PRISMM-Bench | Lo convertimos de multiple choice a "gráfico vs. tabla → veredicto". |
| Unidad (miles, millones) la resuelve un LLM en el proposal | — | Búsqueda determinista del factor de escala en Python; el LLM solo para lo que Python no resuelve. |

## 4. Alcance del piloto (1–2 días)

Objetivo: **un corte vertical que funcione de punta a punta** con números reales, antes de
entrenar nada.

- **Entrada**: imagen del gráfico + CSV de la tabla (sin PDF todavía).
- **Datos**: sintético v1 (con mismatches) + 300 ejemplos de ChartQA test con tabla perturbada.
- **Lectores**: DePlot y Qwen3-VL-4B-Instruct zero-shot, servido con vLLM en UBELIX.
- **Repetición**: N = 5 lecturas con temperatura > 0; mediana por celda, dispersión = incertidumbre.
- **Checker**: fijo (τ = 5 %) vs. con incertidumbre `|c − t| > max(τ, k·s)`; k y τ ajustados en val.
- **Mapper**: para series simples, matching de strings (exacto / fuzzy). LLM solo cuando haga falta (fase 2).
- **Salida**: una tabla de resultados con P/R/F1 de mismatch y error de lectura por lector.

**Criterio de éxito del piloto**: tener la fila "Qwen3-VL-4B zero-shot + N=5 + umbral adaptativo"
con números, comparada con DePlot y con B0, en sintético y en ChartQA-perturbado.

---

## 5. Fases después del piloto

| Fase | Contenido | Tema del curso | Cómputo |
|---|---|---|---|
| 1. Piloto | Lo de arriba | Prompting, self-consistency, salida estructurada | Inferencia, 1 GPU |
| 2. LoRA SFT | Qwen3-VL-4B en sintético multi-serie + ChartQA train. Evaluar en estilos no vistos y en CharXiv | **Fine-tuning (LoRA/QLoRA)** | 1 GPU A100/H100, pocas horas |
| 3. Mapper agente | LLM con herramientas: `read_chart`, `parse_table`, `compare` (Python). Decide unidades, pide relectura si la dispersión es alta, vota | **Agentes / tool calling** | Inferencia |
| 4. GRPO (opcional) | Recompensa = % de celdas dentro de tolerancia + formato válido. Sin etiquetas humanas | **RL con recompensa verificable** | 1–2 GPU grandes; cortar si es inestable |
| 5. Aceleración | FP8 / AWQ 4-bit / GGUF, imágenes más chicas, early stop del muestreo | **Inferencia eficiente** | Medición |
| 6. PDF + real | PDFFigures 2.0 / GROBID, pareo gráfico-tabla por caption; evaluación en PRISMM-Bench filtrado | Sistema completo | CPU + inferencia |

Fase 3 cubre el tema "agentes" del curso sin inventar nada: el mapeo y el "¿vuelvo a leer?" son
decisiones naturales para un agente, y la aritmética la hace siempre una herramienta Python.

---

## 6. UBELIX / Slurm

Uso previsto (Bill tiene acceso):

- **Inferencia por lotes** (N lecturas × miles de gráficos): vLLM con Qwen3-VL-4B en una GPU. Un job por lector/configuración.
- **LoRA**: Qwen3-VL-4B en bf16 + LoRA cabe en una GPU de 40–80 GB; con ~10k ejemplos y 2 épocas, del orden de horas.
- **GRPO**: el más caro (generación + entrenamiento); solo si sobra tiempo.
- Pasos prácticos: ver particiones y tipos de GPU con `sinfo -p gpu` / la doc de UBELIX; entorno con
  conda o Apptainer; modelos y datos en `$SCRATCH` (caché de Hugging Face fuera del home); un `slurm/`
  en el repo con un `.sbatch` por experimento y logs versionados.
- Todo lo de CPU (generador, checker, métricas, frontend) se corre en local.

---

## 7. Estructura del código (rama `bill-base`)

```
src/
  tables.py            formato de tabla común + parser de lo que escriben los modelos
  perturb.py           crea la "tabla del paper": match / rescaled / value / swap / decimal
  generate_dataset.py  sintético v2: mismatches, multi-serie, estilos no vistos reales
  chartqa_pairs.py     pares semi-sintéticos sobre gráficos reales de ChartQA
  readers/             deplot.py, qwen_vl.py (vLLM y transformers), simulated.py, prompts.py
  run_reader.py        corre un lector sobre un manifest y guarda los textos crudos
  ensemble.py          mediana + dispersión por celda, parada temprana
  checker.py           alineación de etiquetas, factor de escala, tolerancia fija/adaptativa
  metrics.py           lectura (cell acc, error relativo, RNSS) y detección (P/R/F1)
  evaluate.py          ajusta τ, k en val y evalúa en test
  summarize.py         junta los resultados en una tabla markdown
slurm/                 setup, prueba rápida, jobs de lectura, piloto completo (ver slurm/README.md)
tests/                 tests de las partes en Python puro
```

El backend importa `checker` y `tables` desde `src/`; ya no tiene copia propia.

---

## 8. Calendario comprimido (~2 semanas, depende de la cola de UBELIX)

| Cuándo | Entregable |
|---|---|
| Día 1–2 | Generador arreglado (grilla, mismatches, multi-serie). ChartQA con tablas alteradas. Comparador con umbral adaptativo y métricas. Lectores DePlot y Qwen3-VL. Primer job en UBELIX. **Primera tabla de resultados (fin del piloto).** |
| Resto de la semana 1 | LoRA SFT. Evaluación en estilos no vistos, ChartQA, CharXiv. Mapper agente. Cuantización. |
| Semana 2 | GRPO si hay margen; si no, ablaciones. Pareo PDF en 30–50 papers. PRISMM-Bench real, frontend conectado, informe. |

---

## 9. Decisiones pendientes

1. Fecha de entrega final y si hay presentación intermedia.
2. ¿Confirmamos A como sistema y B como baseline?
3. ¿Aceptamos el set semi-sintético (tabla perturbada sobre gráfico real) como evaluación "real" principal, con PRISMM-Bench como caso de estudio pequeño?
4. ¿GRPO entra o queda opcional desde ya?
# Pilot Plan: Cross-Modal Scientific Data Auditor

**Draft for the team:** Dunya, Adriana, Bill  
**Date:** November 9, 2026  
**Basis:** October 20 proposal and repository state at commit `cd2fa33`

---

## 1. Current Status

| Component | Status | Comments |
|---|---|---|
| Synthetic data generator (`src/generate_dataset.py`) | Working | Generates only clean ("match") pairs. Does not generate mismatches yet. |
| FastAPI backend (`backend/app`) | Skeleton | `reader.py` is a placeholder (does not inspect the image). `checker.py` uses a fixed 5% tolerance. |
| React frontend | Skeleton | `handleCheck` returns a mock result; it does not call the backend. |
| Models (readers, mapper) | Not implemented | No DePlot, Qwen3-VL, or Slurm scripts. |
| PDF extraction | Not implemented | The biggest risk identified in the original proposal. |
| Evaluation / metrics | Not implemented | No evaluation pipeline or metrics yet. |

### Issues found when running the generator

**1. Grid bug**

`ax.grid(style["grid"], axis="y", alpha=0.4)` enables the grid even when `style["grid"]` is `False`, because Matplotlib enables the grid when keyword arguments are passed. This produces a `UserWarning` for every chart. As a result, all charts currently have grid lines.

Fix:

```python
if style["grid"]:
    ax.grid(True, axis="y", alpha=0.4)
else:
    ax.grid(False)
```

**2. "Unseen" styles are not genuinely unseen**

All style properties are derived from `i % 2`, `i % 3`, `i % 4`, and `i % 5`. Consequently, styles 8–11 reuse the same fonts, sizes, backgrounds, and DPI settings as styles 0–7. Only the colors and combinations change.

To genuinely test generalization, we need a different charting library (Plotly or Vega-Altair) or, preferably, real-world charts.

**3. Only one series per chart**

Most scientific papers contain grouped bar charts or multiple line series (method × dataset). Without multi-series charts, label mapping (Step 3) is trivial and cannot be properly evaluated.

**4. Random tables rather than tables from real papers**

The current generator creates random tables rather than extracting tables from real papers, as proposed in the original plan (PubMed Central). This is acceptable for the pilot and can be improved later.

---

## 2. The Two Approaches

| | A. Modular Pipeline (Original Proposal) | B. End-to-End Approach |
|---|---|---|
| Concept | A VLM reads the chart and converts it into a table; an LLM maps labels; Python compares the values. | A single VLM receives the chart and table and answers "match" or "mismatch". |
| Advantages | Explainable (identifies which number differs), exact arithmetic, supports uncertainty-aware tolerance. | Simpler architecture; only one model. |
| Disadvantages | More components; errors can accumulate across stages. | Smaller models perform poorly on this task (Ho et al., PRISMM-Bench); limited explainability. |
| Role in the project | **Main system** | **Baseline B0** |

**Recommendation:** Use Approach A as the main system and Approach B as the baseline.

This preserves both approaches from the original proposal and makes the comparison between A and B a research result in its own right.

---

## 3. Datasets

| Dataset | Actual purpose | Verdict |
|---|---|---|
| **[ChartQA](https://github.com/vis-nlp/ChartQA)** | Real-world charts (Statista, Pew, OWID) with their original data tables. Useful for LoRA training and chart-to-table evaluation. | **Essential.** Our primary real-world dataset by volume. |
| **[CharXiv](https://charxiv.github.io/)** | Charts from arXiv papers (real scientific-paper style), but primarily provides question-answer pairs rather than complete underlying tables. | **Useful for evaluating individual numerical readings** in scientific chart styles. Not suitable as a direct source of chart-to-table training labels. |
| **[PRISMM-Bench](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d6c01b025cad37d5c8bab4ba18846c02-Abstract-Conference.html)** | Real inconsistencies identified by peer reviewers (384 inconsistencies across 353 ICLR papers). Multiple-choice benchmark. | **Final evaluation only, on a small subset.** We need to filter cases involving chart-versus-table inconsistencies; only dozens may remain. We should check the actual number early. |

### Additional proposal: "Real semi-synthetic" dataset

This addresses the lack of real-world data with known mismatch labels.

Take real charts from ChartQA and approximately 30–50 arXiv papers containing a chart and a table representing the same data, paired manually.

Then perturb the table, not the chart:

- Change a numerical value by 2%, 5%, 10%, 25%, or 50%.
- Change the scale (×1,000).
- Swap two labels.
- Remove a row.
- Introduce decimal-separator errors.
- Change a unit.

This gives us real chart images with known ground truth and potentially thousands of controlled mismatch examples, without having to generate artificial chart images.

**Important:** The original chart must remain unchanged. Each perturbation must be recorded so that the exact ground-truth mismatch is known and reproducible.

---

## 3b. What We Adopt from Previous Work and What We Add

| We adopt | From | What we change / add |
|---|---|---|
| Read the chart N times, take the median per cell, and stop when the output stabilizes. | Self-Ensembling (Berkane et al., 2026). | They focus on data extraction. We use **dispersion as the tolerance for the consistency check** (`max(τ, k·s)`) and as a criterion for deciding when the system should abstain. |
| DePlot as a chart-to-table reader; RNSS metric. | DePlot / Pix2Struct / ChartQA. | Use DePlot as a baseline, with the same consistency checker applied afterward. |
| Real charts with their original tables. | ChartQA. | **We perturb the table, not the chart:** real images with known ground truth and controlled mismatches (2–50%, swaps, decimal errors, unit changes). This creates a targeted evaluation set for our task. |
| Real reviewer-identified inconsistencies. | PRISMM-Bench. | Convert the multiple-choice task into a direct "chart versus table → verdict" evaluation. |
| An LLM resolves units (thousands, millions) in the original proposal. | Original proposal. | Use deterministic scale-factor detection in Python. The LLM is only used for cases that Python cannot resolve. |

---

## 4. Pilot Scope (1–2 Days)

**Objective:** Build a working end-to-end vertical slice using real numerical data before training any models.

- **Input:** Chart image + table CSV (no PDF support yet).
- **Data:** Synthetic v1 (extended with mismatches) + 300 ChartQA test examples with perturbed tables.
- **Readers:** DePlot and Qwen3-VL-4B-Instruct in zero-shot mode, served using vLLM on UBELIX.
- **Repeated inference:** N = 5 readings with temperature greater than zero; calculate the median per cell and use dispersion as uncertainty.
- **Checker:** Compare a fixed threshold (τ = 5%) against an uncertainty-aware threshold: `|c − t| > max(τ, k·s)`. Tune k and τ on the validation set.
- **Mapper:** For simple series, use exact or fuzzy string matching. Use an LLM only when necessary (Phase 2).
- **Output:** A results table reporting mismatch precision, recall, and F1, together with reading error for each reader.

### Pilot success criterion

Produce a results-table row for:

**Qwen3-VL-4B zero-shot + N=5 + adaptive threshold**

Report its performance against DePlot and B0 on both the synthetic dataset and the perturbed ChartQA dataset.

The result must include numerical metrics, not just qualitative observations.

---

## 5. Phases After the Pilot

| Phase | Content | Course topic | Compute |
|---|---|---|---|
| **1. Pilot** | Everything described above. | Prompting, self-consistency, structured output. | Inference, 1 GPU. |
| **2. LoRA SFT** | Fine-tune Qwen3-VL-4B on synthetic multi-series charts + ChartQA training data. Evaluate on unseen styles and CharXiv. | **Fine-tuning (LoRA/QLoRA).** | 1 GPU (A100/H100), estimated at a few hours. |
| **3. Agent-based mapper** | An LLM with tools: `read_chart`, `parse_table`, and `compare` (Python). It decides units, requests another reading if dispersion is high, and aggregates decisions through voting. | **Agents / tool calling.** | Inference. |
| **4. GRPO (optional)** | Reward = percentage of cells within tolerance + valid output format. No human labels required. | **Reinforcement learning with verifiable rewards.** | 1–2 large GPUs; stop if training becomes unstable. |
| **5. Acceleration** | FP8 / AWQ 4-bit / GGUF, smaller images, and early stopping of repeated sampling. | **Efficient inference.** | Benchmarking and performance measurement. |
| **6. PDF + real-world evaluation** | PDFFigures 2.0 / GROBID, chart-table pairing through captions, and evaluation on a filtered PRISMM-Bench subset. | Complete system. | CPU + inference. |

Phase 3 covers the course topic of **agents** naturally, without adding artificial functionality: label mapping and the decision to reread a chart are genuine agent decisions, while all arithmetic is performed by a Python tool.

---

## 6. UBELIX / Slurm

Planned usage (Bill has access):

- **Batch inference:** Run N readings × thousands of charts using vLLM with Qwen3-VL-4B on one GPU. Submit one job per reader/configuration.
- **LoRA:** Qwen3-VL-4B in bf16 + LoRA should fit on one 40–80 GB GPU, depending on configuration, image resolution, batch size, and context length. With approximately 10k examples and two epochs, the expected runtime is on the order of hours, subject to benchmarking.
- **GRPO:** The most computationally expensive phase (generation + training). Run only if time and GPU resources allow.
- **Practical setup:**
  - Check available partitions and GPU types using `sinfo -p gpu` and the [UBELIX documentation](https://hpc-unibe-ch.github.io/).
  - Set up the environment using Conda or Apptainer.
  - Store models and datasets in `$SCRATCH` (keep the Hugging Face cache outside the home directory).
  - Add a `slurm/` directory to the repository, containing one `.sbatch` file per experiment and versioned logs.
- **CPU tasks:** The generator, checker, metrics, and frontend can all run locally.

Useful UBELIX resources:
- [UBELIX HPC documentation](https://hpc-unibe-ch.github.io/)
- [GPU jobs and Slurm submission](https://hpc-unibe-ch.github.io/runjobs/scheduled-jobs/gpus/)
- [GPU hardware overview](https://hpc-unibe-ch.github.io/hardware/gpu/)

---

## 7. Code Structure (`bill-base` branch)

Proposed repository structure:

```text
src/
  tables.py            Common table format + parser for model outputs
  perturb.py           Creates the "paper table": match / rescaled / value / swap / decimal
  generate_dataset.py  Synthetic v2: mismatches, multi-series, genuinely unseen styles
  chartqa_pairs.py     Semi-synthetic pairs based on real ChartQA charts
  readers/             deplot.py, qwen_vl.py (vLLM and transformers), simulated.py, prompts.py
  run_reader.py        Runs a reader over a manifest and saves raw outputs
  ensemble.py          Per-cell median + dispersion, early stopping
  checker.py           Label alignment, scale factor, fixed/adaptive tolerance
  metrics.py           Reading metrics (cell accuracy, relative error, RNSS) and detection metrics (P/R/F1)
  evaluate.py          Tunes τ and k on validation data and evaluates on test data
  summarize.py         Combines results into a Markdown table

slurm/
  setup and environment scripts
  quick test jobs
  reader inference jobs
  complete pilot jobs
  README.md

tests/
  Unit tests for pure Python components
```

The backend imports `checker` and `tables` from `src/`; it should no longer maintain separate copies of these modules.

---

## 8. Compressed Timeline (~2 Weeks, Depending on the UBELIX Queue)

| When | Deliverable |
|---|---|
| **Days 1–2** | Fix the generator (grid bug, mismatches, multi-series). Create ChartQA examples with perturbed tables. Implement the comparator with adaptive thresholds and evaluation metrics. Integrate DePlot and Qwen3-VL readers. Submit the first UBELIX job. **First results table (pilot completed).** |
| **Rest of Week 1** | LoRA SFT. Evaluation on unseen styles, ChartQA, and CharXiv. Agent-based mapper. Quantization. |
| **Week 2** | GRPO if resources permit; otherwise, run ablation studies. Pair PDFs for 30–50 papers. Evaluate on real PRISMM-Bench cases. Connect the frontend to the backend. Complete the report. |

---

## 9. Pending Decisions

1. What is the final submission deadline, and will there be an intermediate presentation?
2. Do we confirm Approach A as the main system and Approach B as the baseline?
3. Do we accept the semi-synthetic dataset (perturbed tables paired with real charts) as the primary real-world evaluation set, with PRISMM-Bench serving as a smaller case study?
4. Should GRPO be included as an optional phase from the beginning, or removed from the project scope?

---

## 10. Research Papers, Datasets, Models and Technical Resources

The following links are the main resources relevant to implementing and evaluating the project.

### Datasets and benchmarks

| Resource | Link | Intended use |
|---|---|---|
| ChartQA | https://github.com/vis-nlp/ChartQA | Main chart dataset and training/evaluation source. |
| ChartQA paper | https://aclanthology.org/2022.findings-acl.177/ | Original benchmark paper. |
| CharXiv | https://charxiv.github.io/ | Scientific chart understanding benchmark. |
| PRISMM-Bench | https://proceedings.iclr.cc/paper_files/paper/2026/hash/d6c01b025cad37d5c8bab4ba18846c02-Abstract-Conference.html | Reviewer-grounded scientific inconsistency evaluation. |

### Chart-reading models and research

| Resource | Link | Intended use |
|---|---|---|
| DePlot paper | https://arxiv.org/abs/2212.10505 | Chart-to-table extraction approach. |
| DePlot implementation | https://github.com/google-research/google-research/tree/master/deplot | Reference implementation. |
| DePlot model | https://huggingface.co/google/deplot | Pretrained chart-to-table model. |
| Pix2Struct | https://github.com/google-research/pix2struct | Related visual parsing architecture. |
| Self-Ensembling (Berkane et al., 2026) | https://arxiv.org/abs/2605.27298 | Repeated sampling, cell-level median aggregation, convergence, and uncertainty estimation. |

### Vision-language models and inference

| Resource | Link | Intended use |
|---|---|---|
| Qwen3-VL | https://github.com/QwenLM/Qwen3-VL | Model implementation and documentation. |
| Qwen3-VL-4B-Instruct | https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct | Main zero-shot and fine-tuning model. |
| vLLM | https://github.com/vllm-project/vllm | High-throughput inference serving. |
| vLLM multimodal documentation | https://docs.vllm.ai/en/stable/features/multimodal_inputs/ | Image input and multimodal serving. |
| vLLM Qwen3-VL guide | https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen3-VL.html | Model-specific serving instructions. |
| Hugging Face PEFT | https://github.com/huggingface/peft | LoRA and QLoRA fine-tuning. |
| Hugging Face Transformers | https://github.com/huggingface/transformers | Model loading and inference. |

### Scientific PDF extraction

| Resource | Link | Intended use |
|---|---|---|
| PDFFigures 2.0 | https://github.com/allenai/pdffigures2 | Extract figures, tables, captions, and section titles from scientific PDFs. |
| PDFFigures 2.0 paper | https://doi.org/10.1145/2910896.2910904 | Original extraction methodology. |
| GROBID | https://github.com/grobidOrg/grobid | Parse scientific PDFs into structured TEI/XML. |
| GROBID documentation | https://grobid.readthedocs.io/ | Installation, API, and usage documentation. |

### Compute and infrastructure

| Resource | Link | Intended use |
|---|---|---|
| UBELIX documentation | https://hpc-unibe-ch.github.io/ | Cluster access and general HPC guidance. |
| UBELIX GPU jobs | https://hpc-unibe-ch.github.io/runjobs/scheduled-jobs/gpus/ | GPU allocation and Slurm jobs. |
| UBELIX GPU hardware | https://hpc-unibe-ch.github.io/hardware/gpu/ | Available GPU architectures and memory. |
| Slurm documentation | https://slurm.schedmd.com/documentation.html | Job submission and workload management. |

---

**Overall recommendation:** Prioritize a working modular pipeline, establish a reproducible evaluation using real chart images and controlled table perturbations, and compare it against an end-to-end VLM baseline. Keep PDF extraction and GRPO outside the critical path until the core system has demonstrated measurable performance.