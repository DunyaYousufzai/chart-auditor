# Docker: model, API and web page

Three images, started together by `docker-compose.yml` at the repository root:

| Service | Image | What it does | Port |
|---|---|---|---|
| `model` | `chart-auditor-model` ([`model.Dockerfile`](model.Dockerfile)) | our fine-tuned reader (Qwen3-VL-4B + two LoRA stages, merged), served by vLLM, FP8 | internal 8000 |
| `api` | `chart-auditor-api` ([`../backend/Dockerfile`](../backend/Dockerfile)) | FastAPI: reads the chart 9 times through `model`, takes the median, runs the checker | 8000 |
| `web` | `chart-auditor-web` ([`../frontend/Dockerfile`](../frontend/Dockerfile)) | React page | 5174 |

The model needs an NVIDIA GPU with at least 16 GB and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/). Its image
holds the weights (8.3 GB), so the image is over 20 GB.

## 1. Get the model weights

The final model is the one of the report (stage 2 retrained at 1260 px, 69.0 % of cells read on the test
set). On UBELIX it is in `outputs/lora/qwen4b_r16_real_hr/merged`. Copy it to `models/chart-auditor-qwen4b`
(the folder is ignored by git):

```bash
mkdir -p models && scp -r ubelix:chart-auditor/outputs/lora/qwen4b_r16_real_hr/merged models/chart-auditor-qwen4b
```

To rebuild it instead, follow "B. Full pipeline" in the main README (training, then `merge_lora.py`).

## 2. Run everything

```bash
docker compose up --build
```

Open http://localhost:5174, upload a chart (PNG/JPG) and its table (CSV: labels in the first column, one
column per series). The model takes one to two minutes to load; until then the API answers
"The chart reader ... did not answer". `http://localhost:8000/health` says which reader the API uses.

Without a GPU, the page and the API run with a fake reader (it copies the table and changes one value when
the chart's file name contains "mismatch"):

```bash
READER_URL= docker compose up --build api web
```

## 3. Share the model image

Push the built image to a registry you are logged in to (`docker login`), for example Docker Hub:

```bash
docker tag chart-auditor-model <user>/chart-auditor-model:v1 && docker push <user>/chart-auditor-model:v1
```

The others then run `docker pull <user>/chart-auditor-model:v1` and `docker tag <user>/chart-auditor-model:v1
chart-auditor-model`, and `docker compose up` (without `--build`) uses it.

## Settings of the API

| Variable | Default | Meaning |
|---|---|---|
| `READER_URL` | `http://model:8000/v1` in compose, empty otherwise | OpenAI-compatible endpoint of the model; empty = fake reader |
| `N_READINGS` | 9 | readings per chart (median per cell) |
| `READER_TEMPERATURE` | 0.7 | sampling temperature of the readings |
| `READER_MAX_SIDE` | 1280 | the chart is shrunk to this longest side (training size) |
| `CHECK_TAU` | 0.05 | tolerance of the checker, picked on the validation charts |
| `ALLOWED_ORIGINS` | `http://localhost:5174` | pages allowed to call the API |

The API can also use a model served anywhere else with the same command (for example on UBELIX with
`vllm serve`): set `READER_URL` to its address.
