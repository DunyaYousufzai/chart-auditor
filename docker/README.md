# Docker: model, API and web page

Three images, started together by `docker-compose.yml` at the repository root:

| Service | Image | What it does | Port |
|---|---|---|---|
| `model` | [`bill1bch/chart-auditor-model:grpo-step100`](https://hub.docker.com/r/bill1bch/chart-auditor-model) on Docker Hub (built from [`model.Dockerfile`](model.Dockerfile)) | our fine-tuned reader (Qwen3-VL-4B + two LoRA stages + GRPO, merged), served by vLLM, FP8 | internal 8000 |
| `api` | `chart-auditor-api` ([`../backend/Dockerfile`](../backend/Dockerfile)) | FastAPI: reads the chart 9 times through `model`, takes the median, runs the checker | 8000 |
| `web` | `chart-auditor-web` ([`../frontend/Dockerfile`](../frontend/Dockerfile)) | React page | 5174 |

The model needs an NVIDIA GPU with at least 16 GB and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/). Its image
holds the weights (8.3 GB), so the image is over 20 GB.

## 1. Get the model

The model image is on Docker Hub with the weights inside; `docker compose up` downloads it the first time
(or `docker pull bill1bch/chart-auditor-model:grpo-step100`). It is the final model of the report: stage 2
retrained at 1260 px, then GRPO (step 100), 72.0 % of cells read on the 987 test charts (FP8, 9 readings).
The model before GRPO is still there as `v1` (70.4 %): `MODEL_IMAGE=bill1bch/chart-auditor-model:v1 docker compose up`.

To run only the model:

```bash
docker run --gpus all --ipc=host -p 8000:8000 bill1bch/chart-auditor-model:grpo-step100
```

It then answers OpenAI-style requests on http://localhost:8000/v1 (model name `chart-auditor`).

To build the image yourself: copy the merged model (on UBELIX in `outputs/lora/qwen4b_r16_real_hr/merged`, or
rebuilt with "B. Full pipeline" in the main README) to `models/chart-auditor-qwen4b`, then

```bash
docker build -f docker/model.Dockerfile -t chart-auditor-model .
```

and start compose with `MODEL_IMAGE=chart-auditor-model`.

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
