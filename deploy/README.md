# Put the web online

Locally everything runs with `docker compose up` (see [`../docker/README.md`](../docker/README.md)). Online:

| Part | Where | Cost |
|---|---|---|
| Web page (React, static files) | [Vercel](https://vercel.com), free plan | free |
| API (FastAPI, CPU) + model (vLLM, GPU) | [Modal](https://modal.com), [`modal_app.py`](modal_app.py) | GPU paid by the second only while it is on (L4: about $0.80 per hour); Modal gives monthly free credits |

The GPU switches itself off 5 minutes after the last chart. The first chart after a pause waits one to three
minutes while the model starts (the very first time longer: the 16 GB image is downloaded).

## 1. API and model on Modal

From the repository root, once:

```bash
pip install modal
modal setup
```

Then (put the address of the page from step 2; before you have it, leave `ALLOWED_ORIGINS` out, which allows
every site, and deploy again after step 2):

```bash
ALLOWED_ORIGINS=https://chart-auditor.vercel.app modal deploy deploy/modal_app.py
```

Modal prints the API address, `https://<user>--chart-auditor-api.modal.run`. Check it:
`https://<user>--chart-auditor-api.modal.run/health` must answer `"reader": "model"`.

Settings (environment variables when you deploy): `MODEL_IMAGE` (default `bill1bch/chart-auditor-model:grpo-step100`),
`GPU` (default `L4`), `MODEL_IDLE` (seconds before the GPU stops, default 300), `N_READINGS` (default 9).

To stop everything: `modal app stop chart-auditor`.

## 2. Web page on Vercel

1. On vercel.com: *Add New → Project*, import the GitHub repository.
2. *Root Directory*: `frontend`. Framework: Vite (found by itself). Build command `npm run build`, output `dist`.
3. *Environment Variables*: `VITE_API_URL` = the API address from step 1 (no `/` at the end).
4. *Deploy*. The page is at `https://<project>.vercel.app`.

If you change `VITE_API_URL`, deploy again (the address is written into the page when it is built).

## Without a GPU

With no model the API uses the demo reader (it copies the table): deploy only the page and the API, e.g.
`READER_URL= docker compose up api web` locally. The page then says "demo reader" on every answer.
