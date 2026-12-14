# Put the web online, for free (Hugging Face Space with ZeroGPU)

Locally everything runs with `docker compose up` (see [`../docker/README.md`](../docker/README.md)). Online, one
free Hugging Face Space serves the page, the API and the model ([`../space/`](../space/)):

| Address | What |
|---|---|
| `https://<user>-chart-auditor.hf.space/` | the web page (same as locally) |
| `https://<user>-chart-auditor.hf.space/gradio` | a plain backup page with the same check (chart + table and/or sentences) |

**Cost: nothing.** No credit card. ZeroGPU lends a GPU only while a chart is read. Limits of the free plan:
the account must have a verified email and be **older than 30 days**; each visitor gets about 2 minutes of GPU per
day (5 when logged in to Hugging Face), so roughly 5 to 10 charts a day with 9 readings. The Space sleeps when
nobody uses it and wakes on the next visit (a few minutes).

## 1. Put the model on the Hub (once)

The Space downloads the model from a Hugging Face model repository. On UBELIX, where the merged GRPO model is:

```bash
pip install -U huggingface_hub
hf auth login                      # paste a token with "write" access from huggingface.co/settings/tokens
hf upload <user>/chart-auditor-grpo /storage/scratch/users/bc25a054/chart-auditor/grpo_dunya/merged_step100 . --repo-type model
```

(8.5 GB. The repository is public unless you create it private first; a private model needs an `HF_TOKEN`
secret in the Space.)

## 2. Create the Space (once)

On huggingface.co: *New Space* → name `chart-auditor`, SDK **Gradio**, hardware **ZeroGPU**, public.
In *Settings → Variables*, add `MODEL_REPO` = `<user>/chart-auditor-grpo`.

## 3. Upload the code (every time it changes)

From the repository root (needs npm):

```bash
bash space/build.sh build/space
hf upload <user>/chart-auditor build/space . --repo-type space
```

The Space builds itself (a few minutes: Python packages and LaTeX). *Logs* shows the progress; when it says
`Uvicorn running`, open the page. `/health` must answer `"reader": "model"`.

## Settings (Space variables)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_REPO` | `bill1bch/chart-auditor-grpo` | model repository on the Hub |
| `N_READINGS` | 9 | readings per chart (fewer = faster, less GPU quota) |
| `GPU_SECONDS` | 60 | longest GPU time one chart may take |
| `READER` | (model) | `fake` = demo reader, no model |

## Test it locally without a GPU

```bash
bash space/build.sh build/space
READER=fake PORT=7861 python build/space/space_app.py      # needs: pip install gradio fastapi uvicorn python-multipart pillow
```
