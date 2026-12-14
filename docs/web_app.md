# The web page (Chart Auditor): how to run it

Two options on the page:
1. **Image + CSV**: upload a chart picture and its table. Our model reads the picture, we compare.
2. **LaTeX file**: upload a paper's `.tex` (or a `.zip` / `.tar.gz` with the `.tex` and its data files). We find the
   pgfplots charts and the tables, draw the charts, pair each chart with its table, and you go through the charts
   one by one. Every result shows the verdict, every compared value, what the model read, how reliable our model is
   (77.4% of values within 5% on our test with the GRPO model, large models about 95%), and for LaTeX also the exact check
   (numbers in the chart's code against the table, no model needed).

The backend picks the reader with `READER` (default `auto`): `local` (the model runs inside the API), `vllm`
(a separate GPU server), or `fake` (demo, no model; the page says so in orange).

## A. On a Mac (Apple GPU) or any computer with the model folder

1. Get the model folder (once): `docker pull --platform linux/amd64 bill1bch/chart-auditor-model:v1`,
   `docker create --name tmp bill1bch/chart-auditor-model:v1`, `docker cp tmp:/model ./chart-auditor-model`.
   (Not tested by me: if loading this folder with plain transformers fails, tell me the error message.)
2. LaTeX (only for the LaTeX option): Mac `brew install --cask basictex`, then restart the terminal and run
   `sudo tlmgr update --self && sudo tlmgr install pgfplots standalone booktabs xcolor`; also `brew install poppler`.
   Linux: `sudo apt install texlive-latex-base texlive-latex-extra texlive-pictures texlive-fonts-recommended poppler-utils`, then restart the API.
3. Backend (from the repo root):
   ```
   python -m venv .venv && source .venv/bin/activate
   pip install -r backend/requirements.txt -r backend/requirements-local.txt
   MODEL_PATH=./chart-auditor-model READER=local uvicorn app.main:app --app-dir backend --port 8000
   ```
   It finds the chip itself: NVIDIA GPU (`cuda`), Apple GPU (`mps`) or CPU. The page shows "Loading our model…" for
   about a minute, then "Our model is ready (Apple GPU)". Use **Fast (3 readings)** on a laptop.
4. Page: `cd frontend && npm install && npm run dev` and open http://localhost:5174.

## B. With an NVIDIA GPU server (docker compose)
`docker compose up --build` (see `docker/README.md`). The API image now includes LaTeX.
Without a GPU: `READER_URL= docker compose up --build api web` (demo reader).

## C. Only try the page (no model)
`uvicorn app.main:app --app-dir backend --port 8000` and `npm run dev`. Click "Try with a demo paper".

## Tests (no GPU)
`python backend/test_latex.py` (LaTeX analysis, needs pdflatex) and `python backend/test_api.py` (API with the fake reader).

## Limits
- LaTeX option: only pgfplots bar/line charts whose numbers are in the code (one linear axis, 1-4 series). Figures that
  are picture files (`\includegraphics`) are counted.
- Pairing chart and table is automatic (the table that holds the chart's numbers) and can be changed on the page.
