# Build from the repository root, so the shared code in src/ can be copied:
#   docker build -f backend/Dockerfile -t chart-auditor-api .
FROM python:3.11-slim

# LaTeX + poppler: needed for the "LaTeX file" option (draws the paper's charts). About 600 MB.
RUN apt-get update && apt-get install -y --no-install-recommends \
        texlive-latex-base texlive-latex-extra texlive-pictures texlive-fonts-recommended poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY backend/app ./app

# No --reload: this image also runs online. PORT lets a host choose the port.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
