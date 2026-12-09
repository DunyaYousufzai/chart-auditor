# Our fine-tuned chart reader (Qwen3-VL-4B + two LoRA stages, merged), served by vLLM with an
# OpenAI-compatible API on port 8000. The weights are copied INTO the image (8.3 GB).
#
# Needs an NVIDIA GPU with at least 16 GB (we used an RTX 4090, 24 GB) and the NVIDIA Container Toolkit.
# Put the merged model in models/chart-auditor-qwen4b first (see docker/README.md), then, from the repo root:
#   docker build -f docker/model.Dockerfile -t chart-auditor-model .
#   docker run --gpus all -p 8000:8000 chart-auditor-model
#
# Base image: the exact vLLM build used for every experiment of the project (vLLM 0.32, on UBELIX).
FROM vllm/vllm-openai@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34

COPY models/chart-auditor-qwen4b /model

EXPOSE 8000
ENTRYPOINT ["vllm", "serve", "/model"]
# FP8 weights: same scores as bf16, 5.0 GB instead of 8.5 GB on the GPU (docs/results/GAINS.md).
CMD ["--served-model-name", "chart-auditor", "--host", "0.0.0.0", "--port", "8000", \
     "--quantization", "fp8", "--max-model-len", "8192", "--limit-mm-per-prompt", "{\"image\": 1}", \
     "--gpu-memory-utilization", "0.85", "--seed", "0"]
