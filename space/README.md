---
title: Chart Auditor
emoji: 📊
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.10"
app_file: space_app.py
pinned: false
short_description: Check a paper's chart against its table and sentences
---

# Chart Auditor

Upload a bar or line chart with the table it comes from and/or the sentences the paper says about it (or the
LaTeX source of a paper). A small vision model (Qwen3-VL-4B, fine-tuned with LoRA and GRPO) reads the numbers
off the picture 9 times; plain Python compares them with the table and checks each sentence.

Code and results: https://github.com/DunyaYousufzai/chart-auditor
