# Qwen3-VL-4B LoRA Fine-Tuning

**Training:** LoRA r=16 / alpha=32 on the linear layers of the language model (33M parameters, 0.74%), with the vision encoder frozen. 2,000 synthetic charts (seen styles) + 8,000 ChartQA train examples, 2 epochs, effective batch size 16, learning rate 1e-4 with cosine scheduling. RTX 4090, 2 hours 17 minutes, 13.9 GB. Validation loss: 0.57 → 0.10.

Configuration and training curve: `lora_json/train_*`.

## Before and After (test, same datasets as the pilot)

| Reader | Dataset | Cells ±5% | F1 tuned τ (N=1) | Adaptive F1 (N=9) | Seconds/chart |
|---|---|---|---|---|---|
| Qwen3-VL-4B base | Seen synthetic | 94.1% | 0.77 | 0.80 | 0.25 |
| **Qwen + LoRA** | Seen synthetic | **99.1%** | 0.89 | **0.93** | 0.24 |
| DePlot | Seen synthetic | 98.8% | — | 0.86 | 0.83 |
| Qwen3-VL-4B base | Unseen synthetic | 92.3% | 0.80 | 0.84 | 0.26 |
| **Qwen + LoRA** | Unseen synthetic | **98.2%** | 0.86 | **0.92** | 0.26 |
| DePlot | Unseen synthetic | 97.6% | — | 0.85 | 0.78 |
| Qwen3-VL-4B base | ChartQA | 87.7% | 0.89 | 0.90 | 0.28 |
| **Qwen + LoRA** | ChartQA | **97.7%** | 0.94 | **0.95** | 0.28 |
| DePlot | ChartQA | 96.8% | — | 0.93 | 1.47 |

DePlot: N=5, best adaptive F1 from the pilot.

## Observations

1. **LoRA closes and surpasses the gap with DePlot**: on ChartQA, correctly read cells improve from 87.7% → 97.7% (DePlot: 96.8%), and mismatch detection F1 reaches 0.95 versus 0.93, while being approximately 5× faster.

2. **Generalizes to unseen styles** (98.2%), despite having trained only on styles 0–7.

3. **After LoRA, repetition does help.** With the base model, all 9 readings were identical; with LoRA, there is useful dispersion, and the adaptive threshold increases F1 on all three datasets (+0.02 to +0.05 compared with the tuned fixed threshold). This is the first evidence supporting the proposal's main hypothesis.
