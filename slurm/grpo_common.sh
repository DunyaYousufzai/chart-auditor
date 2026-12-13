# shared settings for the GRPO jobs (UBELIX only)
source slurm/env.sh
MODEL=/storage/homefs/bc25a054/chart-auditor/outputs/lora/qwen4b_r16_real_hr/merged
SYNTH=rl/data/hard/hard_train/manifest.jsonl
REAL=/storage/homefs/bc25a054/chart-auditor/data/datikz_pgf/rl_hard/manifest.jsonl
OUT=$PROJ_STORE/grpo_dunya
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv
