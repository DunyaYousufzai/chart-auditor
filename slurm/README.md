# Running on UBELIX

## Configuration (`slurm/site.env`)

| | Value | Note |
|---|---|---|
| Account / partition / QoS | `gratis` / `gpu` / `job_gratis` | Alternative: `teaching` / `teaching` / `job_teaching`. When the queue is full: `--partition=gpu-invest --qos=job_gpu_preemptable --requeue` |
| GPU | `gpu:rtx4090:1` (24 GB) | Qwen3-VL-4B in bf16 fits with room to spare, also for LoRA training |
| GPU Python | container `vllm.sif` (vLLM 0.32, transformers 5.19, torch 2.13 cu130) | |
| CPU Python | `~/venvs/chart-auditor-cpu` (module `Python/3.11.3`) | matplotlib, pandas, scipy: data generation and evaluation |

## Folders

| What | Where | Why |
|---|---|---|
| Code | `~/chart-auditor` | small; synced from the laptop with rsync or `git pull` |
| CPU environment | `~/venvs/chart-auditor-cpu` | has to last |
| Data, readings, weights, container | `/storage/scratch/users/$USER/chart-auditor` (`PROJ_STORE`) | large and re-creatable |
| Final results | `outputs/results*/*.json` | small; copied to the laptop for the report |

`setup_ubelix.sh` creates symbolic links inside the clone (`data/synthetic_v2`, `data/chartqa_*`,
`outputs/readings`, `outputs/results`) that point to `PROJ_STORE`, so commands are the same locally and on
the cluster, and git does not see them (they are in `.gitignore`).

## Steps

```bash
cd ~/chart-auditor
bash slurm/setup_ubelix.sh                 # once
bash slurm/sbatch.sh slurm/smoke.sbatch    # test with 20 charts
bash slurm/pilot.sh                        # all pilot jobs
bash slurm/pilot_eval.sh                   # when they finish: metrics + summary.md
```

Reading with any reader: `bash slurm/sbatch.sh slurm/read.sbatch <reader> --manifest ... --out ... [run_reader.py args]`.
LoRA training: `bash slurm/sbatch.sh slurm/train_lora.sbatch <run_name> [train_lora.py args]` (see its header;
`BASE`, `TRAIN`, `VAL` environment variables choose the base model and manifests).
Re-rendering at high resolution (CPU): `sbatch --nodes=1 --partition=epyc2 --account=gratis --qos=job_gratis slurm/rerender.sbatch`.

`slurm/sbatch.sh` adds account, partition, QoS and GPU from `site.env`; any other argument goes to `sbatch`
(for example `--gres=gpu:h100:1` to change GPU).
