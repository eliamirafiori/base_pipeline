# KFS evaluation system (ICCV 2027)

Flat, readable evaluation system for testing Key Frame Selection (KFS) methods,
pipelines, and datasets. Designed to be understood in 5 minutes.

Active code lives in `source/`; `src/` is kept as the old tree/reference.

## File layout

```
source/
  kfs.py          # 9 classic KFS methods (select video -> keyframes)
  datasets.py     # Record, iter_video_frames(frame_stride), adapters, validate(), scorers
  db.py           # SQLite: frames table with CLIP `features` column
  embedder.py     # CLIP loader, encode_frames(), embed_text()
  vlm.py          # Qwen/Qwen3-VL-4B-Instruct loader, ask_vlm()
  evaluate.py     # run_video_method(), run_sweep(), CSV/JSONL output
  results.py      # CSV read/write + grouped summary with directional arrows
  main.py         # CLI: --dataset, --method, --top-k, --frame-stride, ...
  download.py     # dataset path/download helper
```

Legacy reference (untouched): `legacy/` and `src/{base,methods,cascade,datasets_kfs}.py`.

## Install

```bash
python -m pip install -r requirements.txt
```

## Download datasets

```bash
# VSI-Bench (annotations + videos)
bash scripts/download_datasets.sh --dataset vsi --dry-run
bash scripts/download_datasets.sh --dataset vsi --videos

# Other datasets (report expected local paths)
bash scripts/download_datasets.sh --dataset openeqa --dry-run
bash scripts/download_datasets.sh --dataset ego4d_nlq --dry-run
bash scripts/download_datasets.sh --dataset hd_epic --dry-run
bash scripts/download_datasets.sh --dataset castle --dry-run
```

## Run the baseline

```bash
# All 9 KFS methods x top-k [8, 16, 32] on 5 VSI videos
python -m source.main --dataset vsi --method all --top-k 8 16 32 --max-videos 5

# Single method, single top-k
python -m source.main --dataset vsi --method farneback --top-k 16

# Multiple specific methods
python -m source.main --method uniform --method cascade --max-videos 10

# Reduce pixel/frame budget for small GPUs
VLM_MIN_PIXELS=50176 VLM_MAX_PIXELS=50176 python -m source.main \
  --dataset vsi --method uniform --top-k 8 --max-videos 1 \
  --clip-device cpu --answer-max-frames 2

# Fine-tune cascade parameters for VSI-Bench
python -m source.main --dataset vsi --method cascade --top-k 8 16 32 \
  --max-videos 5 \
  --kfs-params '{"cascade": {"min_scene_change": 0.95, "min_flow_disp": 55.0}}'

# Frame-rate ablation (keep every 2nd source frame)
python -m source.main --dataset vsi --method farneback --top-k 16 \
  --max-videos 5 --frame-stride 2
```

## Run the baseline on a cluster (background)

```bash
# Using nohup (simple background run)
nohup env PYTHONUNBUFFERED=1 .venv/bin/python -m source.main \
  --dataset vsi --method all --top-k 8 16 32 --max-videos 5 \
  --out runs/vsi_baseline > runs/vsi_baseline.log 2>&1 &

# Check progress
tail -f runs/vsi_baseline.log

# Using SLURM (common on A100 clusters)
sbatch <<'EOF'
#!/bin/bash
#SBATCH --job-name=kfs_baseline
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=runs/vsi_baseline_%j.log
export PYTHONUNBUFFERED=1
.venv/bin/python -m source.main \
  --dataset vsi --method all --top-k 8 16 32 --max-videos 5 \
  --out runs/vsi_baseline
EOF
```

## Outputs

Each run writes `runs/<session_id>/`:

- `results.csv` — one row per (session, method, top_k, video_id, question_id)
  Columns: `session_id, method, top_k, video_id, question_id, question_type,
  prediction, ground_truth, accuracy, avg_kfs, keep_pct, ms_per_frame, diversity,
  runtime_sec, selected_frame_indices`
  (`selected_frame_indices` is a JSON list in chronological order)
- `results.jsonl` — same rows streamed one-by-one during the run (crash-safe)
- `features.db` — persistent SQLite database with per-frame CLIP embeddings
  keyed by `(video_id, frame_idx, kfs_method)`; retrieval filters by
  `(video_id, kfs_method)` so KFS methods never contaminate each other

An automatic method × top_k summary table prints at the end of every run.

## Run tests

```bash
python -m pytest tests/ -q
```

## Analyze results

```python
from source.results import read_results, summarize_csv

rows = read_results("runs/<session_id>/results.csv")
summarize_csv("runs/<session_id>/results.csv", group_by="method,top_k")
```
