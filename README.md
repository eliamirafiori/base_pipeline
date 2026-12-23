# KFS evaluation system (ICCV 2027)

Flat, readable evaluation system for testing Key Frame Selection (KFS) methods,
pipelines, and datasets. Designed to be understood in 5 minutes.

## File layout

```
src/
  kfs.py          # 9 classic KFS methods (select video -> keyframes)
  datasets.py     # Record, VSI adapter, validate(), scorers
  db.py           # SQLite: frames table with CLIP `features` column
  clip.py         # CLIP loader, encode frames/questions
  llm.py          # Qwen2-VL loader, ask_vlm()
  evaluate.py     # run_one(video, method, top_k) -> score + metrics
  main.py         # CLI: --method, --pipeline, --top-k, --max-videos, ...
```

Legacy reference (untouched): `src/base.py`, `src/methods.py`, `src/cascade.py`,
`src/datasets_kfs.py`.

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
python -m src.main --dataset vsi --method all --top-k 8 16 32 --max-videos 5

# Single method, single top-k
python -m src.main --dataset vsi --method farneback --top-k 16

# Multiple specific methods
python -m src.main --method uniform --method cascade --max-videos 10

# Reduce pixel/frame budget for small GPUs
VLM_MIN_PIXELS=50176 VLM_MAX_PIXELS=50176 python -m src.main \
  --dataset vsi --method uniform --top-k 8 --max-videos 1 \
  --clip-device cpu --answer-max-frames 2

# Fine-tune cascade parameters for VSI-Bench
python -m src.main --dataset vsi --method cascade --top-k 8 16 32 \
  --max-videos 5 \
  --kfs-params '{"cascade": {"min_scene_change": 0.95, "min_flow_disp": 55.0}}'

# Fine-tune fourier threshold
python -m src.main --dataset vsi --method fourier --top-k 8 16 32 \
  --max-videos 5 \
  --kfs-params '{"fourier": {"threshold": 0.45, "blur_thresh": 12.0}}'
```

## Run the baseline on a cluster (background)

```bash
# Using nohup (simple background run)
nohup .venv/bin/python -m src.main \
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
.venv/bin/python -m src.main \
  --dataset vsi --method all --top-k 8 16 32 --max-videos 5 \
  --out runs/vsi_baseline
EOF
```

## Outputs

Each run writes `runs/<session_id>/`:

- `results.csv` — one row per (session, method, top_k, video_id, question_id)
  Columns: `session_id, method, top_k, video_id, question_id, accuracy,
  avg_kfs, keep_pct, ms_per_frame, diversity, runtime_sec`
- `features.db` — SQLite database with per-frame CLIP embeddings
  (linked via `video_id` + `kfs_method`, flushed between KFS methods)

## Run tests

```bash
python -m pytest tests/ -q
```

## Analyze results

Two utility functions are available in `src/main.py`:

```bash
# Print individual results sorted by a metric
python -c "from src.main import read_results; read_results('runs/<session_id>/results.csv')"
python -c "from src.main import read_results; read_results('runs/<session_id>/results.csv', sort_by='runtime_sec', ascending=True)"

# Summarize by method (averages across videos/questions)
python -c "from src.main import summarize_results; summarize_results('runs/<session_id>/results.csv')"
python -c "from src.main import summarize_results; summarize_results('runs/<session_id>/results.csv', group_by='method,top_k')"
```

Column arrows: `↑` = higher is better, `↓` = lower is better.

**Automatic summary:** Every run of `python -m src.main` automatically prints a
method × top_k accuracy table at the end, so you can immediately see which
combination performs best without running a second command.

## No YAML

There are no YAML config files anywhere. All configuration is via CLI flags.