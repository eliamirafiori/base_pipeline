# KFS baseline evaluation

Simple baseline for testing all classic Key Frame Selection (KFS) methods with
both keyframe-selection pipelines. Follows `DESIGN.md`; `src/test_kfs_topk.py`
and `src/test_kfs_jev.py` are the legacy reference.

## Layout

- `src/kfs.py` — 9 classic KFS methods + `perform_kfs()`
- `src/answering.py` — VLM loader, prompts, `ask_vlm()`
- `src/datasets.py` — `Record`, dataset adapters, validation, scorers
- `src/download.py` — dataset download/preflight helper
- `src/pipeline.py` — `topk` and `decision` pipelines
- `src/main.py` — flag-driven baseline runner
- `scripts/download_datasets.sh`, `scripts/install_cluster.sh`

## Install (pip, cluster/A100)

```bash
python -m pip install -r requirements.txt
# or: bash scripts/install_cluster.sh
```

## Download / prepare datasets

```bash
bash scripts/download_datasets.sh --dataset vsi --dry-run
bash scripts/download_datasets.sh --dataset vsi            # annotations
bash scripts/download_datasets.sh --dataset vsi --videos   # + video archives
bash scripts/download_datasets.sh --all --dry-run          # expected paths
```

Env vars: `HF_HOME`, `VSI_CACHE_DIR`, `OPENEQA_JSON`, `OPENEQA_FRAMES_DIR`,
`EGO4D_NLQ_JSON`, `EGO4D_CLIPS_DIR`, `DATA_ROOT`.

## Run the baseline

```bash
# All 9 KFS methods x both pipelines x top-k [8, 16, 32]
python -m src.main

# Select methods, pipeline and top-k budgets with flags
python -m src.main --method farneback --pipeline topk --top-k 8 16 32
python -m src.main --method uniform --method cascade --pipeline decision --max-videos 5

# Non-VSI datasets (annotations passed as flags)
python -m src.main --dataset openeqa --annotations data/open-eqa-v0.json --frames-dir data/frames
```

Useful flags: `--dataset`, `--vsi-config`, `--max-videos`, `--max-frames` (Stage-1
keyframe cap), `--vlm`, `--clip`, `--clip-device`, `--retrieval {topk,mmr,nms}`,
`--batch-size`, `--decision-max-frames`, `--answer-max-frames`, `--seed`, `--out`.
On a small GPU, lower `VLM_MIN_PIXELS`/`VLM_MAX_PIXELS` and frame/batch flags;
default budgets target an A100.

## Outputs

Each run writes `runs/<timestamp>/`:

- `report.md` — setup, results table with 95% bootstrap CIs, per-category accuracy
- `summary.csv` — one row per KFS method / pipeline / top-k
- `summary.json`, `per_question.jsonl`, `per_category.csv`
- `score_matrices/*.npz` — Stage-2 `Q x N` relevance/similarity scores for
  training a learnable KFS method later

## Checks

```bash
python -m pytest tests/ -q   # CPU-only, includes legacy Stage-1 regression check
```
