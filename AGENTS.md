# AGENTS.md

## Read first
- `REQUIREMENTS.md` is the canonical spec for the baseline (9 KFS methods × Pipeline 1 × 5 datasets).
- `DESIGN.md` is the concrete module layout (flat files in `source/`, CLI flags only, no YAML). Read it before changing structure.
- `TASKS.md` is the ordered checklist plan; follow it in order and run each check before marking a task done.
- `README.md` has usage commands and output layout.
- `NOTES.md` explains why the uniform baseline stride must be locked (it drifted step=30 → step=60 between reported runs).

## Environment (non-obvious)
- Use `.venv/bin/python` (symlink to `base_pipeline` conda env, Python 3.10.22, torch 1.13.1+cu117, transformers 4.45.2). Default `python` is 3.14 with no torch; `uv` is not installed.
- `requirements.txt` targets cluster/A100 pip installs; local GTX 980 Ti (6 GB, sm_52) needs reduced pixels/frames via env/flags (`VLM_MIN_PIXELS`, `VLM_MAX_PIXELS`, `--answer-max-frames`, `--clip-device cpu`).
- Active code uses `from source...` imports: run modules from repo root (`python -m source.main ...`). `src/` is the old tree/reference and `legacy/` holds original scripts.
- Verification commands: `.venv/bin/python -m pytest tests/ -q`, `bash scripts/download_datasets.sh --all --dry-run`, `.venv/bin/python -m source.main --help`.

## Data / cache layout
- `source/assets/` (if present) and `vsi_videos/` are gitignored local data. Don't delete or commit them.
- `TOKENS.md` is gitignored and contains credentials. Never echo or commit it.
- VSI videos download lazily while iterating `iter_videos()`, not at `load_records()`; controlled by `VSI_CACHE_DIR` (default `./vsi_videos`). OpenEQA: `OPENEQA_JSON` / `OPENEQA_FRAMES_DIR`; Ego4D: `EGO4D_NLQ_JSON` / `EGO4D_CLIPS_DIR`.
- Timestamps use real fps for `.mp4`, but `idx / 2.0` for frame folders / PIL lists (`iter_video_frames(default_fps=2.0)`). `--frame-stride N` preserves original source indices/timestamps.
- `VSI_CONFIGS` in `source/datasets.py`: `debiased`, `unbiased`, `pruned`, `full`. `unbiased` currently points at the same `test_debiased.parquet` as `debiased`.

## Evaluation quirks
- `source/kfs.py` carries the 9 classic methods; keep algorithm changes minimal and register new methods in `KFS_METHODS`.
- `source/embedder.py` holds CLIP; `source/vlm.py` holds Qwen3-VL + prompts (full option text included).
- `source/evaluate.py` streams each row to `results.jsonl`; `source/main.py` writes `results.csv` and `features.db`.
- `features.db` persists frames/embeddings keyed by `(video_id, frame_idx, kfs_method)`; all retrieval filters by `(video_id, kfs_method)` for zero contamination between methods.
- Frame metadata in VLM prompt is opt-in via `--include-frame-meta` (default false).
- OpenEQA LLM-match judge reuses the answer VLM in text-only mode; changing the VLM changes the metric, not just the model.
- Ego4D support is NLQ temporal grounding only: score is Temporal Hit@K over selected frame timestamps.

## Working rules
- Preserve legacy KFS reference files in `legacy/` and `src/{base,methods,cascade,datasets_kfs}.py`; don't edit them.
- Keep comparisons controlled: identical video subset, VLM, prompts, top-K list, and uniform stride across all arms; record flags + seed in run outputs.
