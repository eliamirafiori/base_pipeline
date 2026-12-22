# AGENTS.md

## Read first
- `REQUIREMENTS.md` is the canonical spec for the baseline (9 KFS methods × 2 pipelines × 5 datasets).
- `DESIGN.md` is the concrete module layout (6 flat core files + `main.py`, CLI flags only, no YAML). Read it before changing structure.
- `TASKS.md` is the ordered checklist plan; follow it in order and run each check before marking a task done.
- `README.md` result tables are historical: they mix 5-video and 274-video subsets and different VLMs. Not one comparable baseline.
- `NOTES.md` explains why the uniform baseline stride must be locked (it drifted step=30 → step=60 between reported runs).

## Environment (non-obvious)
- Use `.venv/bin/python` (symlink to `base_pipeline` conda env, Python 3.10.22, torch 1.13.1+cu117, transformers 4.45.2). Default `python` is 3.14 with no torch; `uv` is not installed.
- `requirements.txt` targets cluster/A100 pip installs; local GTX 980 Ti (6 GB, sm_52) needs reduced pixels/frames via env/flags (`VLM_MIN_PIXELS`, `VLM_MAX_PIXELS`, `--answer-max-frames`, `--decision-max-frames`, `--batch-size`, `--clip-device cpu`).
- Legacy scripts import `AutoModelForImageTextToText` / `AutoModelForMultimodalLM`, missing in transformers 4.30.2 and 4.45.1; new `src/answering.py` uses an explicit `Qwen2VLForConditionalGeneration` fallback chain.
- New code uses `from src...` imports: run modules from repo root (`python -m src.main ...`). Legacy scripts use top-level imports (`from base import ...`): run them directly or add `src/` to `sys.path`.
- Verification commands: `python -m pytest tests/ -q`, `bash scripts/download_datasets.sh --all --dry-run`, `python -m src.main --method uniform --pipeline both --max-videos 1 ...`.

## Data / cache layout
- `src/assets/` and `vsi_videos/` are gitignored local data. Don't delete or commit them.
- `TOKENS.md` is gitignored and contains credentials. Never echo or commit it.
- VSI videos download lazily while iterating `iter_videos()`, not at `load_records()`; controlled by `VSI_CACHE_DIR` (default `./vsi_videos`). OpenEQA: `OPENEQA_JSON` / `OPENEQA_FRAMES_DIR`; Ego4D: `EGO4D_NLQ_JSON` / `EGO4D_CLIPS_DIR`.
- Timestamps use real fps for `.mp4`, but `idx / 2.0` for frame folders / PIL lists (`iter_video_frames(default_fps=2.0)`).
- `datasets_kfs.load_benchmark()` supports only `vsi`, `openeqa`, `ego4d_nlq`; `src/datasets.py` adds generic HD-EPIC/Castle adapters.
- VSI config `unbiased` currently points at the same `test_debiased.parquet` as `debiased`; not a distinct split.

## Evaluation quirks
- `src/kfs.py` ports the duplicated Stage-1 `perform_kfs()` from both legacy scripts; `tests/test_legacy_compare.py` verifies exact index/score matches.
- `test_kfs_topk.py` = Pipeline 1 (CLIP topk/mmr/nms); `test_kfs_jev.py` = Pipeline 2 (VLM Yes/No relevance logits). Stage 2 of Pipeline 2 does not use CLIP.
- `--save-json` in legacy scripts logs only the largest `--top-k`; baseline `main.py` writes `per_question.jsonl` for every top-k.
- `src/main.py` writes Stage-2 score matrices to `runs/<timestamp>/score_matrices/*.npz` — keep these as training data for the future learnable KFS method.
- OpenEQA LLM-match judge reuses the answer VLM in text-only mode; changing the VLM changes the metric, not just the model.
- Ego4D support is NLQ temporal grounding only: score is Temporal Hit@K over selected frame timestamps, no VLM answer.
- `load_vlm()` uses `match` statements: Python ≥3.10 required.

## Working rules
- Preserve KFS implementations in `src/base.py`, `src/methods.py`, `src/cascade.py`; extend `src/kfs.py` by wrapping/registering rather than editing legacy algorithms.
- Keep comparisons controlled: identical video subset, VLM, prompts, top-K list, and uniform stride across all arms; record flags + seed in `summary.json`.
