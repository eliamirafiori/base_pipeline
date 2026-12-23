# REQUIREMENTS — KFS Evaluation System for ICCV 2027

## 1. Goal

Build a simple, readable evaluation system to test Key Frame Selection (KFS)
methods, pipelines, and datasets for a VQA paper at ICCV 2027. The best
controlled configuration becomes the baseline to beat. A learnable KFS method
will be trained later on data saved by this system.

## 2. Scope

- **Flat codebase:** readable by anyone in 5 minutes. No YAML, no block
  pipelines, no hidden state, no magic dicts.
- **VSI-Bench first**, then OpenEQA, HD-EPIC, Ego4D, Castle.
- **SQLite database** storing per-frame metadata + CLIP embeddings.
- **Stage 2:** CLIP embeddings + cosine similarity + Top-K (Pipeline 1 only
  for now; Decision pipeline can be added later).
- **VLM:** Qwen2-VL-2B-Instruct for answering.
- **Output:** simple CSV with one row per (method, top_k, video, question).
- **Cluster:** Python 3.12, NVIDIA A100.

## 3. Pipelines

Only Pipeline 1 is implemented initially:

- **Pipeline 1 (CLIP Top-K):**
  1. KFS method samples keyframes from video (question-agnostic, Stage 1)
  2. CLIP embeds each keyframe → stored in SQLite with `features` column
  3. CLIP embeds the question → cosine similarity vs all frame vectors → Top-K
  4. Qwen answers using exactly those Top-K frames + question + options
  5. Score answer → log to CSV
  6. DB flushed after each (video, method) — clean slate for next KFS method

Pipeline 2 (Decision model, VLM Yes/No per frame) can be added later as a
simple alternative Stage 2.

## 4. Data contract

`Record`: `id, dataset, scene_name, question_type, question, options,
ground_truth, extra_answers, gt_window, task_type`

`Frame`: `image (PIL.Image), frame_idx, timestamp, sharpness, trigger_score,
motion_label, stage_reached`

SQLite `frames` table:
`video_id, frame_idx, timestamp, image_path, kfs_method, sharpness,
trigger_score, features (BLOB: CLIP embedding)`

## 5. Functional requirements

### FR-1 — KFS layer
- Nine classic methods: uniform, fourier, pixel_intensity, color_histogram,
  local_descriptor, lucas_kanade, farneback, quaternion_fourier, cascade
- Single `select(video) -> list[Frame]` interface per method
- Question-agnostic, deterministic

### FR-2 — Database
- SQLite database with `frames` table
- `features` column stores serialized CLIP embedding (BLOB)
- One row per selected keyframe per video per KFS method

### FR-3 — Pipeline (CLIP Top-K)
- CLIP encodes frames and questions once per (video, method) for frames, per question for questions
- Cosine similarity ranks frames per question → Top-K selection
- Qwen answers using exactly the selected Top-K frames — no extra downsampling
- VLM prompt includes per-frame metadata (motion label, sharpness, trigger score, stage reached)
- DB flushed after each (video, method) — zero contamination between KFS methods
### FR-4 — Datasets
- VSI-Bench adapter first (setup, validate, load_records, iter_videos)
- OpenEQA, HD-EPIC, Ego4D, Castle added later
- `validate()` preflight checks files before any model loads

### FR-5 — CLI
- `--dataset`, `--method` (repeatable or `all`), `--pipeline`,
  `--top-k` (default `8 16 32`), `--max-videos`, `--vlm`, `--clip`,
  `--clip-device`, `--answer-max-frames`, `--kfs-params`, `--seed`, `--out`
- `--kfs-params`: JSON dict of per-method parameter overrides (e.g. cascade
  `min_scene_change`, `min_flow_disp`), applied via `kfs.build_method()`.
- Same videos, VLM, prompts and top-k list across all arms.

### FR-6 — Reporting
- `runs/<session_id>/results.csv` — one row per (session, method, top_k, video_id, question_id)
- Columns: `session_id, method, top_k, video_id, question_id, accuracy, avg_kfs,
  keep_pct, ms_per_frame, diversity, runtime_sec`

## 6. Metrics

- **Accuracy:** MC (0/1), numerical MRA, open QA token-F1 / LLM-match,
  temporal Hit@K
- **Efficiency:** avg_kfs, keep_pct, ms_per_frame, runtime_sec
- **Quality:** diversity (1 - mean off-diagonal cosine similarity)

## 7. Non-functional

- No YAML files; no PyYAML dependency
- Python 3.12 compatible
- Cluster/A100 target (torch + transformers versions that work on A100)
- `tqdm` progress bars on long loops
- Models loaded once per run

## 8. Acceptance criteria

1. `python -m src.main --dataset vsi --method all --top-k 8 16 32 --max-videos 5`
   runs and writes `results.csv`
2. All 9 KFS methods × both pipelines × top-k `[8, 16, 32]` supported
3. Missing dataset paths fail during `validate()` before any GPU model loads
4. SQLite database created with `features` column populated