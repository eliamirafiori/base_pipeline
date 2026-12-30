# REQUIREMENTS — KFS Evaluation System for ICCV 2027

## 1. Goal

Build a simple, readable evaluation system to test Key Frame Selection (KFS)
methods, pipelines, and datasets for a VQA paper at ICCV 2027. The best
controlled configuration becomes the baseline to beat. A learnable KFS method
will be trained later on data saved by this system.

## 2. Scope

- **Flat codebase:** readable by anyone in 5 minutes. No YAML, no block
  pipelines, no hidden state, no magic dicts.
- **Active code lives in `source/`** (`src/` is the old tree/reference).
- **VSI-Bench first**, plus OpenEQA, HD-EPIC, Ego4D NLQ, Castle adapters.
- **SQLite database** storing per-frame metadata + CLIP embeddings.
- **Stage 2:** CLIP embeddings + cosine similarity + Top-K (Pipeline 1 only
  for now; Decision pipeline can be added later).
- **VLM:** Qwen/Qwen3-VL-4B-Instruct for answering (MC prompt includes the
  full option text).
- **Output:** CSV + streamed JSONL with one row per (method, top_k, video,
  question), plus an automatic method × top_k summary.
- **Cluster:** Python 3.12, NVIDIA A40 / CUDA 13.0 (or A100).

## 3. Pipelines

Only Pipeline 1 is implemented initially:

- **Pipeline 1 (CLIP Top-K):**
  1. KFS method samples keyframes from video (question-agnostic, Stage 1)
  2. CLIP embeds each keyframe → stored in SQLite with `features` column
  3. CLIP embeds the question → cosine similarity vs all frame vectors → Top-K
  4. Qwen answers using exactly those Top-K frames + question + options
  5. Score answer → stream to JSONL, write CSV
  6. Retrieval is filtered by `(video_id, kfs_method)`; rows persist for
     learnable-KFS training but KFS methods never see each other's frames

Pipeline 2 (Decision model, VLM Yes/No per frame) can be added later as a
simple alternative Stage 2.

## 4. Data contract

`Record`: `id, dataset, scene_name, question_type, question, options,
ground_truth, extra_answers, gt_window, task_type`

`Frame`: `image (PIL.Image), frame_idx, timestamp, sharpness, trigger_score,
motion_label, stage_reached`

SQLite `frames` table:
`video_id, frame_idx, timestamp, image_path, kfs_method, sharpness,
trigger_score, features (BLOB: CLIP embedding)`, primary key
`(video_id, frame_idx, kfs_method)`

## 5. Functional requirements

### FR-1 — KFS layer
- Nine classic methods: uniform, fourier, pixel_intensity, color_histogram,
  local_descriptor, lucas_kanade, farneback, quaternion_fourier, cascade
- `perform_kfs(video_source, method, max_frames=None, frame_stride=1) ->
  (frames, metrics)`
- Question-agnostic, deterministic

### FR-2 — Database
- SQLite database with `frames` table
- `features` column stores serialized L2-normalized embedding (BLOB, dynamic
  dimension inferred from byte length)
- One row per selected keyframe per video per KFS method; rows persist across
  methods and queries always filter by `(video_id, kfs_method)`

### FR-3 — Pipeline (CLIP Top-K)
- CLIP encodes frames once per (video, method) in batches; text once per
  question
- Cosine similarity ranks frames per question → Top-K selection
- Qwen answers using exactly the selected Top-K frames (chronological order) —
  no extra linspace downsampling
- Per-frame metadata in the VLM prompt is opt-in via `--include-frame-meta`
  (default: False)
- No contamination between KFS methods: all lookups filter by
  `(video_id, kfs_method)`, and DB rows are isolated by that key

### FR-4 — Datasets
- VSI-Bench, OpenEQA, Ego4D NLQ, HD-EPIC, Castle adapters
- `validate()` preflight checks files/schema before any model loads

### FR-5 — CLI
- `--dataset`, `--method` (repeatable or `all`), `--pipeline`,
  `--top-k` (default `8 16 32`), `--max-videos`, `--max-frames`, `--vlm`,
  `--clip`, `--clip-device`, `--answer-max-frames`, `--kfs-params`,
  `--frame-stride`, `--seed`, `--out`
- Dataset path flags: `--vsi-config`, `--annotations`, `--frames-dir`,
  `--clips-dir`
- `--kfs-params`: JSON dict of per-method parameter overrides (e.g. cascade
  `min_scene_change`, `min_flow_disp`), applied via `kfs.build_method()`.
- `--include-frame-meta`: include per-frame metadata (motion, sharpness,
  trigger score, stage reached) in the VLM prompt (default: False).
- Same videos, VLM, prompts and top-k list across all arms.

### FR-6 — Frame-rate ablation (temporal pacing)
- Support frame-stride subsampling to simulate different camera-motion paces
  in egocentric video (stride=1 keeps every frame, stride=2 keeps every other
  frame, etc.).
- Implemented via `iter_video_frames(frame_stride=N)` in `source/datasets.py`
  and `perform_kfs(..., frame_stride=N)`; exposed as CLI `--frame-stride N`.
- Original frame indices and timestamps are preserved across strides.
- Ablation grid: stride ∈ {1, 2, 4, 8} × KFS method × top-k.
- Reports accuracy, avg_kfs, keep_pct, ms_per_frame, diversity per stride.

### FR-7 — Reporting
- `runs/<session_id>/results.csv` — one row per (session, method, top_k,
  video_id, question_id). Columns: `session_id, method, top_k, video_id,
  question_id, question_type, prediction, ground_truth, accuracy, avg_kfs,
  keep_pct, ms_per_frame, diversity, runtime_sec, selected_frame_indices`
- `runs/<session_id>/results.jsonl` — one JSON object per question, streamed
  during the run (crash-safe)
- `runs/<session_id>/features.db` — persistent SQLite database with per-frame
  CLIP embeddings keyed by `(video_id, kfs_method)`
- Automatic method × top_k summary printed at end of every run

## 6. Metrics

- **Accuracy:** MC (0/1), numerical MRA, open QA token-F1 / LLM-match,
  temporal Hit@K
- **Efficiency:** avg_kfs, keep_pct, ms_per_frame, per-question runtime_sec
- **Quality:** diversity (1 - mean off-diagonal cosine similarity of the
  selected frames)

## 7. Non-functional

- No YAML files; no PyYAML dependency
- Python 3.12 compatible (also runs on local 3.10 `.venv`)
- Cluster/A40/A100 target (torch + transformers versions that work on CUDA 13.0)
- `tqdm` progress bars on long loops
- Models loaded once per run

## 8. Acceptance criteria

1. `python -m source.main --dataset vsi --method all --top-k 8 16 32 --max-videos 5`
   runs and writes `results.csv`, `results.jsonl`, `features.db`
2. All 9 KFS methods × Pipeline 1 × top-k `[8, 16, 32]` supported
3. Missing dataset paths fail during `validate()` before any GPU model loads
4. SQLite database contains rows with `features` populated and isolated by method
5. Frame-stride ablation runs without error for stride ∈ {1, 2, 4, 8}
   (verified by `tests/test_core.py`)
