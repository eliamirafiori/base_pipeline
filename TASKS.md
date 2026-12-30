# TASKS — KFS evaluation system (ICCV 2027)

Scope: flat, readable evaluation system. VSI-Bench first, then other datasets.
No learnable KFS yet (paused). No YAML files.

Code lives in `source/` (not `src/`).

## Ground rules

- [x] Flat file layout; readable in 5 minutes
- [x] No YAML, no block pipelines, no hidden state
- [x] Pip + `python -m`; `tqdm` on long loops
- [x] Every task ends with a check; only mark done after running it

---

## T1 — Foundation: `source/kfs.py`, `source/embedder.py`, `source/vlm.py`, `source/db.py`

- [x] `source/kfs.py`: 9 classic KFS methods ported from legacy `methods.py`/`cascade.py`
  - [x] `uniform`, `fourier`, `pixel_intensity`, `color_histogram`, `local_descriptor`
  - [x] `lucas_kanade`, `farneback`, `quaternion_fourier`, `cascade`
  - [x] `KFS_METHODS` registry, `DEFAULT_PARAMS`, `build_method()`, `perform_kfs()`
  - [x] `Frame` dataclass
- [x] `source/embedder.py`: Load CLIP once, `encode_frames()`, `embed_text()`
- [x] `source/vlm.py`: Load Qwen3-VL-4B-Instruct once, `ask_vlm()` with full option
  text, `frame_meta_text` + `include_meta` support, 0-frame blind VLM
- [x] `source/db.py`: SQLite `frames` table with `features` BLOB column (dynamic
  dim), save/load, method-isolated `search_top_k()`
- [x] **Check:** imports clean; CPU test loads CLIP and encodes images/text

## T2 — `source/datasets.py`: dataset adapters

- [x] `Record` dataclass
- [x] `iter_video_frames(..., frame_stride=N)`: mp4 (real fps), folders/PIL (default_fps=2.0)
- [x] Adapters: VSI-Bench, OpenEQA, Ego4D NLQ, HD-EPIC, Castle
- [x] `validate()` preflight on synthetic data for all adapters
- [x] Scorers: MC (dynamic option letters A–E + option-text fallback), numerical MRA,
  token-F1, temporal Hit@K
- [x] **Check:** `python -m pytest tests/test_core.py -q` passes

## T3 — `source/evaluate.py`: single experiment runner

- [x] `run_video_method(video_source, scene_questions, kfs_method_id, top_k_values,
  clip_bundle, llm_bundle, db_conn, video_id, session_id, max_frames,
  max_answer_frames, kfs_params, include_meta, jsonl_path, frame_stride) -> list[dict]`
- [x] Stage 1: KFS selects keyframes once per (video, method)
- [x] Stage 2: CLIP cosine similarity → Top-K per question (chronological)
- [x] Stage 3: Qwen answers with optional frame metadata
- [x] Stage 4: score, diversity, per-top_k runtime + stream to JSONL per row
- [x] SQLite `features` column populated once per (video, method)
- [x] DB rows persist; method isolation via `(video_id, kfs_method)` queries
- [x] **Check:** stub-model test verifies keys, diversity, runtime, JSONL, DB

## T4 — `source/main.py`: flag-driven CLI

- [x] Flags: `--dataset`, `--method`, `--pipeline`, `--top-k`, `--max-videos`,
  `--max-frames`, `--vlm`, `--clip`, `--clip-device`, `--answer-max-frames`,
  `--kfs-params`, `--include-frame-meta`, `--frame-stride`, `--seed`, `--out`,
  plus dataset path flags
- [x] Loop: dataset → video → method → top-k → question
- [x] `tqdm` progress bars
- [x] Writes `results.csv` and `results.jsonl` (streamed per question)
- [x] Automatic method × top_k summary printed at end of run
- [x] **Check:** `python -m source.main --help` shows all flags

## T5 — VSI baseline run (5+ videos)

- [ ] `python -m source.main --dataset vsi --method all --top-k 8 16 32 --max-videos 5`
  completes and writes `results.csv` + `results.jsonl` + `features.db`
- [x] SQLite database created with `features` column populated (verified by unit test)
- [x] CSV columns / JSONL / summary verified by unit test
- [ ] **Check:** full 5-video GPU run pending on cluster

## T6 — Dataset adapters

- [x] OpenEQA adapter
- [x] HD-EPIC adapter
- [x] Ego4D adapter
- [x] Castle adapter
- [x] **Check:** each adapter's `validate()` works on synthetic data

## T7 — Frame-rate ablation (temporal pacing)

- [x] `iter_video_frames(frame_stride=N)` in `source/datasets.py`
- [x] `perform_kfs(..., frame_stride=N)` in `source/kfs.py`
- [x] `--frame-stride` CLI flag in `source/main.py`
- [x] Ablation grid: stride ∈ {1, 2, 4, 8} × KFS method × top-k
- [x] **Check:** stride ablation test passes for strides 1, 2, 4, 8

## T8 — Learnable KFS (paused)

- [ ] Not started — will train on persisted SQLite `features` data later
