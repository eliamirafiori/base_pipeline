# DESIGN — flat KFS evaluation system

`REQUIREMENTS.md` says *what and why*; this file says *where and how*.

## 1. Rules

- Flat file layout: one responsibility per file, no nesting
- Linear execution: easy to read top-to-bottom, no hidden state
- No YAML, no block pipelines, no magic dicts, no decorators
- Pip + `python -m`; `tqdm` on long loops
- Every run writes `results.csv`, `results.jsonl`, and a SQLite `features.db`

## 2. Files (active code in `source/`)

| File | Responsibility |
|------|----------------|
| `source/kfs.py` | 9 classic KFS methods; `perform_kfs(video, method, max_frames, frame_stride)` |
| `source/datasets.py` | `Record`, `iter_video_frames(..., frame_stride)`, adapters, `validate()`, scorers |
| `source/db.py` | SQLite: save/load frames + `features` embeddings; `search_top_k()` filtered by method |
| `source/embedder.py` | Load CLIP once; `encode_frames()`, `embed_image()`, `embed_text()` |
| `source/vlm.py` | Load Qwen3-VL, `ask_vlm(frames, question, options, task_type, frame_meta_text, include_meta, max_frames)` |
| `source/evaluate.py` | `run_video_method(...)`, `run_sweep(...)`, `write_csv()`, JSONL streaming |
| `source/results.py` | CSV read/write, grouped summary with directional arrows |
| `source/main.py` | Flag-driven CLI, sweep loop, output files, automatic summary |
| `source/download.py` | Download/prepare dataset paths (`python -m source.download`) |

## 3. Dependency shape

```
kfs.py   datasets.py   db.py   embedder.py   vlm.py   results.py
  \           |          |          |           |          /
   \__________|__________|__________|___________|_________/
                            |
                       evaluate.py
                            |
                         main.py
```

`kfs.py` imports only `datasets.iter_video_frames`; the other leaf modules do
not import each other. `evaluate.py` wires them together; `main.py` only
parses flags and calls `evaluate.run_sweep()`.

## 4. Experiment flow (linear)

```
for video in dataset:
    for kfs_method in methods:
        keyframes = kfs.perform_kfs(video, method, frame_stride=N)   # Stage 1
        frame_embeds = embedder.encode_frames(keyframes)            # once
        save frames + embeddings to features.db (keyed by method)
        for question in video.questions:
            q_vec = embedder.embed_text(question)                   # once
            for top_k in top_k_list:
                ranked = cosine_similarity(q_vec, frame_embeds)    # Stage 2
                selected = ranked[:top_k] in chronological order
                answer = vlm.ask_vlm(selected, question, ...)       # Stage 3
                score = datasets.evaluate_record(...)               # Stage 4
                stream row to results.jsonl (+ collect for CSV)
print grouped method × top_k summary after run
```

- Retrieval filters SQLite by `(video_id, kfs_method)`, so methods never see
  each other's frames even though rows persist for future learnable KFS.
- Per-frame metadata in the VLM prompt is opt-in via `--include-frame-meta`
  (default `False`).
- `--frame-stride N` subsamples input frames before Stage 1 for temporal-pacing
  ablations; original timestamps are preserved.

## 5. CLI flags

```bash
python -m source.main                                          # all 9 methods x top-k [8,16,32]
python -m source.main --method farneback --top-k 16            # single method
python -m source.main --method uniform --method cascade --max-videos 10
python -m source.main --frame-stride 2 --method farneback --top-k 16
```

Flags: `--dataset`, `--method` (repeatable/`all`), `--pipeline`,
`--top-k` (default `8 16 32`), `--max-videos`, `--max-frames`, `--vlm`,
`--clip`, `--clip-device`, `--answer-max-frames`, `--kfs-params`,
`--include-frame-meta`, `--frame-stride`, `--seed`, `--out`, plus dataset path
flags `--vsi-config`, `--annotations`, `--frames-dir`, `--clips-dir`.

- `--kfs-params`: JSON dict of per-method parameter overrides, e.g.
  `--kfs-params '{"cascade": {"min_scene_change": 0.95, "min_flow_disp": 55.0}}'`
  Applied via `kfs.build_method(method_id, params)`.
- `--include-frame-meta`: Include per-frame metadata (motion, sharpness,
  trigger score, stage reached) in the VLM prompt (default: `False`).
- `--frame-stride`: Keep every N-th source frame (default: `1`).

## 6. Outputs

`runs/<session_id>/results.csv`:

| Column | Meaning |
|--------|---------|
| session_id | Unique session/run identifier |
| method | KFS method id |
| top_k | Number of frames retrieved |
| video_id | Deterministic `scene_name` |
| question_id | Question identifier |
| question_type | Question type (mc, numerical, open_qa, temporal_grounding) |
| prediction | VLM prediction string |
| ground_truth | Ground truth string |
| accuracy | Score (0.0–1.0) |
| avg_kfs | Keyframes selected per video |
| keep_pct | Selected fraction of input frames (%) |
| ms_per_frame | Stage 1 time per input frame (ms) |
| diversity | 1 - mean off-diagonal cosine similarity of selected frames |
| runtime_sec | Per-`top_k` selection + VLM time |
| selected_frame_indices | JSON list of selected frame indices (chronological) |

`runs/<session_id>/results.jsonl`:

- One JSON object per question/top_k row, appended immediately (crash-safe)

`runs/<session_id>/features.db`:

- SQLite database with `frames` table
- Columns: `video_id, frame_idx, timestamp, image_path, kfs_method, sharpness,
  trigger_score, features (BLOB: CLIP embedding)`
- Persistent, keyed by `(video_id, frame_idx, kfs_method)`; retrieval filters
  by `(video_id, kfs_method)` so methods are isolated

## 7. Environment

- Python 3.12, NVIDIA A40 / CUDA 13.0 (or A100); local `.venv` (3.10) for tests
- torch, transformers compatible with A40/CUDA 13.0
- Controlled VLM: `Qwen/Qwen3-VL-4B-Instruct`
- Controlled embedder: `openai/clip-vit-base-patch32` (512-dim)
- `VLM_MIN_PIXELS`, `VLM_MAX_PIXELS` env vars for pixel budget control
- `VLM_MAX_FRAMES` env var for answer frame budget (default: 128, no effective limit)
