# DESIGN — flat KFS evaluation system

`REQUIREMENTS.md` says *what and why*; this file says *where and how*.

## 1. Rules

- Flat file layout: one responsibility per file, no nesting
- Linear execution: easy to read top-to-bottom, no hidden state
- No YAML, no block pipelines, no magic dicts, no decorators
- Pip + `python -m`; `tqdm` on long loops
- Every run writes `results.csv` and a SQLite database

## 2. Files

| File | Responsibility |
|------|----------------|
| `src/kfs.py` | 9 classic KFS methods; `select(video) -> list[Frame]` |
| `src/datasets.py` | `Record`, VSI adapter, `validate()`, scorers |
| `src/db.py` | SQLite: save/load frames + `features` embeddings |
| `src/clip.py` | Load CLIP, encode frames → vectors, encode questions → vectors |
| `src/llm.py` | Load Qwen3-VL, `ask_vlm(frames, question, options) -> answer` |
| `src/evaluate.py` | `run_one(video, kfs_method, top_k) -> score + metrics` |
| `src/main.py` | CLI flags, sweep loop, CSV output |

## 3. Dependency shape

```
kfs.py      datasets.py     db.py         llm.py
   \            |               |            |
    \___________|_______________|____________/
                         |
                    evaluate.py
                         |
                      main.py
```

`kfs.py`, `datasets.py`, `db.py`, `llm.py` do not import each other.
`evaluate.py` imports all four. `main.py` imports `evaluate.py` and `datasets.py`.

## 4. Experiment flow (linear)

```
for video in load_dataset():
    for kfs_method in KFS_METHODS:
        keyframes = kfs_method.select(video)           # Stage 1
        save_to_db(video_id, keyframes)                 # store + CLIP features
        for question in video.questions:
            top_k_ids = clip_top_k(db, question, k)     # Stage 2: cosine similarity
            frames = db.load(top_k_ids)
            answer = llm.ask_with_meta(frames, question, options, frame_meta)  # Stage 3: VLM answers with frame metadata
            score = scorer(answer, question)            # Stage 4: metric
            log_result(...)
        flush_db(video_id, kfs_method)                  # Stage 5: clean slate
```

CLIP does Stage 2 (cosine similarity selection), the VLM does Stage 3 (answering).
The VLM prompt includes per-frame metadata (motion label, sharpness, trigger score, stage reached)
so it can weight high-motion/high-saliency frames more heavily.
DB is flushed between KFS methods to prevent contamination.

## 5. CLI flags

```bash
python -m src.main                                          # all 9 methods x top-k [8,16,32]
python -m src.main --method farneback --top-k 16            # single method
python -m src.main --method uniform --method cascade --max-videos 10
```

Flags: `--dataset`, `--method` (repeatable/`all`), `--pipeline`,
`--top-k` (default `8 16 32`), `--max-videos`, `--vlm`, `--clip`,
`--clip-device`, `--answer-max-frames`, `--kfs-params`, `--seed`, `--out`.

- `--kfs-params`: JSON dict of per-method parameter overrides, e.g.
  `--kfs-params '{"cascade": {"min_scene_change": 0.95, "min_flow_disp": 55.0}}'`
  Applied via `kfs.build_method(method_id, params)`.

## 6. Outputs

`runs/<session_id>/results.csv`:

| Column | Meaning |
|--------|---------|
| session_id | Unique session/run identifier |
| method | KFS method id |
| top_k | Number of frames retrieved |
| video_id | Video identifier |
| question_id | Question identifier |
| accuracy | Score (0.0–1.0) |
| avg_kfs | Average keyframes selected per video |
| keep_pct | Compression ratio (%) |
| ms_per_frame | Stage 1 time per input frame (ms) |
| diversity | 1 - mean off-diagonal cosine similarity |
| runtime_sec | End-to-end seconds per video |

SQLite database: `runs/<session_id>/features.db` with `frames` table
(frame metadata, no CLIP embeddings needed for VLM-driven selection).

## 7. Environment

- Python 3.12, NVIDIA A100
- torch, transformers compatible with A100 (no legacy `AutoModelForImageTextToText`)
- Controlled VLM: `Qwen/Qwen3-VL-4B-Instruct`
- `VLM_MIN_PIXELS`, `VLM_MAX_PIXELS` env vars for pixel budget control