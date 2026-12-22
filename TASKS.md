# TASKS — KFS evaluation system (ICCV 2027)

Scope: flat, readable evaluation system. VSI-Bench first, then other datasets.
No learnable KFS yet (paused). No YAML files.

## Ground rules

- [ ] Flat file layout; readable in 5 minutes
- [ ] No YAML, no block pipelines, no hidden state
- [ ] Pip + `python -m`; `tqdm` on long loops
- [ ] Every task ends with a check; only mark done after running it

---

## T1 — Foundation: `src/kfs.py`, `src/clip.py`, `src/llm.py`, `src/db.py`

- [ ] `src/kfs.py`: 9 classic KFS methods ported from legacy `methods.py`/`cascade.py`
  - [ ] `uniform`, `fourier`, `pixel_intensity`, `color_histogram`, `local_descriptor`
  - [ ] `lucas_kanade`, `farneback`, `quaternion_fourier`, `cascade`
  - [ ] `KFS_METHODS` registry, `DEFAULT_PARAMS`, `build_method()`, `perform_kfs()`
  - [ ] `Frame` dataclass
- [ ] `src/clip.py`: Load CLIP once, `encode_frames()`, `encode_text()`
- [ ] `src/llm.py`: Load Qwen2-VL-2B-Instruct once, `ask_vlm()`
- [ ] `src/db.py`: SQLite `frames` table with `features` BLOB column; save/load
- [ ] **Check:** `python -c "from src import kfs, clip, llm, db"` imports cleanly

## T2 — `src/datasets.py`: VSI-Bench adapter

- [ ] `Record` dataclass
- [ ] `iter_video_frames()`: mp4 (real fps), folders/PIL (default_fps=2.0)
- [ ] VSI adapter: `load_records()`, `iter_videos()`, `validate()`
- [ ] Scorers: MC, numerical MRA, token-F1, temporal Hit@K
- [ ] **Check:** `python -m pytest tests/test_datasets.py -q` passes (synthetic VSI)

## T3 — `src/evaluate.py`: single experiment runner

- [ ] `run_one(video, kfs_method, top_k) -> dict` with score + metrics
- [ ] Stage 1: KFS selects keyframes
- [ ] Stage 2: CLIP cosine similarity → Top-K
- [ ] Stage 3: Qwen answers
- [ ] Stage 4: score + log to CSV
- [ ] SQLite `features` column populated with CLIP embeddings
- [ ] **Check:** `run_one` returns correct keys on synthetic video

## T4 — `src/main.py`: flag-driven CLI

- [ ] Flags: `--dataset`, `--method`, `--pipeline`, `--top-k`, `--max-videos`,
  `--vlm`, `--clip`, `--seed`, `--out`
- [ ] Loop: dataset → video → method → top-k → question
- [ ] `tqdm` progress bars
- [ ] Writes `results.csv` with all required columns
- [ ] **Check:** `python -m src.main --help` shows all flags

## T5 — VSI baseline run (5 videos)

- [ ] `python -m src.main --dataset vsi --method all --top-k 8 16 32 --max-videos 5`
  completes and writes `results.csv`
- [ ] SQLite database created with `features` column populated
- [ ] **Check:** CSV has correct columns and non-empty rows

## T6 — Other dataset adapters

- [ ] OpenEQA adapter
- [ ] HD-EPIC adapter
- [ ] Ego4D adapter
- [ ] Castle adapter
- [ ] **Check:** each adapter's `validate()` works on synthetic data

## T7 — Learnable KFS (paused)

- [ ] Not started — will train on saved SQLite `features` data later