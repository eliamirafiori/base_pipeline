# TASKS — baseline implementation plan

Scope: **baseline only** — 9 classic KFS methods × 2 pipelines (`topk`, `decision`) × `top_k = [8, 16, 32]`, driven by CLI flags (no YAML files). A learnable KFS method will be built from scratch after this baseline.

Read `REQUIREMENTS.md` (what/why), `DESIGN.md` (where), `AGENTS.md` (traps). `src/test_kfs_*.py`, `src/methods.py`, `src/cascade.py`, `src/base.py`, `src/datasets_kfs.py` stay untouched as the legacy reference.

## Ground rules

- [x] Six core files + `main.py`; no YAML config files, no `cli/` or `core/`.
- [x] PEP 8, plain classes/lists; no decorators or metaprogramming.
- [x] Pip + `python -m`; `tqdm` on long loops; each run writes `report.md` + `summary.csv`.
- [x] Every task ends with a check; only mark it done after running the check.

---

## T0 — Environment (pip / A100)

- [x] `requirements.txt` + `scripts/install_cluster.sh` (pip only; no PyYAML/UV).
- [x] Fix blocked VLM imports with an explicit loader fallback chain in `src/answering.py`.
  - [x] Includes `Qwen2VLForConditionalGeneration` for Transformers 4.45.2.
  - [x] Recorded in `DESIGN.md` §7.
- [x] A100-safe pixel/frame defaults, configurable via env/flags (`VLM_MIN_PIXELS`, `VLM_MAX_PIXELS`, `--answer-max-frames`, `--decision-max-frames`, `--batch-size`, `--clip-device cpu`).
- [x] **Check:** `.venv/bin/python -c "import torch, cv2, transformers, datasets, tqdm, scipy"` → `torch 1.13.1+cu117 cuda True transformers 4.45.2`.
- [ ] **Check:** `git grep -n yaml -- '*.py' '*.md' '*.sh' '*.txt'` returns no source/YAML remnants outside `requirements_old.txt`.

## T1 — `src/datasets.py`

- [x] `Record` schema, `iter_video_frames()`, `load_records()`, `iter_videos()`.
  - [x] Timestamp rule: real fps for `.mp4`, `idx / 2.0` for folders/PIL lists.
- [x] Adapters: `vsi`, `openeqa`, `ego4d_nlq`, plus generic `hd_epic` / `castle`.
- [x] `validate()` preflight before any model load; scorers (MC, MRA, F1, LLM-match, Hit@K).
- [x] **Check:** `python -m pytest tests/test_core.py -q` (adapter/scorer/frame-source tests).
- [ ] **Check:** missing annotation/video path → `validate()` returns `(False, [...])` before any GPU model loads (REQ Acceptance #3).

## T2 — `src/kfs.py` (researcher-facing KFS)

- [x] `KFSMethod` base + 9 classic methods ported unchanged from legacy.
  - [x] `uniform`, `fourier`, `pixel_intensity`, `color_histogram`, `local_descriptor`
  - [x] `lucas_kanade`, `farneback`, `quaternion_fourier`, `cascade`
- [x] `KFS_METHODS`, `DEFAULT_PARAMS`, `build_method()`, `perform_kfs()` (`Frame` + metrics).
- [x] Stage 1 question-agnostic and deterministic; uniform stride locked to 30.
- [x] **Check:** `python -m pytest tests/test_legacy_compare.py -q` → exact frame-index/score match on 5 VSI videos (60 sampled frames each).

## T3 — `src/answering.py`

- [x] `load_vlm()` loaded once per run; `ask_vlm()` with chronological keyframes.
- [x] Centralized prompts (`mc`, `numerical`, `open_qa`, `relevance`) + `prompt_signature()`.
- [x] OpenEQA LLM-match judge reuses the answer VLM text-only.
- [ ] **Check (A100):** default-budget Qwen2-VL load/answer (verified locally with reduced pixel budget).

## T4 — `src/pipeline.py`

- [x] Ordered blocks: `kfs`, `embed`, `select_topk`, `select_decision`, `answer`, `score`.
  - [x] `topk`: `[kfs, embed, select_topk, answer, score]` (CLIP topk/mmr/nms).
  - [x] `decision`: `[kfs, select_decision, answer, score]` (VLM Yes/No logits).
- [x] Both selection stages save full `Q x N` score matrices as `.npz`.
- [x] Subset answer cache across top-k budgets; chronological frame order.
- [x] **Check:** `python -m pytest tests/test_core.py -q` (both pipelines, stubbed CLIP/VLM on CPU).

## T5 — `src/download.py` + `scripts/download_datasets.sh`

- [x] `python -m src.download --dataset vsi [--config debiased] [--videos] [--dry-run]`.
- [x] Shell wrapper honoring `HF_HOME`, `VSI_CACHE_DIR`, `OPENEQA_JSON`, `OPENEQA_FRAMES_DIR`, `EGO4D_NLQ_JSON`, `EGO4D_CLIPS_DIR`, `DATA_ROOT`.
- [x] **Check:** `bash scripts/download_datasets.sh --all --dry-run --python .venv/bin/python` prints all paths; VSI annotation download succeeded.

## T6 — `src/main.py` (simple, flag-driven)

- [x] Flags: `--method` (repeatable/`all`), `--pipeline {topk,decision,both}`, `--top-k 8 16 32`, `--dataset`, `--max-videos`, `--max-frames`, `--vlm`, `--clip`, `--seed`, `--out`, dataset path flags, budget flags.
- [x] Loop: pipeline → KFS method → video → top-k, with `tqdm` bars.
- [x] Seeded 95% bootstrap CIs; `report.md`, `summary.csv`, `summary.json`, `per_question.jsonl`, `per_category.csv`, `score_matrices/*.npz`.
- [x] **Check:** `VLM_MIN_PIXELS=50176 VLM_MAX_PIXELS=50176 python -m src.main --method uniform --pipeline both --top-k 8 16 --max-videos 1 --clip-device cpu --answer-max-frames 2 --decision-max-frames 4 --batch-size 2` → completed both pipelines and wrote all outputs.
- [ ] **Check:** all arms share same videos/VLM/prompts/top-k/seed (controlled comparison, REQ Acceptance #4).

## T7 — `tests/`

- [x] `tests/test_core.py` — flags, Frame schema, adapters, scorers, bootstrap CI, both pipelines with stub models (CPU-only).
- [x] `tests/test_legacy_compare.py` — Stage-1 regression against legacy scripts.
- [x] **Check:** `python -m pytest tests/ -q` → `11 passed`.

## T8 — Full baseline sweep (cluster / A100)

- [x] CLI supports all 9 methods × both pipelines × `[8, 16, 32]` in one command: `python -m src.main`.
- [ ] Run full baseline on VSI (and other available datasets) on A100.
- [ ] Inspect aggregate `report.md` / `summary.csv` and document the best controlled baseline before building learned KFS.
- [ ] **Check:** full baseline report + CSV produced on cluster (REQ Acceptance #1).