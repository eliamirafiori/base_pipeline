# REQUIREMENTS — KFS baseline evaluation study

## 1. Context

Paper-grade baseline for comparing Key Frame Selection (KFS) methods across two keyframe-selection pipelines and five datasets. The best controlled configuration becomes the reference that a future learnable KFS method must beat. `src/test_kfs_topk.py`, `src/test_kfs_jev.py`, `src/methods.py`, `src/cascade.py`, `src/base.py`, `src/datasets_kfs.py` are the legacy reference; their algorithms are preserved unchanged.

This codebase is the **baseline only**: 9 classic KFS methods × both pipelines (`topk`, `decision`) × top-k `[8, 16, 32]`, driven by CLI flags. No YAML/config files anywhere. No learned KFS yet.

## 2. Decisions

| Topic | Decision |
| --- | --- |
| Experiment definition | CLI flags only (`python -m src.main ...`); no YAML config files |
| Baseline | Controlled comparison of all 9 KFS methods × both pipelines; best empirical arm documented after the full sweep |
| Statistics | Seeded 95% bootstrap confidence interval over questions |
| Install/workflow | Pip + `python -m`, cluster/A100 target; legacy UV/config files removed |
| Legacy scripts | Kept untouched as the regression oracle (`tests/test_legacy_compare.py`) |
| Uniform baseline stride | Locked at `step=30` (see `NOTES.md`); drift between runs is a regression |

## 3. Pipelines

Both pipelines share Stage 1 (question-agnostic KFS) and Stages 3–4 (VLM answer + task scorer); they differ in how keyframes are selected.

- **Pipeline 1 (`--pipeline topk`):** KFS keyframes → CLIP embeddings → Top-K / MMR / NMS retrieval by question similarity → VLM answer. Reference: `src/test_kfs_topk.py`.
- **Pipeline 2 (`--pipeline decision`):** KFS keyframes → per-frame Yes/No relevance logits from a VLM → Top-K by relevance probability → VLM answer. Reference: `src/test_kfs_jev.py`. Stage 2 does not use CLIP.

## 4. Data contract

`Record`: `id, dataset, scene_name, question_type, question, options, ground_truth, extra_answers, gt_window, task_type` where `task_type` is one of `mc`, `numerical`, `open_qa`, `temporal_grounding`.

`Frame`: `image/frame (PIL.Image), frame_idx, timestamp, sharpness, trigger_score, motion_label, stage_reached`.

Selection output: `ranked_indices` (per question) and `score_matrix` (`Q x N`) saved as `.npz` for later learnable-KFS training.

## 5. Functional requirements

### FR-1 — Dataset layer
- First-class adapters for VSI-Bench, OpenEQA, Ego4D-NLQ; generic flag-driven adapters for HD-EPIC and Castle (`src/datasets.py`).
- `validate()` preflight reports missing videos/annotations before any model load.
- Scorers: MC accuracy, numerical MRA, token-F1, OpenEQA LLM-match, temporal Hit@K.

### FR-2 — KFS layer
- Nine classic methods with stable ids in `kfs.KFS_METHODS` + `DEFAULT_PARAMS`.
- Single `perform_kfs()` producing `Frame` objects and timing/compression metrics.
- Stage 1 is question-agnostic and deterministic; uniform stride locked to 30.

### FR-3 — Pipelines
- Ordered blocks (`src/pipeline.py`) reading flat CLI options from `state["args"]`.
- Both selection stages return `Q x N` score matrices and sorted top-k indices.
- VLM answers cached per `(question_id, sorted selected indices)` across top-k budgets.

### FR-4 — Reporting
- `runs/<timestamp>/report.md`, `summary.csv`, `summary.json`, `per_question.jsonl`, `per_category.csv`, `score_matrices/*.npz`.
- Seeded 95% bootstrap CI for every accuracy; per-category accuracy at max top-k.
- `summary.csv` columns: method, pipeline, dataset, top_k, accuracy, ci_low, ci_high, avg_kfs, keep_pct, ms_per_frame.

### FR-5 — CLI
- `--method` (repeatable or omitted for all), `--pipeline {topk,decision,both}`, `--top-k` (default `8 16 32`), `--dataset`, `--vsi-config`, `--annotations`, `--frames-dir`, `--clips-dir`, `--max-videos`, `--max-frames`, `--vlm`, `--clip`, `--clip-device`, `--retrieval`, `--batch-size`, `--decision-max-frames`, `--answer-max-frames`, `--seed`, `--out`.
- Same videos, VLM, prompts, top-k list and seed across all arms.

### FR-6 — Regression safety
- `tests/test_legacy_compare.py` checks Stage-1 frame indices and scores against the legacy methods on a fixed 5-video VSI subset (60 sampled frames each).

## 6. Non-functional requirements

- Preserve legacy code; PEP 8, simple isolated modules (6 core files + `main.py`).
- `tqdm` progress bars; models loaded once per run and GPU cache cleared between arms.
- Clear preflight errors for missing datasets; CPU-only unit tests.
- No YAML files; no PyYAML dependency; no UV/pyproject/uv.lock remnants.

## 7. Baseline policy

Run `python -m src.main` on a fixed video subset and VLM across all arms. Compare per-method/pipeline/top-k accuracies with 95% CIs and KFS cost (`avg_kfs`, `keep_pct`, `ms_per_frame`). Document the best controlled arm before starting the learnable KFS work. `README.md` result tables are historical (mixed subsets/VLMs) and are not comparable.

## 8. Acceptance criteria

1. `python -m src.main` runs all 9 methods × both pipelines × `[8, 16, 32]` and writes all outputs listed in FR-4.
2. `python -m pytest tests/ -q` passes on CPU, including the legacy regression check.
3. Missing dataset paths fail during `validate()` before any GPU model loads.
4. All arms share the same videos, VLM, prompts, top-k list and seed.
5. No YAML files exist in the repository; `requirements.txt` does not list `pyyaml`.