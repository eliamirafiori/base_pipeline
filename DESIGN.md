# DESIGN — simple, isolated baseline pipeline

`REQUIREMENTS.md` says *what and why*; `AGENTS.md` lists environment traps. The legacy scripts (`src/test_kfs_topk.py`, `src/test_kfs_jev.py`) are the reference for the two pipelines and for Stage-1 KFS behavior.

## 1. Rules

- Six core files, one entrypoint. No YAML/config files, no `cli/`, no `core/`.
- **Isolated:** each core file has one job and can be read on its own. Only `pipeline.py` and `main.py` know about more than one file.
- **PEP 8**, plain classes and plain lists. No decorators, registries, or metaprogramming.
- Pip + `python -m`; `tqdm` on every long loop; every run writes `report.md` and `summary.csv`.
- **Controlled comparison:** identical videos, VLM, prompts, top-k list, seed and uniform stride (`step=30`) across all arms; flags + seed recorded in `summary.json`.
- KFS methods are the extension point: add a subclass + one entry in `kfs.KFS_METHODS` (`src/kfs.py`) without touching runner/pipeline code.

## 2. The files

| File | What's in it | Who edits it |
| --- | --- | --- |
| `src/kfs.py` | `KFSMethod` base + 9 classic methods + `KFS_METHODS` + `DEFAULT_PARAMS` + `perform_kfs()` | researchers adding/tuning KFS |
| `src/answering.py` | `load_vlm()`, `ask_vlm()`, all prompts, `prompt_signature()` | whoever changes the answer model |
| `src/datasets.py` | `Record`, adapters, validation, scorers — one shape for all five datasets | whoever adds a dataset |
| `src/download.py` | dataset download/preflight helper | almost nobody |
| `src/pipeline.py` | the two baseline pipelines built from small ordered blocks | whoever changes the pipeline |
| `src/main.py` | flag parsing, baseline loop, `report.md` + `summary.csv` + more | whoever runs experiments |

Legacy `src/base.py`, `src/methods.py`, `src/cascade.py`, `src/datasets_kfs.py`, `src/test_kfs_topk.py`, `src/test_kfs_jev.py` stay untouched as the reference oracle. `tests/test_legacy_compare.py` checks Stage-1 against them.

## 3. Dependency shape

```
kfs.py          answering.py      datasets.py
   \                |                  |
    \_______________|__________________/
                    |
                pipeline.py           download.py
                    |
                 main.py
```

`kfs.py`, `answering.py`, `datasets.py` and `download.py` do not import each other. `pipeline.py` imports those three; `main.py` imports `pipeline.py`, `datasets.py` and `kfs.py`.

## 4. Two pipelines

Blocks share one `state` dict and read flat CLI options from `state["args"]`.

```
--pipeline topk     -> kfs -> embed -> select_topk -> answer -> score
--pipeline decision -> kfs -> select_decision -> answer -> score
```

- `select_topk` is Pipeline 1 (CLIP similarity / topk / MMR / NMS, legacy `test_kfs_topk.py`).
- `select_decision` is Pipeline 2 (VLM Yes/No relevance logits, legacy `test_kfs_jev.py`; no CLIP).
- Both selection stages save the full `Q x N` score matrix as `.npz` for training a learnable KFS method later.
- VLM answers are cached per `(question_id, sorted selected indices)` across top-k budgets.

## 5. CLI flags (no config files)

```bash
python -m src.main                                  # all 9 methods x both pipelines x 8,16,32
python -m src.main --method farneback --pipeline topk
python -m src.main --pipeline decision --top-k 8 16 32 --max-videos 5
python -m src.main --dataset openeqa --annotations data/open-eqa-v0.json --frames-dir data/frames
```

Core flags (non-exhaustive; see `python -m src.main --help`):

- `--method` (repeatable or omitted for all 9), `--pipeline {topk,decision,both}`, `--top-k` (default `8 16 32`), `--dataset`, `--vsi-config`, `--annotations`, `--frames-dir`, `--clips-dir`, `--max-videos`, `--max-frames`, `--vlm`, `--clip`, `--clip-device`, `--retrieval`, `--batch-size`, `--decision-max-frames`, `--answer-max-frames`, `--seed`, `--out`.

## 6. Outputs

`runs/<timestamp>/`:

- `report.md` — setup, per-method table with 95% bootstrap CIs, per-category accuracy.
- `summary.csv` — one row per KFS method / pipeline / top-k; columns `method, pipeline, dataset, top_k, accuracy, ci_low, ci_high, avg_kfs, keep_pct, ms_per_frame`.
- `summary.json` — flags, prompt hash, library versions, video ids.
- `per_question.jsonl` — predictions, scores, selected frames + selection scores.
- `per_category.csv` — accuracy by question type.
- `score_matrices/*.npz` — Stage-2 score matrices (Q x N) for learnable KFS.

## 7. Environment / install

Pip, Python >= 3.10, cluster/A100 friendly (`bash scripts/install_cluster.sh` or `python -m pip install -r requirements.txt`). The controlled VLM is `Qwen/Qwen2-VL-2B-Instruct`; `answering.py` uses an explicit loader fallback chain because `AutoModelForImageTextToText` / `AutoModelForMultimodalLM` are missing in Transformers 4.30.2 and 4.45.1. Frame/pixel budgets default to A100-safe values and can be lowered with `VLM_MIN_PIXELS`, `VLM_MAX_PIXELS`, `--answer-max-frames`, `--decision-max-frames`, `--batch-size`, `--clip-device cpu`.