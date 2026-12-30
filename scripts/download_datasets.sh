#!/usr/bin/env bash
set -euo pipefail

# Download/prepare dataset assets for this project.
# Usage:
#   bash scripts/download_datasets.sh --dataset vsi --videos
#   bash scripts/download_datasets.sh --dataset openeqa --dry-run
#   bash scripts/download_datasets.sh --all --dry-run
#
# Environment variables (honoured by src/download.py and src/datasets.py):
#   HF_HOME            Hugging Face cache (default: ~/.cache/huggingface)
#   VSI_CACHE_DIR      VSI video cache dir (default: ./vsi_videos)
#   OPENEQA_JSON       OpenEQA annotation JSON path
#   OPENEQA_FRAMES_DIR OpenEQA extracted frames/videos dir
#   EGO4D_NLQ_JSON     Ego4D NLQ annotation JSON path
#   EGO4D_CLIPS_DIR    Ego4D clips dir
#   DATA_ROOT          Generic root for HD-EPIC/Castle assets

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="vsi"
CONFIG="debiased"
VIDEOS=0
DRY_RUN=0
ALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --videos) VIDEOS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --all) ALL=1; shift ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    -h|--help)
      sed -n '1,40p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

run_one() {
  local ds="$1"
  local cmd=("$PYTHON_BIN" -m source.download --dataset "$ds")
  if [[ "$ds" == "vsi" ]]; then
    cmd+=(--config "$CONFIG")
    if [[ "$VIDEOS" -eq 1 ]]; then
      cmd+=(--videos)
    fi
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    cmd+=(--dry-run)
  fi
  echo "+ ${cmd[*]}"
  "${cmd[@]}"
}

if [[ "$ALL" -eq 1 ]]; then
  for ds in vsi openeqa ego4d_nlq hd_epic castle; do
    run_one "$ds"
  done
else
  run_one "$DATASET"
fi

cat <<'NOTE'

Notes:
- VSI annotations download from Hugging Face; pass --videos to also fetch the
  three VSI video archives (large). Downloads resume if the cache already exists.
- OpenEQA and Ego4D require credentials/access from their official sources.
  This script prints the exact local paths expected by source/datasets.py.
- HD-EPIC and Castle are local datasets. Place annotations and videos under
  DATA_ROOT/<dataset>/ and pass --annotations / --frames-dir to source.main.
NOTE
