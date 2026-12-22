#!/usr/bin/env bash
set -euo pipefail

# Install Python dependencies with pip (recommended for cluster/A100).
# Usage:
#   bash scripts/install_cluster.sh
#   PYTHON_BIN=python3.10 bash scripts/install_cluster.sh

PYTHON_BIN="${PYTHON_BIN:-python}"

echo "+ ${PYTHON_BIN} -m pip install --upgrade pip"
"${PYTHON_BIN}" -m pip install --upgrade pip

echo "+ ${PYTHON_BIN} -m pip install -r requirements.txt"
"${PYTHON_BIN}" -m pip install -r requirements.txt

echo
echo "Smoke check:"
"${PYTHON_BIN}" - <<'PY'
import torch, cv2, transformers, datasets, tqdm, scipy
print('torch', torch.__version__)
print('cuda_available', torch.cuda.is_available())
print('transformers', transformers.__version__)
PY
